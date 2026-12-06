from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import platform
from typing import Any

import torch

from .algebra import RED_NONE, RED_SUM_F32
from .codec_registry import DataDomain, StorageCodec
from .graph_lowering_dp import SolvedTileGraph, compile_to_solved_tile_graph
from .hardware_model import M5_MAX_NODE, NodeArch
from .numerics_ir import (
    IRNode,
    IRValue,
    MG_BUF_ARENA,
    MG_BUF_WEIGHT,
    MG_DTYPE_BF16,
    MG_EW_ADD,
    MG_OP_ALLREDUCE,
    MG_OP_ELEMENTWISE,
    MG_OP_GATE_UP_ACT,
    MG_OP_LINEAR,
    MG_OP_RMS_NORM,
    MeshIRGraph,
)
from .parallel_call import CallgraphProgram, CollectiveEdge, ParallelCall, ShardSpec
from .topology import DirectedLink, TopologyGraph


@dataclass(frozen=True)
class Inkling2MeshSpec:
    name: str
    model_id: str
    model_type: str
    vocab_size: int
    padded_vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    d_rel: int
    rel_extent: int
    local_layer_ids: tuple[int, ...]
    sliding_window_size: int
    sconv_kernel_size: int
    rms_norm_eps: float
    log_scaling_n_floor: int
    log_scaling_alpha: float
    qk_l2_clip_threshold: float
    rel_l2_clip_threshold: float
    n_layers_per_attn_res_block: int
    final_logit_softcapping: float
    n_routed_experts: int
    num_experts_per_tok: int
    intermediate_size: int
    mlp_gate_softcap: float
    mlp_up_softcap: float
    route_scale: float
    mxfp8_layers: tuple[int, ...]
    loop_core_start: int = 0
    loop_core_end: int = 0
    loop_num_passes: int = 1
    loop_gate_rank: int = 64
    weight_gb_est: float = 20.0
    dfly2_visit_ids: tuple[int, ...] = (41,)
    dfly2_tap_visits: tuple[int, ...] = (5, 23, 41, 48)
    dfly2_inter: int = 5632
    dfly2_block_size: int = 8
    dfly2_markov_rank: int = 256

    @property
    def is_looped(self) -> bool:
        return self.loop_num_passes > 1 and self.loop_core_end > self.loop_core_start

    @property
    def visits(self) -> list[tuple[int, int]]:
        if not self.is_looped:
            return [(i, 0) for i in range(self.num_hidden_layers)]
        core = range(self.loop_core_start, self.loop_core_end)
        v = [(i, 0) for i in range(core.start)]
        v += [(i, p) for p in range(self.loop_num_passes) for i in core]
        v += [(i, 0) for i in range(core.stop, self.num_hidden_layers)]
        return v

    @property
    def num_layer_visits(self) -> int:
        return len(self.visits)

    @property
    def global_visit_ids(self) -> list[int]:
        loc = set(self.local_layer_ids)
        return [vi for vi, (lid, _) in enumerate(self.visits) if lid not in loc]

    @classmethod
    def mini(cls) -> Inkling2MeshSpec:
        loc = tuple(i for i in range(24) if (i % 6) != 5)
        return cls(
            name="inkling-2-mini",
            model_id="thinkingmachines/Inkling-2-Mini",
            model_type="inkling2_loop",
            vocab_size=200058,
            padded_vocab_size=201024,
            hidden_size=2304,
            num_hidden_layers=24,
            num_attention_heads=24,
            num_key_value_heads=8,
            head_dim=128,
            d_rel=16,
            rel_extent=1024,
            local_layer_ids=loc,
            sliding_window_size=1024,
            sconv_kernel_size=4,
            rms_norm_eps=1e-6,
            log_scaling_n_floor=8192,
            log_scaling_alpha=0.1,
            qk_l2_clip_threshold=22.627416997969522,
            rel_l2_clip_threshold=8.0,
            n_layers_per_attn_res_block=6,
            final_logit_softcapping=30.0,
            n_routed_experts=128,
            num_experts_per_tok=8,
            intermediate_size=1152,
            mlp_gate_softcap=4.0,
            mlp_up_softcap=25.0,
            route_scale=8.0,
            mxfp8_layers=(20, 21, 22, 23),
            loop_core_start=6,
            loop_core_end=18,
            loop_num_passes=3,
            loop_gate_rank=64,
            weight_gb_est=20.2,
            dfly2_visit_ids=(41,),
            dfly2_tap_visits=(5, 23, 41, 48),
            dfly2_inter=5632,
        )

    @classmethod
    def small(cls) -> Inkling2MeshSpec:
        loc = tuple(i for i in range(48) if (i % 6) != 5)
        return cls(
            name="inkling-2-small",
            model_id="thinkingmachines/Inkling-2-Small",
            model_type="inkling2",
            vocab_size=200058,
            padded_vocab_size=201024,
            hidden_size=4608,
            num_hidden_layers=48,
            num_attention_heads=48,
            num_key_value_heads=8,
            head_dim=128,
            d_rel=16,
            rel_extent=1024,
            local_layer_ids=loc,
            sliding_window_size=1024,
            sconv_kernel_size=4,
            rms_norm_eps=1e-6,
            log_scaling_n_floor=128000,
            log_scaling_alpha=0.1,
            qk_l2_clip_threshold=22.627416997969522,
            rel_l2_clip_threshold=8.0,
            n_layers_per_attn_res_block=6,
            final_logit_softcapping=30.0,
            n_routed_experts=384,
            num_experts_per_tok=8,
            intermediate_size=2304,
            mlp_gate_softcap=4.0,
            mlp_up_softcap=25.0,
            route_scale=8.0,
            mxfp8_layers=tuple(range(40, 48)),
            loop_core_start=0,
            loop_core_end=0,
            loop_num_passes=1,
            loop_gate_rank=0,
            weight_gb_est=393.0,
            dfly2_visit_ids=(41,),
            dfly2_tap_visits=(5, 11, 17, 23, 29, 35, 41, 48),
            dfly2_inter=11264,
        )


@dataclass(frozen=True)
class ClusterNode:
    hostname: str
    chip: str
    mem_gib: float
    rel_speed: float


DEFAULT_MAC_STUDIO_CLUSTER: tuple[ClusterNode, ...] = (
    ClusterNode("m5ult2", "Apple M5 Ultra", 96.0, 1.0),
    ClusterNode("mdots-Mac-Studio", "Apple M5 Ultra", 96.0, 1.0),
    ClusterNode("mdots-Mac-Studio-2", "Apple M5 Ultra", 96.0, 1.0),
    ClusterNode("mdots-Mac-Studio-3", "Apple M5 Ultra", 96.0, 1.0),
    ClusterNode("Mac.localdomain", "Apple M5 Max", 128.0, 0.55),
)


def default_cluster_topology(n_nodes: int = 4, link_gbs: float = 10.0) -> TopologyGraph:
    nodes = tuple(range(n_nodes))
    links: list[DirectedLink] = []
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i != j:
                links.append(DirectedLink(i, j, 1, link_gbs, 1.5))
    return TopologyGraph(nodes, links)


def plan_cluster_placement(
    spec: Inkling2MeshSpec,
    nodes: tuple[ClusterNode, ...] = DEFAULT_MAC_STUDIO_CLUSTER,
    kv_budget_gib_per_node: float = 12.0,
) -> dict[str, Any]:
    """Compute exact TP/EP sharding placement across the Mac Studio cluster."""
    usable = [n for n in nodes if n.mem_gib > kv_budget_gib_per_node]
    if spec.weight_gb_est <= 40.0:
        # Mini (~20 GB) fits comfortably on a single M5 Ultra or TP=2/4 across Studios
        selected = usable[: min(4, len(usable))]
        tp = 1 if len(selected) == 0 else min(len(selected), spec.num_key_value_heads)
        if usable and usable[0].mem_gib >= spec.weight_gb_est + kv_budget_gib_per_node:
            # Prefer single-rank zero-crossing for low-latency Mini, or TP=4 for max BW
            selected = usable[:1]
            tp = 1
    else:
        # Inkling-2-Small (~393 GB): needs 5 nodes (4x M5 Ultra 96G + 1x M5 Max 128G = 512G)
        # or 4x M5 Ultra with EP=4 + streaming cold experts if 5th node absent.
        total_mem = 0.0
        selected = []
        for n in usable:
            selected.append(n)
            total_mem += max(0.0, n.mem_gib - kv_budget_gib_per_node)
            if total_mem >= spec.weight_gb_est:
                break
        tp = len(selected)
        while tp > 1 and (spec.num_key_value_heads % tp != 0 or spec.n_routed_experts % tp != 0):
            # Choose largest divisor of kv_heads (8) & experts (384) -> tp=4 on 4x M5 Ultra,
            # with 5th node hosting overflow expert/KV pages via zero-copy /mesh0 RDMA.
            tp -= 1

    ep = max(1, tp)
    experts_per_rank = spec.n_routed_experts // ep
    q_heads_per_rank = spec.num_attention_heads // ep
    kv_heads_per_rank = spec.num_key_value_heads // ep
    shard_gb = spec.weight_gb_est / max(1, len(selected))
    return {
        "model": spec.model_id,
        "weight_gb": spec.weight_gb_est,
        "tp_size": tp,
        "ep_size": ep,
        "cluster_nodes": [
            {
                "hostname": n.hostname,
                "chip": n.chip,
                "mem_gib": n.mem_gib,
                "weight_shard_gb": round(shard_gb, 2),
                "kv_headroom_gib": round(max(0.0, n.mem_gib - shard_gb), 2),
            }
            for n in selected
        ],
        "q_heads_per_rank": q_heads_per_rank,
        "kv_heads_per_rank": kv_heads_per_rank,
        "experts_per_rank": experts_per_rank,
        "dfly2_extra_kv_B_per_tok": 128 * len(spec.dfly2_visit_ids),
        "native_dspark_extra_kv_B_per_tok": (3 if spec.is_looped else 5)
        * 2
        * spec.num_key_value_heads
        * spec.head_dim
        * 2,
    }


def build_inkling2_callgraph(
    spec: Inkling2MeshSpec,
    topo: TopologyGraph | None = None,
    batch_tokens: int = 8,
    include_dfly2_draft: bool = True,
) -> CallgraphProgram:
    """Parametric SPMD CallgraphProgram for one Inkling-2 decoder visit + DFly2 draft.

    Every parallel operator is declared once as a `ParallelCall(shape, in_shard,
    out_shard, CollectiveEdge)` so `lower_for_rank(r)` compiles the exact local
    Metal + `/mesh0` RDMA collective schedule for any topology (ring, star, or
    heterogeneous Mac Studio cluster) without duplicating rank subgraphs.
    """
    if topo is None:
        topo = default_cluster_topology(n_nodes=1 if spec.weight_gb_est < 40.0 else 4)
    world = max(1, len(topo.nodes))
    d = spec.hidden_size
    q_dim = spec.num_attention_heads * spec.head_dim
    kv_dim = spec.num_key_value_heads * spec.head_dim
    r_dim = spec.num_attention_heads * spec.d_rel
    qkvr_out = 2 * q_dim + r_dim + spec.num_attention_heads + 2 * kv_dim
    sh_bytes = batch_tokens * (d // world) * 4

    calls: list[ParallelCall] = [
        ParallelCall(
            name="inkling2_qkvr_col_tp",
            kernel="gemm_col",
            shape=(batch_tokens, d, qkvr_out),
            in_shard=ShardSpec(None),
            out_shard=ShardSpec(1),
            edge=CollectiveEdge("none", RED_NONE),
        ),
        ParallelCall(
            name="inkling2_rel_gqa_local",
            kernel="rel_gqa_sconv",
            shape=(batch_tokens, spec.num_attention_heads, spec.head_dim),
            in_shard=ShardSpec(1),
            out_shard=ShardSpec(1),
            edge=CollectiveEdge("none", RED_NONE),
        ),
        ParallelCall(
            name="inkling2_attn_wo_row_tp",
            kernel="gemm_c0",
            shape=(batch_tokens, q_dim, d),
            in_shard=ShardSpec(1),
            out_shard=ShardSpec(None),
            edge=CollectiveEdge(
                "allreduce" if world > 1 else "none",
                RED_SUM_F32 if world > 1 else RED_NONE,
                reduce_axis=1,
                bytes_per_shard=sh_bytes,
            ),
        ),
        ParallelCall(
            name="inkling2_moe_ep_routed",
            kernel="moe_nvfp4_ep",
            shape=(batch_tokens * spec.num_experts_per_tok, d, spec.intermediate_size),
            in_shard=ShardSpec(None),
            out_shard=ShardSpec(None),
            edge=CollectiveEdge(
                "allreduce" if world > 1 else "none",
                RED_SUM_F32 if world > 1 else RED_NONE,
                reduce_axis=0,
                bytes_per_shard=sh_bytes,
            ),
        ),
    ]
    if include_dfly2_draft:
        b = spec.dfly2_block_size
        d_sh = b * (d // world) * 4
        calls.extend(
            [
                ParallelCall(
                    name="dfly2_kvshare_q_rel_dsa",
                    kernel="dfly2_kvshare_rel_dsa",
                    shape=(b, spec.num_attention_heads, spec.head_dim),
                    in_shard=ShardSpec(None),
                    out_shard=ShardSpec(1),
                    edge=CollectiveEdge("none", RED_NONE),
                ),
                ParallelCall(
                    name="dfly2_kvshare_wo_row_tp",
                    kernel="gemm_c0",
                    shape=(b, q_dim, d),
                    in_shard=ShardSpec(1),
                    out_shard=ShardSpec(None),
                    edge=CollectiveEdge(
                        "allreduce" if world > 1 else "none",
                        RED_SUM_F32 if world > 1 else RED_NONE,
                        reduce_axis=1,
                        bytes_per_shard=d_sh,
                    ),
                ),
                ParallelCall(
                    name="dfly2_swiglu_col_tp",
                    kernel="gemm_col",
                    shape=(b, d, 2 * spec.dfly2_inter),
                    in_shard=ShardSpec(None),
                    out_shard=ShardSpec(1),
                    edge=CollectiveEdge("none", RED_NONE),
                ),
                ParallelCall(
                    name="dfly2_swiglu_row_tp",
                    kernel="gemm_c0",
                    shape=(b, spec.dfly2_inter, d),
                    in_shard=ShardSpec(1),
                    out_shard=ShardSpec(None),
                    edge=CollectiveEdge(
                        "allreduce" if world > 1 else "none",
                        RED_SUM_F32 if world > 1 else RED_NONE,
                        reduce_axis=1,
                        bytes_per_shard=d_sh,
                    ),
                ),
                ParallelCall(
                    name="dfly2_folded_markov_head",
                    kernel="markov_rnn_folded",
                    shape=(b - 1, spec.dfly2_markov_rank, spec.vocab_size),
                    in_shard=ShardSpec(None),
                    out_shard=ShardSpec(1),
                    edge=CollectiveEdge("none", RED_NONE),
                ),
            ]
        )
    return CallgraphProgram(calls, topo)


def build_inkling2_step_mesh_ir(
    spec: Inkling2MeshSpec,
    *,
    batch_tokens: int = 8,
    world_size: int = 1,
    include_dfly2_draft: bool = True,
    wire_codec: str = "had6_pk",
) -> MeshIRGraph:
    """Build canonical ``MeshIRGraph`` for one Inkling-2 decoder visit (+ optional DFly2 draft)."""
    ws = max(1, int(world_size))
    m = max(1, int(batch_tokens))
    d = int(spec.hidden_size)
    q_dim = (int(spec.num_attention_heads) * int(spec.head_dim)) // ws
    inter = max(64, int(spec.intermediate_size) // ws)
    eps = float(spec.rms_norm_eps)

    values: dict[str, IRValue] = {}
    nodes: list[IRNode] = []

    def _act(name: str, shape: tuple[int, ...]) -> str:
        values[name] = IRValue(
            name=name,
            shape=shape,
            mg_dtype=MG_DTYPE_BF16,
            nbytes=math.prod(shape) * 2,
            buf_kind=MG_BUF_ARENA,
            is_persistent=False,
            domain=DataDomain.RESIDUAL_ACT,
            storage_codec=StorageCodec.BF16,
        )
        return name

    def _wgt(name: str, shape: tuple[int, ...]) -> str:
        values[name] = IRValue(
            name=name,
            shape=shape,
            mg_dtype=MG_DTYPE_BF16,
            nbytes=math.prod(shape) * 2,
            buf_kind=MG_BUF_WEIGHT,
            is_persistent=True,
            domain=DataDomain.WEIGHT,
            storage_codec=StorageCodec.BF16,
        )
        return name

    x_in = _act("x", (m, d))
    attn_nw = _wgt("attn_norm_w", (d,))
    wq = _wgt("wq_proj", (q_dim, d))
    wo = _wgt("wo_proj", (d, q_dim))
    h_norm = _act("h_norm", (m, d))
    q_out = _act("q_out", (m, q_dim))
    attn_proj = _act("attn_proj", (m, d))

    nodes.extend([
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, [x_in, None, attn_nw], [h_norm],
               u=[m, d, 0, 0, 0, 0, 0, 0], f=[eps, 0.0, 0.0, 0.0],
               attrs={"node_id": "inkling2_attn_norm", "eps": eps}),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [h_norm, wq], [q_out],
               u=[m, q_dim, d, 0, 0, 0, 0, 0], attrs={"node_id": "inkling2_q_col_tp"}),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [q_out, wo], [attn_proj],
               u=[m, d, q_dim, 0, 0, 0, 0, 0], attrs={"node_id": "inkling2_wo_row_tp"}),
    ])
    attn_branch = attn_proj
    if ws > 1:
        attn_ar = _act("attn_ar", (m, d))
        nodes.append(
            IRNode(MG_OP_ALLREDUCE, MG_DTYPE_BF16, [attn_branch], [attn_ar],
                   u=[m * d, m, d, 0, 0, 0, 0, 0],
                   attrs={"node_id": "inkling2_attn_allreduce", "collective": True,
                          "collective_kind": "all_reduce", "world_size": ws,
                          "wire_codec": wire_codec, "egraph_wire_hadamard_legal": True})
        )
        attn_branch = attn_ar

    x_mid = _act("x_mid", (m, d))
    mlp_nw = _wgt("mlp_norm_w", (d,))
    w_gate = _wgt("moe_w_gate", (inter, d))
    w_up = _wgt("moe_w_up", (inter, d))
    w_down = _wgt("moe_w_down", (d, inter))
    m_norm = _act("m_norm", (m, d))
    mlp_mid = _act("mlp_mid", (m, inter))
    mlp_out = _act("mlp_out", (m, d))
    x_out = _act("x_out", (m, d))

    nodes.extend([
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [x_in, attn_branch], [x_mid],
               u=[m * d, MG_EW_ADD, 0, 0, 0, 0, 0, 0],
               attrs={"node_id": "inkling2_attn_res", "op_kind": "add"}),
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, [x_mid, None, mlp_nw], [m_norm],
               u=[m, d, 0, 0, 0, 0, 0, 0], f=[eps, 0.0, 0.0, 0.0],
               attrs={"node_id": "inkling2_mlp_norm", "eps": eps}),
        IRNode(MG_OP_GATE_UP_ACT, MG_DTYPE_BF16, [m_norm, w_gate, w_up], [mlp_mid],
               u=[m, inter, d, 1, 0, 0, 0, 0],
               attrs={"node_id": "inkling2_moe_swiglu", "act_kind": "silu"}),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [mlp_mid, w_down], [mlp_out],
               u=[m, d, inter, 0, 0, 0, 0, 0], attrs={"node_id": "inkling2_moe_down"}),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [x_mid, mlp_out], [x_out],
               u=[m * d, MG_EW_ADD, 0, 0, 0, 0, 0, 0],
               attrs={"node_id": "inkling2_mlp_res", "op_kind": "add"}),
    ])

    cur_out = x_out
    if include_dfly2_draft:
        d_inter = max(64, int(spec.dfly2_inter) // ws)
        dw_gate = _wgt("dfly2_w_gate", (d_inter, d))
        dw_up = _wgt("dfly2_w_up", (d_inter, d))
        dw_down = _wgt("dfly2_w_down", (d, d_inter))
        d_mid = _act("dfly2_mid", (m, d_inter))
        d_out = _act("dfly2_out", (m, d))
        nodes.extend([
            IRNode(MG_OP_GATE_UP_ACT, MG_DTYPE_BF16, [cur_out, dw_gate, dw_up], [d_mid],
                   u=[m, d_inter, d, 1, 0, 0, 0, 0],
                   attrs={"node_id": "dfly2_swiglu", "act_kind": "silu"}),
            IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [d_mid, dw_down], [d_out],
                   u=[m, d, d_inter, 0, 0, 0, 0, 0], attrs={"node_id": "dfly2_down"}),
        ])
        cur_out = d_out

    return MeshIRGraph(
        nodes=nodes,
        values=values,
        pass_log=["inkling2_mesh:build_step_mesh_ir"],
        metadata={"model_id": spec.model_id, "world_size": ws, "output_edge": cur_out},
    )


def compile_inkling2_mesh_to_solved_tile_graph(
    spec: Inkling2MeshSpec,
    *,
    node_arch: NodeArch | None = None,
    batch_tokens: int = 8,
    world_size: int = 1,
    include_dfly2_draft: bool = True,
    wire_codec: str = "had6_pk",
    memory_budget_bytes: int | None = None,
) -> SolvedTileGraph:
    """Compile an Inkling-2 mesh visit (+ optional DFly2 draft) into ``SolvedTileGraph``."""
    ir_graph = build_inkling2_step_mesh_ir(
        spec,
        batch_tokens=batch_tokens,
        world_size=world_size,
        include_dfly2_draft=include_dfly2_draft,
        wire_codec=wire_codec,
    )
    eff_arch = node_arch if node_arch is not None else M5_MAX_NODE
    out_edge = str(ir_graph.metadata.get("output_edge", "x_out"))
    return compile_to_solved_tile_graph(
        ir_graph,
        eff_arch,
        output_names=[out_edge],
        memory_budget_bytes=memory_budget_bytes,
    )


def compile_inkling2_mesh_executor(
    spec: Inkling2MeshSpec,
    *,
    backend: str = "auto",
    node_arch: NodeArch | None = None,
    batch_tokens: int = 8,
    world_size: int = 1,
    rank: int = 0,
    include_dfly2_draft: bool = True,
    wire_codec: str = "had6_pk",
    memory_budget_bytes: int | None = None,
    param_tensors: Mapping[str, torch.Tensor] | None = None,
    materialize_executor: bool = False,
) -> SolvedTileGraph | Any:
    """Compile Inkling-2 mesh step to ``SolvedTileGraph`` (and optional Metal/SM120 executor)."""
    req = str(backend).strip().lower()
    if req == "auto":
        req = "metal" if platform.system() == "Darwin" else ("cuda" if torch.cuda.is_available() else "metal")
    if node_arch is None:
        from .hardware_model import RTX_5090_NODE

        eff_arch: NodeArch = RTX_5090_NODE if req in ("cuda", "sm120", "sass") else M5_MAX_NODE
    else:
        eff_arch = node_arch
    solved = compile_inkling2_mesh_to_solved_tile_graph(
        spec,
        node_arch=eff_arch,
        batch_tokens=batch_tokens,
        world_size=world_size,
        include_dfly2_draft=include_dfly2_draft,
        wire_codec=wire_codec,
        memory_budget_bytes=memory_budget_bytes,
    )
    if not materialize_executor:
        return solved
    if req in ("metal", "mps", "air"):
        from .metal_solved_exec import CompiledMetalSolvedGraph

        return CompiledMetalSolvedGraph(
            solved, node_arch=eff_arch, param_tensors=param_tensors, world_size=world_size, rank=rank
        )
    if req in ("cuda", "sm120", "sass"):
        from .sm120_backend import CompiledSM120MeshGraph

        return CompiledSM120MeshGraph(
            solved, param_tensors=dict(param_tensors or {}), world_size=world_size, rank=rank, wire_codec=wire_codec
        )
    raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'metal', or 'cuda'")


class MetalInkling2Runtime:
    """Metal/MPS + Mesh runtime executing Inkling-2-Mini / Small + DFly2 / DSpark."""

    def __init__(
        self,
        spec: Inkling2MeshSpec,
        model_dir: str | Path | None = None,
        draft_mode: str = "dfly2_kvshare",
        dfly2_ckpt: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.spec = spec
        self.model_dir = Path(model_dir) if model_dir else None
        self.draft_mode = draft_mode
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.placement = plan_cluster_placement(spec)
        self.topo = default_cluster_topology(n_nodes=max(1, self.placement["tp_size"]))
        self.callgraph = build_inkling2_callgraph(
            spec, self.topo, batch_tokens=spec.dfly2_block_size, include_dfly2_draft=True
        )
        self.compiled_steps, _ = self.callgraph.lower_for_rank(0)
        self.solved_tile_graph: SolvedTileGraph | None = None
        self.loaded_weights = False
        self.target: Any = None
        self.draft: Any = None
        self.proposer: Any = None
        self.dfly2_ckpt = Path(dfly2_ckpt) if dfly2_ckpt else None
        self.stats: dict[str, Any] = {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "verify_steps": 0,
            "accepted_tokens": 0,
            "drafted_tokens": 0,
        }

    def ensure_loaded(self) -> None:
        if self.loaded_weights:
            return
        from vllm.models.inkling2_ref import Inkling2Config, Inkling2RefModel
        from vllm.v1.spec_decode.inkling2_kvshare_draft import (
            Inkling2KVShareConfig,
            Inkling2KVShareDraft,
            Inkling2KVShareProposer,
            Inkling2NativeDSparkDraft,
        )

        if self.model_dir is not None and (self.model_dir / "config.json").exists():
            t_cfg = Inkling2Config.from_checkpoint_dir(self.model_dir)
            self.target = Inkling2RefModel(t_cfg).to(self.device).eval()
            self.target.load_from_safetensors(
                self.model_dir,
                device=self.device,
                keep_experts_on_cpu=(self.spec.weight_gb_est > 80.0),
            )
            if self.draft_mode == "dspark" and (self.model_dir / "mtp.safetensors").exists() and t_cfg.mtp_config:
                dspark = Inkling2NativeDSparkDraft(
                    t_cfg.mtp_config,
                    t_cfg.vocab_size,
                    t_cfg.padded_vocab_size,
                    t_cfg.final_logit_softcapping,
                ).to(self.device).eval()
                dspark.load_mtp_safetensors(self.model_dir / "mtp.safetensors", device=self.device)
                self.draft = dspark
                self.proposer = Inkling2KVShareProposer(self.target, dspark)
            elif self.draft_mode == "dfly2_kvshare":
                preset = "mini_1L_pass3_dsa" if self.spec.is_looped else "small_1L_global_dsa"
                d_cfg = Inkling2KVShareConfig.preset(preset)
                draft = Inkling2KVShareDraft(d_cfg).to(self.device).eval()
                if self.dfly2_ckpt is not None and self.dfly2_ckpt.exists():
                    ck = torch.load(self.dfly2_ckpt, map_location=self.device, weights_only=False)
                    draft.load_state_dict(ck["state_dict"])
                else:
                    phys = d_cfg.layer_specs[0].physical_layer_idx
                    draft.layers[0].self_attn.init_from_target_attention(
                        self.target.layers[phys].attn
                    )
                self.draft = draft
                self.proposer = Inkling2KVShareProposer(self.target, draft)
            self.loaded_weights = True
        else:
            raise FileNotFoundError(
                f"Model weights not found for {self.spec.model_id} at {self.model_dir}"
            )

    @torch.no_grad()
    def generate_tokens(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        eos_token_ids: set[int] | None = None,
    ) -> dict[str, Any]:
        self.ensure_loaded()
        self.stats["requests"] += 1
        self.stats["prompt_tokens"] += len(prompt_ids)
        if self.proposer is not None and self.draft_mode != "none":
            res = self.proposer.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                eos_token_ids=eos_token_ids,
            )
            self.stats["completion_tokens"] += len(res["tokens"])
            self.stats["verify_steps"] += res["steps"]
            self.stats["accepted_tokens"] += int(round(res["mean_accept"] * res["steps"]))
            self.stats["drafted_tokens"] += res["steps"] * (self.spec.dfly2_block_size - 1)
            return res

        from vllm.models.inkling2_ref import Inkling2KVCache

        kv_cache = Inkling2KVCache.create(self.target.config.num_layer_visits)
        eos = eos_token_ids or set()
        out = self.target(
            torch.tensor(prompt_ids, device=self.device, dtype=torch.long),
            kv_cache=kv_cache,
            return_logits=True,
        )
        tok = self._sample(out["logits"][-1], temperature)
        gen = [tok]
        while len(gen) < max_new_tokens and tok not in eos:
            out = self.target(
                torch.tensor([tok], device=self.device, dtype=torch.long),
                kv_cache=kv_cache,
                return_logits=True,
            )
            tok = self._sample(out["logits"][-1], temperature)
            gen.append(tok)
        self.stats["completion_tokens"] += len(gen)
        return {"tokens": gen, "mean_accept": 0.0, "steps": len(gen), "mode": "autoregressive"}

    @staticmethod
    def _sample(logits: torch.Tensor, temperature: float) -> int:
        if temperature <= 0.0:
            return int(logits.argmax(dim=-1).item())
        probs = torch.softmax(logits.float() / temperature, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    def compile_to_solved_tile_graph(
        self,
        *,
        node_arch: NodeArch | None = None,
        batch_tokens: int | None = None,
        include_dfly2_draft: bool = True,
        wire_codec: str = "had6_pk",
        memory_budget_bytes: int | None = None,
    ) -> SolvedTileGraph:
        """Compile this runtime's Inkling-2 visit plan into a canonical ``SolvedTileGraph``."""
        solved = compile_inkling2_mesh_to_solved_tile_graph(
            self.spec,
            node_arch=node_arch,
            batch_tokens=self.spec.dfly2_block_size if batch_tokens is None else int(batch_tokens),
            world_size=max(1, int(self.placement["tp_size"])),
            include_dfly2_draft=include_dfly2_draft,
            wire_codec=wire_codec,
            memory_budget_bytes=memory_budget_bytes,
        )
        self.solved_tile_graph = solved
        return solved

    def describe(self) -> dict[str, Any]:
        steps = self.stats["verify_steps"]
        return {
            "model_id": self.spec.model_id,
            "model_type": self.spec.model_type,
            "device": str(self.device),
            "draft_mode": self.draft_mode,
            "weights_present": bool(
                self.model_dir is not None and (self.model_dir / "config.json").exists()
            ),
            "loaded": self.loaded_weights,
            "placement": self.placement,
            "callgraph_ops": [s.call_name for s in self.compiled_steps],
            "stats": {
                **self.stats,
                "mean_accept_tau": round(
                    self.stats["accepted_tokens"] / max(steps, 1), 4
                ),
            },
        }
