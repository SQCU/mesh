# SPDX-License-Identifier: Apache-2.0
"""Declarative Inkling-2 compiled-step specification over ``SolvedTileGraph``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json, math, platform
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .codec_algebra import ATOM_WIRE_BF16
from .codec_optimizer import LayerCodecSpec, PackedWeightBundle, optimize_network_codecs, pack_weights_for_solved_graph
from .graph_lowering_dp import SolvedTileGraph, compile_to_solved_tile_graph
from .hardware_model import M5_MAX_NODE, NodeArch
from .numerics_ir import (
    IRNode, IRValue, MG_BUF_ARENA, MG_BUF_WEIGHT, MG_DTYPE_BF16, MG_EW_ADD,
    MG_OP_ALLREDUCE, MG_OP_ELEMENTWISE, MG_OP_GATE_UP_ACT, MG_OP_LINEAR, MG_OP_RMS_NORM, MeshIRGraph,
)

if TYPE_CHECKING:
    import torch


@dataclass
class Inkling2CompiledConfig:
    """Declarative architecture configuration for Inkling-2 Mini (looped) and Small (48L)."""

    model_type: str = "inkling2_loop"
    vocab_size: int = 200058
    padded_vocab_size: int = 201024
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    local_layer_ids: tuple[int, ...] = tuple(i for i in range(24) if (i % 6) != 5)
    sliding_window_size: int = 1024
    sconv_kernel_size: int = 4
    rms_norm_eps: float = 1e-6
    log_scaling_n_floor: int | None = 8192
    log_scaling_alpha: float = 0.1
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    n_layers_per_attn_res_block: int = 6
    attn_res_normalize_values: bool = True
    final_logit_softcapping: float = 30.0
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    intermediate_size: int = 1152
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0
    loop_core_start: int = 6
    loop_core_end: int = 18
    loop_num_passes: int = 3
    loop_gate_rank: int = 64
    mxfp8_layers: tuple[int, ...] = (20, 21, 22, 23)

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

    @classmethod
    def mini(cls) -> Inkling2CompiledConfig:
        return cls()

    @classmethod
    def small(cls) -> Inkling2CompiledConfig:
        return cls(
            model_type="inkling2", hidden_size=4608, num_hidden_layers=48, num_attention_heads=48,
            num_key_value_heads=8, head_dim=128, local_layer_ids=tuple(i for i in range(48) if (i % 6) != 5),
            log_scaling_n_floor=128000, n_routed_experts=384, intermediate_size=2304,
            loop_core_start=0, loop_core_end=0, loop_num_passes=1, loop_gate_rank=0, mxfp8_layers=tuple(range(40, 48)),
        )

    @classmethod
    def from_checkpoint_dir(cls, model_dir: str | Path) -> Inkling2CompiledConfig:
        root = Path(model_dir)
        raw = json.loads((root / "config.json").read_text())
        tc = raw.get("text_config", raw)
        n_l = int(tc["num_hidden_layers"])
        qpath = root / "hf_quant_config.json"
        mxfp8 = tuple(range(n_l - (4 if n_l == 24 else 8), n_l)) if (qpath.exists() and "mxfp8" in qpath.read_text().lower()) else ()
        lc = tc.get("loop_config") or {}
        return cls(
            model_type=raw.get("model_type", "inkling2_loop" if lc else "inkling2"),
            vocab_size=int(tc.get("unpadded_vocab_size") or tc["vocab_size"]), padded_vocab_size=int(tc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]), num_hidden_layers=n_l,
            num_attention_heads=int(tc["num_attention_heads"]), num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc["head_dim"]), d_rel=int(tc.get("d_rel", 16)), rel_extent=int(tc.get("rel_extent", 1024)),
            local_layer_ids=tuple(int(x) for x in tc.get("local_layer_ids", [])),
            sliding_window_size=int(tc.get("sliding_window_size", 1024)), sconv_kernel_size=int(tc.get("sconv_kernel_size", 4)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)), log_scaling_n_floor=tc.get("log_scaling_n_floor"),
            log_scaling_alpha=float(tc.get("log_scaling_alpha", 0.1)),
            qk_l2_clip_threshold=float(tc.get("qk_l2_clip_threshold", 22.627416997969522)),
            rel_l2_clip_threshold=float(tc.get("rel_l2_clip_threshold", 8.0)),
            n_layers_per_attn_res_block=int(tc.get("n_layers_per_attn_res_block", 6)),
            attn_res_normalize_values=bool(tc.get("attn_res_normalize_values", True)),
            final_logit_softcapping=float(tc.get("final_logit_softcapping", 30.0)),
            n_routed_experts=int(tc["n_routed_experts"]), num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            intermediate_size=int(tc["intermediate_size"]), mlp_gate_softcap=float(tc.get("mlp_gate_softcap", 4.0)),
            mlp_up_softcap=float(tc.get("mlp_up_softcap", 25.0)), route_scale=float(tc.get("route_scale", 8.0)),
            loop_core_start=int(lc.get("core_start", 0)), loop_core_end=int(lc.get("core_end", 0)),
            loop_num_passes=int(lc.get("num_passes", 1)), loop_gate_rank=int(lc.get("gate_rank", 0)), mxfp8_layers=mxfp8,
        )


def build_inkling2_visit_mesh_ir(cfg: Inkling2CompiledConfig, *, seq_len: int = 1, world_size: int = 1, wire_codec: str = "had6_pk") -> MeshIRGraph:
    """Build canonical factored ``MeshIRGraph`` for one Inkling-2 decoder visit."""
    ws, m, d = max(1, int(world_size)), max(1, int(seq_len)), int(cfg.hidden_size)
    q_dim, inter = max(64, (int(cfg.num_attention_heads) * int(cfg.head_dim)) // ws), max(64, int(cfg.intermediate_size) // ws)
    eps = float(cfg.rms_norm_eps)
    values: dict[str, IRValue] = {}
    nodes: list[IRNode] = []

    def _val(name: str, shape: tuple[int, ...], wgt: bool = False) -> str:
        values[name] = IRValue(name, shape, MG_DTYPE_BF16, math.prod(shape) * 2, buf_kind=MG_BUF_WEIGHT if wgt else MG_BUF_ARENA, is_persistent=wgt, codec_expr=ATOM_WIRE_BF16)
        return name

    x = _val("x", (m, d))
    attn_nw, wq, wo = _val("attn_norm_w", (d,), True), _val("wq", (q_dim, d), True), _val("wo", (d, q_dim), True)
    h_n, q_o, a_o = _val("h_norm", (m, d)), _val("q_out", (m, q_dim)), _val("attn_out", (m, d))
    nodes.extend([
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, [x, None, attn_nw], [h_n], u=[m, d, 0, 0, 0, 0, 0, 0], f=[eps, 0.0, 0.0, 0.0], attrs={"node_id": "attn_norm", "eps": eps}),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [h_n, wq], [q_o], u=[m, q_dim, d, 0, 0, 0, 0, 0], attrs={"node_id": "wq_proj"}),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [q_o, wo], [a_o], u=[m, d, q_dim, 0, 0, 0, 0, 0], attrs={"node_id": "wo_proj"}),
    ])
    a_br = a_o
    if ws > 1:
        a_ar = _val("attn_ar", (m, d))
        nodes.append(IRNode(MG_OP_ALLREDUCE, MG_DTYPE_BF16, [a_br], [a_ar], u=[m * d, m, d, 0, 0, 0, 0, 0], attrs={"node_id": "attn_allreduce", "collective": True, "collective_kind": "all_reduce", "world_size": ws, "wire_codec": wire_codec}))
        a_br = a_ar
    x_mid, m_nw = _val("x_mid", (m, d)), _val("mlp_norm_w", (d,), True)
    wg, wu, wd = _val("w_gate", (inter, d), True), _val("w_up", (inter, d), True), _val("w_down", (d, inter), True)
    m_n, m_mid, m_out, y = _val("m_norm", (m, d)), _val("mlp_mid", (m, inter)), _val("mlp_out", (m, d)), _val("y", (m, d))
    nodes.extend([
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [x, a_br], [x_mid], u=[m * d, MG_EW_ADD, 0, 0, 0, 0, 0, 0], attrs={"node_id": "attn_res", "op_kind": "add"}),
        IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, [x_mid, None, m_nw], [m_n], u=[m, d, 0, 0, 0, 0, 0, 0], f=[eps, 0.0, 0.0, 0.0], attrs={"node_id": "mlp_norm", "eps": eps}),
        IRNode(MG_OP_GATE_UP_ACT, MG_DTYPE_BF16, [m_n, wg, wu], [m_mid], u=[m, inter, d, 1, 0, 0, 0, 0], attrs={"node_id": "moe_swiglu", "act_kind": "silu"}),
        IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [m_mid, wd], [m_out], u=[m, d, inter, 0, 0, 0, 0, 0], attrs={"node_id": "moe_down"}),
        IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [x_mid, m_out], [y], u=[m * d, MG_EW_ADD, 0, 0, 0, 0, 0, 0], attrs={"node_id": "mlp_res", "op_kind": "add"}),
    ])
    return MeshIRGraph(nodes=nodes, values=values, pass_log=["inkling2_compiled:build_visit_mesh_ir"], metadata={"model_type": cfg.model_type, "world_size": ws, "seq_len": m})


def compile_inkling2_step_to_solved_tile_graph(cfg: Inkling2CompiledConfig, *, node_arch: NodeArch | None = None, seq_len: int = 1, world_size: int = 1, wire_codec: str = "had6_pk", memory_budget_bytes: int | None = None) -> SolvedTileGraph:
    ir_graph = build_inkling2_visit_mesh_ir(cfg, seq_len=seq_len, world_size=world_size, wire_codec=wire_codec)
    return compile_to_solved_tile_graph(ir_graph, M5_MAX_NODE if node_arch is None else node_arch, output_names=["y"], memory_budget_bytes=memory_budget_bytes)


def compile_inkling2_solved_executor(
    cfg: Inkling2CompiledConfig, *, backend: str = "auto", node_arch: NodeArch | None = None, seq_len: int = 1,
    world_size: int = 1, rank: int = 0, wire_codec: str = "had6_pk", memory_budget_bytes: int | None = None,
    param_tensors: Mapping[str, torch.Tensor] | None = None, materialize_executor: bool = False,
) -> SolvedTileGraph | Any:
    req = ("metal" if platform.system() == "Darwin" else "cuda") if backend == "auto" else str(backend).strip().lower()
    if node_arch is None:
        from .hardware_model import RTX_5090_NODE
        eff_arch: NodeArch = RTX_5090_NODE if req in ("cuda", "sm120", "sass") else M5_MAX_NODE
    else:
        eff_arch = node_arch
    solved = compile_inkling2_step_to_solved_tile_graph(cfg, node_arch=eff_arch, seq_len=seq_len, world_size=world_size, wire_codec=wire_codec, memory_budget_bytes=memory_budget_bytes)
    if not materialize_executor:
        return solved
    packed = pack_weights_for_solved_graph(solved, dict(param_tensors)) if param_tensors else None
    bound = packed.packed_tensors if isinstance(packed, PackedWeightBundle) else param_tensors
    if req in ("metal", "mps", "air"):
        from .metal_solved_exec import CompiledMetalSolvedGraph
        return CompiledMetalSolvedGraph(solved, node_arch=eff_arch, param_tensors=bound, world_size=world_size, rank=rank)
    if req in ("cuda", "sm120", "sass"):
        from .sm120_backend import CompiledSM120MeshGraph
        return CompiledSM120MeshGraph(solved, param_tensors=dict(bound or {}), world_size=world_size, rank=rank, wire_codec=wire_codec)
    raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'metal', or 'cuda'")


def default_verify_ladder(max_verify_len: int) -> tuple[int, ...]:
    mv = int(max_verify_len)
    return () if mv < 2 else (tuple(sorted({3, 5, mv})) if mv >= 8 else (tuple(sorted({3, mv})) if mv >= 5 else (mv,)))


def plan_inkling2_codecs(cfg: Inkling2CompiledConfig, *, node_arch: Any = "m5_ultra", cluster: Any = None, m: int = 1, max_seq_len: int = 4096, max_avg_bpe: float = 5.2, temperature: float = 0.7) -> Any:
    mxfp8_set, n_layers = set(cfg.mxfp8_layers), int(cfg.num_hidden_layers)
    specs = [
        LayerCodecSpec(name=f"layers.{lid}.mlp", layer_idx=lid, m=max(1, int(m)), n=int(cfg.intermediate_size), k=int(cfg.hidden_size), fisher_sensitivity=1.6 if (lid in (0, n_layers - 1) or lid in mxfp8_set) else 1.0)
        for lid in range(n_layers)
    ]
    return optimize_network_codecs(specs, target=node_arch, cluster=cluster, max_avg_bpe=max_avg_bpe, temperature=temperature)


def compute_tau(cfg: Inkling2CompiledConfig, positions: Sequence[int]) -> tuple[float, ...]:
    if not cfg.log_scaling_n_floor or cfg.log_scaling_n_floor <= 0:
        return (1.0,) * len(positions)
    floor, alpha = float(cfg.log_scaling_n_floor), float(cfg.log_scaling_alpha)
    return tuple(1.0 + alpha * max(0.0, math.log(max(1.0, float(p)) / floor)) for p in positions)


def reset_inkling2_state(bundle: Any) -> None:
    if hasattr(bundle, "reset"):
        bundle.reset()


def run_inkling2_step(bundle: Any, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if hasattr(bundle, "run"):
        return bundle.run(inputs)
    raise TypeError(f"Expected compiled Inkling-2 executor with .run(), got {type(bundle).__name__}")


class Inkling2CompiledStep:
    """Compact compiled-step wrapper over ``SolvedTileGraph`` + ``pack_weights_for_solved_graph``."""

    def __init__(self, cfg: Inkling2CompiledConfig, *, seq_len: int = 1, world_size: int = 1, node_arch: NodeArch | None = None, executor: Any | None = None) -> None:
        self.cfg, self.seq_len, self.world_size, self.executor = cfg, int(seq_len), max(1, int(world_size)), executor
        self.solved = compile_inkling2_step_to_solved_tile_graph(cfg, node_arch=node_arch, seq_len=seq_len, world_size=world_size)

    def pack_weights(self, raw_weights: Mapping[str, torch.Tensor]) -> PackedWeightBundle:
        return pack_weights_for_solved_graph(self.solved, dict(raw_weights))

    def run(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.executor is None:
            raise RuntimeError("Inkling2CompiledStep has no materialized executor")
        return self.executor.run(inputs)


__all__ = [
    "Inkling2CompiledConfig", "Inkling2CompiledStep", "build_inkling2_visit_mesh_ir",
    "compile_inkling2_solved_executor", "compile_inkling2_step_to_solved_tile_graph",
    "compute_tau", "default_verify_ladder", "plan_inkling2_codecs", "reset_inkling2_state", "run_inkling2_step",
]
