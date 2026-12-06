# SPDX-License-Identifier: Apache-2.0
"""Declarative Inkling-2 MTP / DFly2 draft graph specs over ``SolvedTileGraph``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json, math, platform
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .adaptive_k import AdaptiveKController, MoEBandwidthModel
from .codec_algebra import ATOM_WIRE_BF16
from .codec_optimizer import PackedWeightBundle, pack_weights_for_solved_graph
from .graph_lowering_dp import SolvedTileGraph, compile_to_solved_tile_graph
from .hardware_model import M5_MAX_NODE, NodeArch
from .inkling2_compiled import Inkling2CompiledConfig
from .numerics_ir import (
    IRNode, IRValue, MG_BUF_ARENA, MG_BUF_WEIGHT, MG_DTYPE_BF16, MG_DTYPE_I32,
    MG_EW_ADD, MG_OP_ALLREDUCE, MG_OP_ELEMENTWISE, MG_OP_GATE_UP_ACT, MG_OP_LINEAR,
    MG_OP_RMS_NORM, MeshIRGraph,
)
from .shape_family import ShapeBucketSpec, SolvedShapeFamilyBundle, compile_shape_family_to_solved_tile_graphs
from .solver_dispatch import IndirectGridSpec

if TYPE_CHECKING:
    import torch


@dataclass
class Inkling2MTPConfig:
    """Declarative Inkling-2 Multi-Token Prediction (DSpark) drafter configuration."""

    hidden_size: int = 2304
    num_hidden_layers: int = 3
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 9216
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    local_layer_ids: tuple[int, ...] = (0, 2)
    sliding_window_size: int = 1024
    block_size: int = 8
    markov_rank: int = 256
    markov_head_type: str = "rnn_hidden"
    target_layer_ids: tuple[int, ...] = (5, 23, 41, 48)
    vocab_size: int = 200058
    padded_vocab_size: int = 201024
    final_logit_softcapping: float = 30.0
    kv_share_visit: int = 41
    model_max_length: int | None = None

    @classmethod
    def mini(cls) -> Inkling2MTPConfig:
        return cls()

    @classmethod
    def small(cls) -> Inkling2MTPConfig:
        return cls(
            hidden_size=4608, num_hidden_layers=5, num_attention_heads=48,
            num_key_value_heads=8, head_dim=128, intermediate_size=18432,
            local_layer_ids=(0, 1, 3, 4), target_layer_ids=(5, 11, 17, 23, 29, 35, 41, 48),
        )

    @classmethod
    def from_dicts(cls, mtp_cfg: Mapping[str, Any], text_cfg: Mapping[str, Any] | None = None) -> Inkling2MTPConfig:
        tc = text_cfg or {}
        v_unpad = int(tc.get("unpadded_vocab_size") or tc.get("vocab_size", 200058))
        v_pad = max(v_unpad, int(tc.get("padded_vocab_size") or tc.get("vocab_size", 201024)))
        raw_max = tc.get("max_position_embeddings") or tc.get("model_max_length")
        return cls(
            hidden_size=int(mtp_cfg["hidden_size"]), num_hidden_layers=int(mtp_cfg["num_hidden_layers"]),
            num_attention_heads=int(mtp_cfg["num_attention_heads"]), num_key_value_heads=int(mtp_cfg["num_key_value_heads"]),
            head_dim=int(mtp_cfg["head_dim"]), intermediate_size=int(mtp_cfg["intermediate_size"]),
            rms_norm_eps=float(mtp_cfg.get("rms_norm_eps", 1e-6)), rope_theta=float(mtp_cfg.get("rope_theta", 1_000_000.0)),
            local_layer_ids=tuple(int(x) for x in mtp_cfg.get("local_layer_ids", ())),
            sliding_window_size=int(mtp_cfg.get("sliding_window_size", 1024)),
            block_size=int(mtp_cfg.get("block_size", 8)), markov_rank=int(mtp_cfg.get("markov_rank", 256)),
            markov_head_type=str(mtp_cfg.get("markov_head_type", "rnn_hidden")),
            target_layer_ids=tuple(int(x) for x in mtp_cfg["target_layer_ids"]),
            vocab_size=v_unpad, padded_vocab_size=v_pad,
            final_logit_softcapping=float(tc.get("final_logit_softcapping", 30.0)),
            kv_share_visit=int(mtp_cfg.get("kv_share_visit", 41)),
            model_max_length=int(raw_max) if raw_max is not None else None,
        )

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> Inkling2MTPConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        return cls.from_dicts(raw["mtp_config"], raw.get("text_config", raw.get("llm_config", raw)))

    def to_mtp_dict(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size, "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads, "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim, "intermediate_size": self.intermediate_size,
            "rms_norm_eps": self.rms_norm_eps, "rope_theta": self.rope_theta,
            "local_layer_ids": list(self.local_layer_ids), "sliding_window_size": self.sliding_window_size,
            "block_size": self.block_size, "markov_rank": self.markov_rank,
            "markov_head_type": self.markov_head_type, "target_layer_ids": list(self.target_layer_ids),
        }


@dataclass
class DFly2DraftConfig:
    """Declarative DFly2 sparse-indexed draft head configuration."""

    hidden_size: int = 2304
    intermediate_size: int = 5632
    num_heads: int = 24
    num_kv_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 200058
    padded_vocab_size: int = 201024
    rms_norm_eps: float = 1e-6
    block_size: int = 8
    final_logit_softcapping: float = 30.0
    target_tap_visits: tuple[int, ...] = (5, 23, 41, 48)
    kv_share_visit: int = 41
    local_window: int = 128
    sparse_far_k: int = 112
    markov_rank: int = 256
    enable_markov_head: bool = True

    @classmethod
    def from_target_config(cls, cfg: Inkling2CompiledConfig, *, n_kv_local: int | None = None) -> DFly2DraftConfig:
        kv_h = cfg.num_key_value_heads if n_kv_local is None else int(n_kv_local)
        q_h = cfg.num_attention_heads if n_kv_local is None else max(kv_h, cfg.num_attention_heads // max(1, cfg.num_key_value_heads // kv_h))
        return cls(
            hidden_size=cfg.hidden_size, intermediate_size=5632 if cfg.is_looped else 11264,
            num_heads=q_h, num_kv_heads=kv_h, head_dim=cfg.head_dim,
            vocab_size=cfg.vocab_size, padded_vocab_size=cfg.padded_vocab_size,
            rms_norm_eps=cfg.rms_norm_eps, final_logit_softcapping=cfg.final_logit_softcapping,
            target_tap_visits=(5, 23, 41, 48) if cfg.is_looped else (5, 11, 17, 23, 29, 35, 41, 48),
            kv_share_visit=41,
        )


def _build_draft_backbone_mesh_ir(
    *, tag: str, batch_tokens: int, hidden_size: int, num_layers: int, num_heads: int,
    head_dim: int, intermediate_size: int, vocab_size: int, markov_rank: int,
    rms_norm_eps: float, world_size: int = 1, include_unembed: bool = True, wire_codec: str = "had6_pk",
) -> MeshIRGraph:
    ws, m, d = max(1, int(world_size)), max(1, int(batch_tokens)), int(hidden_size)
    q_dim, inter = max(64, (int(num_heads) * int(head_dim)) // ws), max(64, int(intermediate_size) // ws)
    v, r_mk = max(64, int(vocab_size) // ws), max(16, int(markov_rank))
    values: dict[str, IRValue] = {}
    nodes: list[IRNode] = []

    def _val(name: str, shape: tuple[int, ...], wgt: bool = False) -> str:
        values[name] = IRValue(name, shape, MG_DTYPE_BF16, math.prod(shape) * 2, buf_kind=MG_BUF_WEIGHT if wgt else MG_BUF_ARENA, is_persistent=wgt, codec_expr=ATOM_WIRE_BF16)
        return name

    ind_edge = f"{tag}_dispatch_args"
    values[ind_edge] = IRValue(ind_edge, (3,), MG_DTYPE_I32, 12, buf_kind=MG_BUF_ARENA, is_persistent=True)
    ind_spec = IndirectGridSpec(indirect_edge=ind_edge, max_grid=(m, 1, 1))
    cur = _val("tap_in", (m, d))
    for lid in range(max(1, int(num_layers))):
        p = f"{tag}_l{lid}"
        an_w, wq, wo = _val(f"{p}_an_w", (d,), True), _val(f"{p}_wq", (q_dim, d), True), _val(f"{p}_wo", (d, q_dim), True)
        hn, qo, ao = _val(f"{p}_hn", (m, d)), _val(f"{p}_qo", (m, q_dim)), _val(f"{p}_ao", (m, d))
        nodes.extend([
            IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, [cur, None, an_w], [hn], u=[m, d, 0, 0, 0, 0, 0, 0], f=[rms_norm_eps, 0.0, 0.0, 0.0], attrs={"node_id": f"{p}_attn_norm", "eps": rms_norm_eps, "indirect_grid_spec": ind_spec}),
            IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [hn, wq], [qo], u=[m, q_dim, d, 0, 0, 0, 0, 0], attrs={"node_id": f"{p}_wq", "indirect_grid_spec": ind_spec}),
            IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [qo, wo], [ao], u=[m, d, q_dim, 0, 0, 0, 0, 0], attrs={"node_id": f"{p}_wo", "indirect_grid_spec": ind_spec}),
        ])
        a_br = ao
        if ws > 1:
            a_ar = _val(f"{p}_ar", (m, d))
            nodes.append(IRNode(MG_OP_ALLREDUCE, MG_DTYPE_BF16, [a_br], [a_ar], u=[m * d, m, d, 0, 0, 0, 0, 0], attrs={"node_id": f"{p}_ar", "collective": True, "collective_kind": "all_reduce", "world_size": ws, "wire_codec": wire_codec}))
            a_br = a_ar
        x_mid, mn_w = _val(f"{p}_xmid", (m, d)), _val(f"{p}_mn_w", (d,), True)
        wg, wu, wd = _val(f"{p}_wg", (inter, d), True), _val(f"{p}_wu", (inter, d), True), _val(f"{p}_wd", (d, inter), True)
        mn, mid, mo, x_next = _val(f"{p}_mn", (m, d)), _val(f"{p}_mid", (m, inter)), _val(f"{p}_mo", (m, d)), _val(f"{p}_out", (m, d))
        nodes.extend([
            IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [cur, a_br], [x_mid], u=[m * d, MG_EW_ADD, 0, 0, 0, 0, 0, 0], attrs={"node_id": f"{p}_attn_res", "op_kind": "add"}),
            IRNode(MG_OP_RMS_NORM, MG_DTYPE_BF16, [x_mid, None, mn_w], [mn], u=[m, d, 0, 0, 0, 0, 0, 0], f=[rms_norm_eps, 0.0, 0.0, 0.0], attrs={"node_id": f"{p}_mlp_norm", "eps": rms_norm_eps}),
            IRNode(MG_OP_GATE_UP_ACT, MG_DTYPE_BF16, [mn, wg, wu], [mid], u=[m, inter, d, 1, 0, 0, 0, 0], attrs={"node_id": f"{p}_swiglu", "act_kind": "silu"}),
            IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [mid, wd], [mo], u=[m, d, inter, 0, 0, 0, 0, 0], attrs={"node_id": f"{p}_wdown"}),
            IRNode(MG_OP_ELEMENTWISE, MG_DTYPE_BF16, [x_mid, mo], [x_next], u=[m * d, MG_EW_ADD, 0, 0, 0, 0, 0, 0], attrs={"node_id": f"{p}_mlp_res", "op_kind": "add"}),
        ])
        cur = x_next

    mk_w, mk_h = _val(f"{tag}_markov_w", (r_mk, d), True), _val(f"{tag}_markov_h", (m, r_mk))
    nodes.append(IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [cur, mk_w], [mk_h], u=[m, r_mk, d, 0, 0, 0, 0, 0], attrs={"node_id": f"{tag}_markov_proj"}))
    out_edge = mk_h
    if include_unembed:
        lm_w, logits = _val(f"{tag}_unembed_w", (v, d), True), _val("draft_logits", (m, v))
        nodes.append(IRNode(MG_OP_LINEAR, MG_DTYPE_BF16, [cur, lm_w], [logits], u=[m, v, d, 0, 0, 0, 0, 0], attrs={"node_id": f"{tag}_lm_head"}))
        out_edge = logits
    return MeshIRGraph(nodes=nodes, values=values, pass_log=[f"inkling2_draft:build_{tag}_mesh_ir"], metadata={"tag": tag, "batch_tokens": m, "world_size": ws, "output_edge": out_edge})


def build_inkling2_mtp_mesh_ir(cfg: Inkling2MTPConfig, *, batch_tokens: int | None = None, world_size: int = 1, include_unembed: bool = True, wire_codec: str = "had6_pk") -> MeshIRGraph:
    return _build_draft_backbone_mesh_ir(
        tag="mtp", batch_tokens=cfg.block_size if batch_tokens is None else int(batch_tokens),
        hidden_size=cfg.hidden_size, num_layers=cfg.num_hidden_layers, num_heads=cfg.num_attention_heads,
        head_dim=cfg.head_dim, intermediate_size=cfg.intermediate_size, vocab_size=cfg.padded_vocab_size,
        markov_rank=cfg.markov_rank, rms_norm_eps=cfg.rms_norm_eps, world_size=world_size,
        include_unembed=include_unembed, wire_codec=wire_codec,
    )


def build_inkling2_dfly2_mesh_ir(cfg: DFly2DraftConfig, *, batch_tokens: int | None = None, world_size: int = 1, include_unembed: bool = True, wire_codec: str = "had6_pk") -> MeshIRGraph:
    return _build_draft_backbone_mesh_ir(
        tag="dfly2", batch_tokens=cfg.block_size if batch_tokens is None else int(batch_tokens),
        hidden_size=cfg.hidden_size, num_layers=2, num_heads=cfg.num_heads, head_dim=cfg.head_dim,
        intermediate_size=cfg.intermediate_size, vocab_size=cfg.padded_vocab_size,
        markov_rank=cfg.markov_rank, rms_norm_eps=cfg.rms_norm_eps, world_size=world_size,
        include_unembed=include_unembed, wire_codec=wire_codec,
    )


def compile_inkling2_mtp_solved_graph(cfg: Inkling2MTPConfig, *, node_arch: NodeArch | None = None, batch_tokens: int | None = None, world_size: int = 1, include_unembed: bool = True, wire_codec: str = "had6_pk", memory_budget_bytes: int | None = None) -> SolvedTileGraph:
    ir = build_inkling2_mtp_mesh_ir(cfg, batch_tokens=batch_tokens, world_size=world_size, include_unembed=include_unembed, wire_codec=wire_codec)
    return compile_to_solved_tile_graph(ir, M5_MAX_NODE if node_arch is None else node_arch, output_names=[str(ir.metadata["output_edge"])], memory_budget_bytes=memory_budget_bytes)


def compile_inkling2_dfly2_solved_graph(cfg: DFly2DraftConfig, *, node_arch: NodeArch | None = None, batch_tokens: int | None = None, world_size: int = 1, include_unembed: bool = True, wire_codec: str = "had6_pk", memory_budget_bytes: int | None = None) -> SolvedTileGraph:
    ir = build_inkling2_dfly2_mesh_ir(cfg, batch_tokens=batch_tokens, world_size=world_size, include_unembed=include_unembed, wire_codec=wire_codec)
    return compile_to_solved_tile_graph(ir, M5_MAX_NODE if node_arch is None else node_arch, output_names=[str(ir.metadata["output_edge"])], memory_budget_bytes=memory_budget_bytes)


def compile_batched_mtp_shape_family(cfg: Inkling2MTPConfig, *, max_batch: int = 8, node_arch: NodeArch | None = None, world_size: int = 1) -> SolvedShapeFamilyBundle:
    buckets = tuple(ShapeBucketSpec(name=f"mtp_b{b}", symbols={"B": b, "M": b * cfg.block_size}) for b in sorted({1, min(2, max_batch), min(4, max_batch), max(1, int(max_batch))}))
    return compile_shape_family_to_solved_tile_graphs(lambda spec: build_inkling2_mtp_mesh_ir(cfg, batch_tokens=spec.symbols["M"], world_size=world_size), buckets, M5_MAX_NODE if node_arch is None else node_arch)


class Inkling2MTPDrafter:
    """Thin MTP drafter executor holding a ``SolvedTileGraph`` + packed weights."""

    def __init__(self, cfg: Inkling2MTPConfig, solved: SolvedTileGraph, *, packed_weights: PackedWeightBundle | None = None, executor: Any | None = None) -> None:
        self.cfg, self.solved, self.packed_weights, self.executor = cfg, solved, packed_weights, executor

    def run(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.executor is None:
            raise RuntimeError("Inkling2MTPDrafter has no materialized backend executor")
        return self.executor.run(inputs)


class CompiledDFly2Drafter:
    """Thin DFly2 drafter executor holding a ``SolvedTileGraph`` + packed weights."""

    def __init__(self, cfg: DFly2DraftConfig, solved: SolvedTileGraph, *, packed_weights: PackedWeightBundle | None = None, executor: Any | None = None) -> None:
        self.cfg, self.solved, self.packed_weights, self.executor = cfg, solved, packed_weights, executor

    def run(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.executor is None:
            raise RuntimeError("CompiledDFly2Drafter has no materialized backend executor")
        return self.executor.run(inputs)


def _materialize_draft_executor(solved: SolvedTileGraph, *, backend: str, node_arch: NodeArch, world_size: int, rank: int, param_tensors: Mapping[str, torch.Tensor] | None, wire_codec: str) -> tuple[PackedWeightBundle | None, Any]:
    packed = pack_weights_for_solved_graph(solved, dict(param_tensors)) if param_tensors else None
    bound = packed.packed_tensors if isinstance(packed, PackedWeightBundle) else param_tensors
    if backend in ("metal", "mps", "air"):
        from .metal_solved_exec import CompiledMetalSolvedGraph
        return packed, CompiledMetalSolvedGraph(solved, node_arch=node_arch, param_tensors=bound, world_size=world_size, rank=rank)
    if backend in ("cuda", "sm120", "sass"):
        from .sm120_backend import CompiledSM120MeshGraph
        return packed, CompiledSM120MeshGraph(solved, param_tensors=dict(bound or {}), world_size=world_size, rank=rank, wire_codec=wire_codec)
    raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'metal', or 'cuda'")


def compile_inkling2_mtp_drafter(
    cfg: Inkling2MTPConfig | None = None, *, model_dir: str | Path | None = None, backend: str = "auto",
    node_arch: NodeArch | None = None, batch_tokens: int | None = None, world_size: int = 1, rank: int = 0,
    wire_codec: str = "had6_pk", param_tensors: Mapping[str, torch.Tensor] | None = None, materialize_executor: bool = False,
) -> Inkling2MTPDrafter:
    eff_cfg = cfg if cfg is not None else (Inkling2MTPConfig.from_model_dir(model_dir) if model_dir is not None else Inkling2MTPConfig.mini())
    req = ("metal" if platform.system() == "Darwin" else "cuda") if backend == "auto" else str(backend).lower()
    if node_arch is None:
        from .hardware_model import RTX_5090_NODE
        eff_arch: NodeArch = RTX_5090_NODE if req in ("cuda", "sm120", "sass") else M5_MAX_NODE
    else:
        eff_arch = node_arch
    solved = compile_inkling2_mtp_solved_graph(eff_cfg, node_arch=eff_arch, batch_tokens=batch_tokens, world_size=world_size, wire_codec=wire_codec)
    if not materialize_executor:
        return Inkling2MTPDrafter(eff_cfg, solved)
    packed, ex = _materialize_draft_executor(solved, backend=req, node_arch=eff_arch, world_size=world_size, rank=rank, param_tensors=param_tensors, wire_codec=wire_codec)
    return Inkling2MTPDrafter(eff_cfg, solved, packed_weights=packed, executor=ex)


def compile_inkling2_dfly2_drafter(
    cfg: DFly2DraftConfig | None = None, *, backend: str = "auto", node_arch: NodeArch | None = None,
    batch_tokens: int | None = None, world_size: int = 1, rank: int = 0, wire_codec: str = "had6_pk",
    param_tensors: Mapping[str, torch.Tensor] | None = None, materialize_executor: bool = False,
) -> CompiledDFly2Drafter:
    eff_cfg = DFly2DraftConfig() if cfg is None else cfg
    req = ("metal" if platform.system() == "Darwin" else "cuda") if backend == "auto" else str(backend).lower()
    if node_arch is None:
        from .hardware_model import RTX_5090_NODE
        eff_arch: NodeArch = RTX_5090_NODE if req in ("cuda", "sm120", "sass") else M5_MAX_NODE
    else:
        eff_arch = node_arch
    solved = compile_inkling2_dfly2_solved_graph(eff_cfg, node_arch=eff_arch, batch_tokens=batch_tokens, world_size=world_size, wire_codec=wire_codec)
    if not materialize_executor:
        return CompiledDFly2Drafter(eff_cfg, solved)
    packed, ex = _materialize_draft_executor(solved, backend=req, node_arch=eff_arch, world_size=world_size, rank=rank, param_tensors=param_tensors, wire_codec=wire_codec)
    return CompiledDFly2Drafter(eff_cfg, solved, packed_weights=packed, executor=ex)


class Inkling2SpeculativeRunner:
    """Thin speculative decode coordinator binding target/draft ``SolvedTileGraph``s + ``AdaptiveKController``."""

    def __init__(self, target_cfg: Inkling2CompiledConfig, drafter: Inkling2MTPDrafter | CompiledDFly2Drafter, *, verify_lens: Sequence[int] = (3, 5, 8), tp_size: int = 1) -> None:
        self.target_cfg, self.drafter = target_cfg, drafter
        self.adaptive_k = AdaptiveKController(MoEBandwidthModel.from_inkling2_config(target_cfg, tp_size=tp_size, draft_cfg=drafter.cfg), verify_lens=verify_lens)

    def choose_draft_k(self) -> int:
        return self.adaptive_k.choose_draft_k()


__all__ = [
    "CompiledDFly2Drafter", "DFly2DraftConfig", "Inkling2MTPConfig", "Inkling2MTPDrafter",
    "Inkling2SpeculativeRunner", "build_inkling2_dfly2_mesh_ir", "build_inkling2_mtp_mesh_ir",
    "compile_batched_mtp_shape_family", "compile_inkling2_dfly2_drafter", "compile_inkling2_dfly2_solved_graph",
    "compile_inkling2_mtp_drafter", "compile_inkling2_mtp_solved_graph",
]
