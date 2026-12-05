# SPDX-License-Identifier: Apache-2.0
"""Unified AOT Factorized Speculative Draft Forward + Backward Compiler.

Defines `FactorizedDraftFwdBwdStep` strictly as a meta-traced PyTorch FX source
DSL lowered AOT to:
  - Apple Silicon Metal 4 + literal Apple AIR (`compile_factorized_draft_metal`,
    via `compile_fx_to_metal(..., lowering_backend="air")` + `libmesh-graph.dylib`)
  - NVIDIA SM120 CUDA SASS (`compile_factorized_draft(..., backend="cuda")`)

Key guarantees:
  - Zero eager PyTorch runtime execution (`EagerPyTorchGuardMode` remains armed).
  - Supports all 4 factorized draft topologies:
      * ``"parallel_block"``        (mask_mode=0: bidirectional intra-block + gathered ctx)
      * ``"parallel_block_markov"`` (mask_mode=0 + rank-R gated Markov refinement head)
      * ``"short_recurrence"``      (mask_mode=1: strict causal intra-block dk <= q_slot)
      * ``"block_recurrent"``       (mask_mode=2: sub-block causal (dk//sb) <= (q_slot//sb))
  - Supports all 3 KV source modes:
      * ``"target_shared"`` (frozen target context KV; zero ctx KV backward work)
      * ``"own_draft"``     (SSA exact `d_ctx_k, d_ctx_v` via `MG_OP_DRAFT_GATHER_GQA_BWD_CTX`)
      * ``"hybrid"``        (learned residual context KV adapter + exact `d_ctx_k, d_ctx_v`)
  - Zero ``[N, V]`` HBM logit allocation: top-k distillation CE + `d_hidden` execute
    in chunked threadgroup SRAM (`MG_OP_LM_HEAD_TOPK_CE_BWD`), supporting both full
    vocab ``V`` and reduced ``d2t`` draft vocab ``V_draft``.
  - All surrounding linear / RMSNorm / elementwise / concat / embedding ops lower to
    literal Apple AIR in the exact same ``MTLCommandBuffer`` and unified page-table arena.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import platform
from typing import Any, Callable

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from . import adjoint_tape as _adjoint_tape
from .adjoint_tape import _AdjointTape, build_adjoint_fx_graph
from .codec_registry import DataDomain, StorageCodec
from .eager_guard import allow_compiler_frontend as _allow_frontend
from .fx_metal import CompiledFXMetal, compile_fx_to_metal
from .graph_lowering_dp import SolvedTileGraph, compile_to_solved_tile_graph
from .hardware_model import NodeArch
from .numerics_ir import (
    IRNode,
    IRValue,
    MG_BUF_ARENA,
    MG_BUF_WEIGHT,
    MG_DRAFT_MASK_BLOCK_RECURRENT,
    MG_DRAFT_MASK_CAUSAL,
    MG_DRAFT_MASK_PARALLEL,
    MG_DTYPE_BF16,
    MG_EW_ADD,
    MG_OP_ALLREDUCE,
    MG_OP_ELEMENTWISE,
    MG_OP_GATE_UP_ACT,
    MG_OP_LINEAR,
    MG_OP_QUANT_MATERIALIZE,
    MG_OP_RMS_NORM,
    MeshIRGraph,
)
from .tile_graph_ad import DifferentiatedGraphResult, differentiate_mesh_ir_graph


VALID_TOPOLOGIES: frozenset[str] = frozenset({
    "parallel_block",
    "parallel_block_markov",
    "short_recurrence",
    "block_recurrent",
})

VALID_KV_SOURCES: frozenset[str] = frozenset({
    "target_shared",
    "own_draft",
    "hybrid",
})


def topology_mask_mode(topology: str) -> int:
    if topology in ("parallel_block", "parallel_block_markov"):
        return MG_DRAFT_MASK_PARALLEL
    if topology == "short_recurrence":
        return MG_DRAFT_MASK_CAUSAL
    if topology == "block_recurrent":
        return MG_DRAFT_MASK_BLOCK_RECURRENT
    raise ValueError(f"Unsupported factorized draft topology {topology!r}; expected one of {sorted(VALID_TOPOLOGIES)}")


@dataclass(frozen=True)
class FactorizedDraftConfig:
    """Static architecture & compile-time shape specification for a factorized draft step."""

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
        if self.topology not in VALID_TOPOLOGIES:
            raise ValueError(f"Invalid topology {self.topology!r}; expected one of {sorted(VALID_TOPOLOGIES)}")
        if self.kv_source not in VALID_KV_SOURCES:
            raise ValueError(f"Invalid kv_source {self.kv_source!r}; expected one of {sorted(VALID_KV_SOURCES)}")
        if self.num_heads <= 0 or self.num_kv_heads <= 0 or (self.num_heads % self.num_kv_heads) != 0:
            raise ValueError(f"num_heads ({self.num_heads}) must be a positive multiple of num_kv_heads ({self.num_kv_heads})")
        if self.block_size <= 0 or self.num_blocks <= 0 or self.num_layers <= 0:
            raise ValueError("block_size, num_blocks, and num_layers must be positive")
        if self.sub_block_size <= 0:
            raise ValueError("sub_block_size must be positive")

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


class _FactorizedDraftLayer(nn.Module):
    """Single factorized draft transformer block (meta-traceable AOT FX source DSL)."""

    def __init__(self, cfg: FactorizedDraftConfig, *, include_optimizer_step: bool = False) -> None:
        super().__init__()
        d = cfg.hidden_size
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        inter = cfg.intermediate_size

        self.attn_norm_w = nn.Parameter(torch.ones(d, dtype=torch.bfloat16), requires_grad=False)
        self.mlp_norm_w = nn.Parameter(torch.ones(d, dtype=torch.bfloat16), requires_grad=False)

        def _reg_trainable(name: str, shape: tuple[int, ...]) -> None:
            if include_optimizer_step:
                self.register_buffer(name, torch.zeros(shape, dtype=torch.bfloat16))
                self.register_buffer(f"{name}_m", torch.zeros(shape, dtype=torch.float32))
                self.register_buffer(f"{name}_v", torch.zeros(shape, dtype=torch.float32))
            else:
                setattr(self, name, nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16), requires_grad=False))
                setattr(self, f"{name}_m", None)
                setattr(self, f"{name}_v", None)

        _reg_trainable("wq", (q_dim, d))
        _reg_trainable("wk", (kv_dim, d))
        _reg_trainable("wv", (kv_dim, d))
        _reg_trainable("wo", (d, q_dim))

        if cfg.kv_source == "hybrid":
            _reg_trainable("ctx_k_adapter", (kv_dim, kv_dim))
            _reg_trainable("ctx_v_adapter", (kv_dim, kv_dim))
        else:
            self.ctx_k_adapter = None
            self.ctx_k_adapter_m = None
            self.ctx_k_adapter_v = None
            self.ctx_v_adapter = None
            self.ctx_v_adapter_m = None
            self.ctx_v_adapter_v = None

        _reg_trainable("w_gate", (inter, d))
        _reg_trainable("w_up", (inter, d))
        _reg_trainable("w_down", (d, inter))


class _DraftMlpResidualFwd(nn.Module):
    """Stateless single-layer RMSNorm + SwiGLU + Linear residual forward for auto-adjoint tracing."""

    def __init__(self, eps: float) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(
        self,
        x: torch.Tensor,
        mlp_norm_w: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
    ) -> torch.Tensor:
        m_norm = _adjoint_tape.rms_norm(x, mlp_norm_w, self.eps)
        gate = F.linear(m_norm, w_gate)
        up = F.linear(m_norm, w_up)
        mid = _adjoint_tape.swiglu(gate, up)
        return x + F.linear(mid, w_down)


class _DraftFinalNormFwd(nn.Module):
    """Stateless RMSNorm forward for auto-adjoint tracing."""

    def __init__(self, eps: float) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _adjoint_tape.rms_norm(x, weight, self.eps)


class _FactorizedDraftResidualBlock(nn.Module):
    """Pure-forward residual / RMSNorm / Linear / SwiGLU / optional FWHT-64 layer."""

    def __init__(
        self,
        cfg: FactorizedDraftConfig,
        *,
        use_fwht64: bool = False,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        d = cfg.hidden_size
        q_dim = cfg.num_heads * cfg.head_dim
        inter = cfg.intermediate_size
        self.eps = float(cfg.rms_norm_eps)
        self.use_fwht64 = bool(use_fwht64)

        kw: dict[str, Any] = {"dtype": dtype}
        if device is not None:
            kw["device"] = device

        self.attn_norm_w = nn.Parameter(torch.ones(d, **kw))
        self.wq = nn.Parameter(torch.empty((q_dim, d), **kw))
        self.wo = nn.Parameter(torch.empty((d, q_dim), **kw))
        self.mlp_norm_w = nn.Parameter(torch.ones(d, **kw))
        self.w_gate = nn.Parameter(torch.empty((inter, d), **kw))
        self.w_up = nn.Parameter(torch.empty((inter, d), **kw))
        self.w_down = nn.Parameter(torch.empty((d, inter), **kw))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_norm = _adjoint_tape.rms_norm(x, self.attn_norm_w, self.eps)
        q = F.linear(h_norm, self.wq)
        attn_proj = F.linear(q, self.wo)
        x_post_attn = x + attn_proj

        m_norm = _adjoint_tape.rms_norm(x_post_attn, self.mlp_norm_w, self.eps)
        gate = F.linear(m_norm, self.w_gate)
        up = F.linear(m_norm, self.w_up)
        mid = _adjoint_tape.swiglu(gate, up)
        mlp_out = F.linear(mid, self.w_down)
        if self.use_fwht64:
            mlp_out = _adjoint_tape.fwht64(mlp_out)
        return x_post_attn + mlp_out


class FactorizedDraftResidualForward(nn.Module):
    """Forward-only residual/RMSNorm/SwiGLU/Linear/FWHT stack for ``build_adjoint_fx_graph``."""

    def __init__(
        self,
        cfg: FactorizedDraftConfig,
        *,
        use_fwht64: bool | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
        seed: int = 1234,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        eff_fwht = (cfg.hidden_size % 64 == 0) if use_fwht64 is None else bool(use_fwht64)
        if eff_fwht and (cfg.hidden_size % 64) != 0:
            raise ValueError(
                f"use_fwht64=True requires hidden_size divisible by 64, got {cfg.hidden_size}"
            )
        self.use_fwht64 = eff_fwht
        self.eps = float(cfg.rms_norm_eps)

        kw: dict[str, Any] = {"dtype": dtype}
        if device is not None:
            kw["device"] = device

        self.layers = nn.ModuleList(
            _FactorizedDraftResidualBlock(
                cfg,
                use_fwht64=eff_fwht,
                dtype=dtype,
                device=device,
            )
            for _ in range(cfg.num_layers)
        )
        self.final_norm_w = nn.Parameter(torch.ones(cfg.hidden_size, **kw))

        # Deterministically populate non-meta parameters without eager compute ops.
        if self.final_norm_w.device.type != "meta":
            with _allow_frontend("factorized_draft.init_auto_adjoint_params"), torch.no_grad():
                gen = torch.Generator(device="cpu")
                gen.manual_seed(int(seed))
                for name, p in self.named_parameters():
                    if name.endswith("_norm_w"):
                        vals = torch.empty(p.shape, dtype=torch.float32).uniform_(
                            0.85, 1.15, generator=gen
                        )
                    else:
                        fan_in = int(p.shape[-1]) if p.ndim >= 2 else 1
                        std = min(0.08, 0.5 / math.sqrt(max(fan_in, 1)))
                        vals = torch.randn(p.shape, dtype=torch.float32, generator=gen) * std
                    p.copy_(vals.to(device=p.device, dtype=p.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return _adjoint_tape.rms_norm(h, self.final_norm_w, self.eps)


def build_factorized_draft_auto_adjoint_graph(
    cfg_or_mod: FactorizedDraftConfig | FactorizedDraftFwdBwdStep,
    *,
    use_fwht64: bool | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
    seed: int = 1234,
    placement_map: Mapping[str, Any] | None = None,
    codec_map: Mapping[str, Any] | None = None,
    custom_vjps: Mapping[str, Any] | None = None,
) -> fx.GraphModule:
    """Trace forward residual/RMSNorm/SwiGLU/Linear/FWHT blocks and auto-generate joint fwd+bwd FX graph.

    Uses ``adjoint_tape.build_adjoint_fx_graph`` with zero hand-coded reverse-mode
    mirror for the traced blocks. Passes cleanly under ``EagerPyTorchGuardMode`` and
    ``meta`` tracing.
    """
    src_mod: FactorizedDraftFwdBwdStep | None = None
    if isinstance(cfg_or_mod, FactorizedDraftFwdBwdStep):
        src_mod = cfg_or_mod
        cfg = cfg_or_mod.cfg
    else:
        cfg = cfg_or_mod

    fwd_mod = FactorizedDraftResidualForward(
        cfg,
        use_fwht64=use_fwht64,
        dtype=dtype,
        device=device,
        seed=seed,
    )
    if src_mod is not None and fwd_mod.final_norm_w.device.type != "meta":
        with _allow_frontend("factorized_draft.copy_weights_to_auto_adjoint"), torch.no_grad():
            for dst_l, src_l in zip(fwd_mod.layers, src_mod.layers):
                for attr in ("attn_norm_w", "wq", "wo", "mlp_norm_w", "w_gate", "w_up", "w_down"):
                    src_t = getattr(src_l, attr)
                    if src_t.device.type != "meta":
                        getattr(dst_l, attr).copy_(src_t.to(device=fwd_mod.final_norm_w.device, dtype=dtype))
            if src_mod.final_norm_w.device.type != "meta":
                fwd_mod.final_norm_w.copy_(
                    src_mod.final_norm_w.to(device=fwd_mod.final_norm_w.device, dtype=dtype)
                )

    fwd_gm = fx.symbolic_trace(fwd_mod)
    return build_adjoint_fx_graph(
        fwd_gm,
        placement_map=placement_map,
        codec_map=codec_map,
        custom_vjps=custom_vjps,
    )


@dataclass(frozen=True)
class FactorizedDraftTileGraphADResult:
    """Result of differentiating the factorized draft residual stack via ``tile_graph_ad``.

    Bridge from ``factorized_draft_compiled`` to the unified symbolic ``MeshIRGraph`` AD
    engine (``tile_graph_ad.differentiate_mesh_ir_graph``) and whole-graph lowering DP
    (``compile_to_solved_tile_graph``), with zero PyTorch FX tracing or ``_AdjointTape``.

    Remaining ``_AdjointTape`` coupling (preserved for 100% compatibility until Wave D/F):
      - ``FactorizedDraftFwdBwdStep.forward`` FX-traces custom ops
        (``draft_gather_gqa_fwd/bwd/bwd_ctx``, ``lm_head_topk_ce_bwd``, ``opt_adamw_step``)
        into a single AOT ``torch.export`` program using ``_AdjointTape`` cotangent tracking.
      - ``build_factorized_draft_auto_adjoint_graph`` returns an ``fx.GraphModule`` for
        FX-level callers via ``adjoint_tape.build_adjoint_fx_graph``.
    """

    cfg: FactorizedDraftConfig
    fwd_graph: MeshIRGraph
    ad_result: DifferentiatedGraphResult
    solved_graph: SolvedTileGraph | None = None


def build_factorized_draft_residual_mesh_ir(
    cfg: FactorizedDraftConfig,
    *,
    use_fwht64: bool | None = None,
    world_size: int = 1,
    wire_codec: str = "had6_pk",
) -> MeshIRGraph:
    """Construct the pure-forward ``MeshIRGraph`` for ``FactorizedDraftResidualForward``."""
    eff_fwht = (cfg.hidden_size % 64 == 0) if use_fwht64 is None else bool(use_fwht64)
    if eff_fwht and (cfg.hidden_size % 64) != 0:
        raise ValueError(
            f"use_fwht64=True requires hidden_size divisible by 64, got {cfg.hidden_size}"
        )

    n_tok = cfg.total_tokens
    d = cfg.hidden_size
    q_dim = cfg.num_heads * cfg.head_dim
    inter = cfg.intermediate_size
    eps = float(cfg.rms_norm_eps)
    ws = max(1, int(world_size))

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

    cur = _act("x", (n_tok, d))
    for lid in range(cfg.num_layers):
        p = f"l{lid}"
        attn_nw = _wgt(f"{p}_attn_norm_w", (d,))
        wq = _wgt(f"{p}_wq", (q_dim, d))
        wo = _wgt(f"{p}_wo", (d, q_dim))
        mlp_nw = _wgt(f"{p}_mlp_norm_w", (d,))
        w_gate = _wgt(f"{p}_w_gate", (inter, d))
        w_up = _wgt(f"{p}_w_up", (inter, d))
        w_down = _wgt(f"{p}_w_down", (d, inter))

        h_norm = _act(f"{p}_h_norm", (n_tok, d))
        q = _act(f"{p}_q", (n_tok, q_dim))
        attn_proj = _act(f"{p}_attn_proj", (n_tok, d))
        x_post_attn = _act(f"{p}_x_post_attn", (n_tok, d))

        nodes.append(
            IRNode(
                kind=MG_OP_RMS_NORM,
                mg_dtype=MG_DTYPE_BF16,
                inputs=[cur, None, attn_nw],
                outputs=[h_norm],
                u=[n_tok, d, 0, 0, 0, 0, 0, 0],
                f=[eps, 0.0, 0.0, 0.0],
                attrs={"node_id": f"{p}_attn_norm", "eps": eps},
            )
        )
        nodes.append(
            IRNode(
                kind=MG_OP_LINEAR,
                mg_dtype=MG_DTYPE_BF16,
                inputs=[h_norm, wq],
                outputs=[q],
                u=[n_tok, q_dim, d, 0, 0, 0, 0, 0],
                attrs={"node_id": f"{p}_wq_proj"},
            )
        )
        nodes.append(
            IRNode(
                kind=MG_OP_LINEAR,
                mg_dtype=MG_DTYPE_BF16,
                inputs=[q, wo],
                outputs=[attn_proj],
                u=[n_tok, d, q_dim, 0, 0, 0, 0, 0],
                attrs={"node_id": f"{p}_wo_proj"},
            )
        )
        nodes.append(
            IRNode(
                kind=MG_OP_ELEMENTWISE,
                mg_dtype=MG_DTYPE_BF16,
                inputs=[cur, attn_proj],
                outputs=[x_post_attn],
                u=[n_tok * d, MG_EW_ADD, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": f"{p}_attn_res", "op_kind": "add"},
            )
        )

        m_norm = _act(f"{p}_m_norm", (n_tok, d))
        mid = _act(f"{p}_mid", (n_tok, inter))
        mlp_out = _act(f"{p}_mlp_out", (n_tok, d))

        nodes.append(
            IRNode(
                kind=MG_OP_RMS_NORM,
                mg_dtype=MG_DTYPE_BF16,
                inputs=[x_post_attn, None, mlp_nw],
                outputs=[m_norm],
                u=[n_tok, d, 0, 0, 0, 0, 0, 0],
                f=[eps, 0.0, 0.0, 0.0],
                attrs={"node_id": f"{p}_mlp_norm", "eps": eps},
            )
        )
        nodes.append(
            IRNode(
                kind=MG_OP_GATE_UP_ACT,
                mg_dtype=MG_DTYPE_BF16,
                inputs=[m_norm, w_gate, w_up],
                outputs=[mid],
                u=[n_tok, inter, d, 1, 0, 0, 0, 0],
                attrs={"node_id": f"{p}_swiglu", "act_kind": "silu"},
            )
        )
        nodes.append(
            IRNode(
                kind=MG_OP_LINEAR,
                mg_dtype=MG_DTYPE_BF16,
                inputs=[mid, w_down],
                outputs=[mlp_out],
                u=[n_tok, d, inter, 0, 0, 0, 0, 0],
                attrs={"node_id": f"{p}_wdown_proj"},
            )
        )

        mlp_branch = mlp_out
        if eff_fwht:
            mlp_had = _act(f"{p}_mlp_fwht", (n_tok, d))
            nodes.append(
                IRNode(
                    kind=MG_OP_QUANT_MATERIALIZE,
                    mg_dtype=MG_DTYPE_BF16,
                    inputs=[mlp_branch],
                    outputs=[mlp_had],
                    u=[n_tok, d, 0, 0, 0, 0, 0, 0],
                    attrs={
                        "node_id": f"{p}_fwht64",
                        "op_kind": "repr_convert",
                        "rows": n_tok,
                        "cols": d,
                        "src_basis": "identity",
                        "dst_basis": "fwht64",
                        "src_codomain": "bf16",
                        "dst_codomain": "bf16",
                    },
                )
            )
            mlp_branch = mlp_had

        if ws > 1:
            mlp_ar = _act(f"{p}_mlp_allreduce", (n_tok, d))
            nodes.append(
                IRNode(
                    kind=MG_OP_ALLREDUCE,
                    mg_dtype=MG_DTYPE_BF16,
                    inputs=[mlp_branch],
                    outputs=[mlp_ar],
                    u=[n_tok * d, n_tok, d, 0, 0, 0, 0, 0],
                    attrs={
                        "node_id": f"{p}_tp_allreduce",
                        "collective": True,
                        "collective_kind": "all_reduce",
                        "world_size": ws,
                        "wire_codec": wire_codec,
                        "egraph_wire_hadamard_legal": True,
                    },
                )
            )
            mlp_branch = mlp_ar

        layer_out = _act(f"{p}_out", (n_tok, d))
        nodes.append(
            IRNode(
                kind=MG_OP_ELEMENTWISE,
                mg_dtype=MG_DTYPE_BF16,
                inputs=[x_post_attn, mlp_branch],
                outputs=[layer_out],
                u=[n_tok * d, MG_EW_ADD, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": f"{p}_mlp_res", "op_kind": "add"},
            )
        )
        cur = layer_out

    final_nw = _wgt("final_norm_w", (d,))
    h_final = _act("h_final", (n_tok, d))
    nodes.append(
        IRNode(
            kind=MG_OP_RMS_NORM,
            mg_dtype=MG_DTYPE_BF16,
            inputs=[cur, None, final_nw],
            outputs=[h_final],
            u=[n_tok, d, 0, 0, 0, 0, 0, 0],
            f=[eps, 0.0, 0.0, 0.0],
            attrs={"node_id": "final_norm", "eps": eps},
        )
    )
    return MeshIRGraph(
        nodes=nodes,
        values=values,
        pass_log=["factorized_draft_compiled:build_residual_mesh_ir"],
        metadata={"topology": cfg.topology, "num_layers": cfg.num_layers, "world_size": ws},
    )


def compile_via_tile_graph_ad(
    cfg_or_mod: FactorizedDraftConfig | FactorizedDraftFwdBwdStep,
    *,
    use_fwht64: bool | None = None,
    node_arch: NodeArch | None = None,
    memory_budget_bytes: int | None = None,
    wrt_inputs: Sequence[str] | None = None,
    world_size: int = 1,
    wire_codec: str = "had6_pk",
) -> FactorizedDraftTileGraphADResult:
    """Differentiate & optionally lower the factorized draft residual stack via ``tile_graph_ad``."""
    cfg = cfg_or_mod.cfg if isinstance(cfg_or_mod, FactorizedDraftFwdBwdStep) else cfg_or_mod
    fwd_graph = build_factorized_draft_residual_mesh_ir(
        cfg,
        use_fwht64=use_fwht64,
        world_size=world_size,
        wire_codec=wire_codec,
    )
    ad_result = differentiate_mesh_ir_graph(
        fwd_graph,
        wrt_inputs=wrt_inputs,
        output_names=["h_final"],
        node_arch=node_arch,
        memory_budget_bytes=memory_budget_bytes,
    )
    solved_graph: SolvedTileGraph | None = None
    if node_arch is not None:
        solved_graph = compile_to_solved_tile_graph(
            ad_result.fwd_bwd_graph,
            node_arch,
            memory_budget_bytes=memory_budget_bytes,
        )
    return FactorizedDraftTileGraphADResult(
        cfg=cfg,
        fwd_graph=fwd_graph,
        ad_result=ad_result,
        solved_graph=solved_graph,
    )


class FactorizedDraftFwdBwdStep(nn.Module):
    """Exportable fixed-shape factorized draft forward (+ optional `_AdjointTape` / auto-adjoint bwd & fused AdamW)."""

    def __init__(
        self,
        cfg: FactorizedDraftConfig,
        *,
        compile_bwd: bool = True,
        include_optimizer_step: bool = False,
        use_auto_adjoint: bool = False,
        opt_beta1: float = 0.9,
        opt_beta2: float = 0.95,
        opt_eps: float = 1e-8,
        opt_weight_decay: float = 0.01,
    ) -> None:
        super().__init__()
        if include_optimizer_step and not compile_bwd:
            raise ValueError("include_optimizer_step=True requires compile_bwd=True")
        self.cfg = cfg
        self.compile_bwd = bool(compile_bwd)
        self.include_optimizer_step = bool(include_optimizer_step)
        self.use_auto_adjoint = bool(use_auto_adjoint)
        self.opt_beta1 = float(opt_beta1)
        self.opt_beta2 = float(opt_beta2)
        self.opt_eps = float(opt_eps)
        self.opt_weight_decay = float(opt_weight_decay)

        d = cfg.hidden_size
        v = cfg.vocab_size
        self.embed_tokens = nn.Parameter(torch.zeros(v, d, dtype=torch.bfloat16), requires_grad=False)

        def _reg_trainable(name: str, shape: tuple[int, ...]) -> None:
            if self.include_optimizer_step:
                self.register_buffer(name, torch.zeros(shape, dtype=torch.bfloat16))
                self.register_buffer(f"{name}_m", torch.zeros(shape, dtype=torch.float32))
                self.register_buffer(f"{name}_v", torch.zeros(shape, dtype=torch.float32))
            else:
                setattr(self, name, nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16), requires_grad=False))
                setattr(self, f"{name}_m", None)
                setattr(self, f"{name}_v", None)

        _reg_trainable("input_proj", (d, 2 * d))
        self.layers = nn.ModuleList(
            _FactorizedDraftLayer(cfg, include_optimizer_step=self.include_optimizer_step)
            for _ in range(cfg.num_layers)
        )

        if cfg.topology == "parallel_block_markov":
            r = cfg.markov_rank
            self.markov_w1 = nn.Parameter(torch.zeros(v, r, dtype=torch.bfloat16), requires_grad=False)
            _reg_trainable("markov_proj_x", (2 * r, d))
            _reg_trainable("markov_proj_tok", (2 * r, r))
            _reg_trainable("markov_out", (d, r))
        else:
            self.markov_w1 = None
            self.markov_proj_x = None
            self.markov_proj_x_m = None
            self.markov_proj_x_v = None
            self.markov_proj_tok = None
            self.markov_proj_tok_m = None
            self.markov_proj_tok_v = None
            self.markov_out = None
            self.markov_out_m = None
            self.markov_out_v = None

        self.final_norm_w = nn.Parameter(torch.ones(d, dtype=torch.bfloat16), requires_grad=False)
        self.lm_head_weight = nn.Parameter(torch.zeros(v, d, dtype=torch.bfloat16), requires_grad=False)

        if self.include_optimizer_step:
            self.register_buffer("opt_scalars", torch.zeros(4, dtype=torch.float32))
        else:
            self.opt_scalars = None

        if self.use_auto_adjoint:
            self._auto_mlp_joint_gm: fx.GraphModule | None = build_adjoint_fx_graph(
                fx.symbolic_trace(_DraftMlpResidualFwd(cfg.rms_norm_eps))
            )
            self._auto_final_norm_joint_gm: fx.GraphModule | None = build_adjoint_fx_graph(
                fx.symbolic_trace(_DraftFinalNormFwd(cfg.rms_norm_eps))
            )
        else:
            self._auto_mlp_joint_gm = None
            self._auto_final_norm_joint_gm = None

    def build_auto_adjoint_graph(
        self,
        *,
        use_fwht64: bool | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
        seed: int = 1234,
        placement_map: Mapping[str, Any] | None = None,
        codec_map: Mapping[str, Any] | None = None,
        custom_vjps: Mapping[str, Any] | None = None,
    ) -> fx.GraphModule:
        """Build an auto-generated joint fwd+bwd ``torch.fx.GraphModule`` for this module's residual stack."""
        return build_factorized_draft_auto_adjoint_graph(
            self,
            use_fwht64=use_fwht64,
            dtype=dtype,
            device=device,
            seed=seed,
            placement_map=placement_map,
            codec_map=codec_map,
            custom_vjps=custom_vjps,
        )

    def compile_via_tile_graph_ad(
        self,
        *,
        use_fwht64: bool | None = None,
        node_arch: NodeArch | None = None,
        memory_budget_bytes: int | None = None,
        wrt_inputs: Sequence[str] | None = None,
        world_size: int = 1,
        wire_codec: str = "had6_pk",
    ) -> FactorizedDraftTileGraphADResult:
        """Differentiate & optionally lower this module's residual stack via ``tile_graph_ad``."""
        return compile_via_tile_graph_ad(
            self,
            use_fwht64=use_fwht64,
            node_arch=node_arch,
            memory_budget_bytes=memory_budget_bytes,
            wrt_inputs=wrt_inputs,
            world_size=world_size,
            wire_codec=wire_codec,
        )

    def _apply_precomputed_dw_and_step(
        self,
        param: torch.Tensor,
        dw: torch.Tensor,
        m_buf: torch.Tensor | None,
        v_buf: torch.Tensor | None,
        weight_grads: list[torch.Tensor],
    ) -> None:
        if not (self.cfg.compute_weight_grads or self.include_optimizer_step):
            return
        if self.cfg.compute_weight_grads:
            weight_grads.append(dw)
        if self.include_optimizer_step:
            assert m_buf is not None and v_buf is not None and self.opt_scalars is not None
            torch.ops.mesh.opt_adamw_step(
                param,
                dw,
                m_buf,
                v_buf,
                self.opt_scalars,
                self.opt_beta1,
                self.opt_beta2,
                self.opt_eps,
                self.opt_weight_decay,
            )

    def _maybe_dw_and_step(
        self,
        param: torch.Tensor,
        dy: torch.Tensor,
        x: torch.Tensor,
        m_buf: torch.Tensor | None,
        v_buf: torch.Tensor | None,
        weight_grads: list[torch.Tensor],
    ) -> None:
        if not (self.cfg.compute_weight_grads or self.include_optimizer_step):
            return
        dw = torch.ops.mesh.linear_dw(dy, x)
        if self.cfg.compute_weight_grads:
            weight_grads.append(dw)
        if self.include_optimizer_step:
            assert m_buf is not None and v_buf is not None and self.opt_scalars is not None
            torch.ops.mesh.opt_adamw_step(
                param,
                dw,
                m_buf,
                v_buf,
                self.opt_scalars,
                self.opt_beta1,
                self.opt_beta2,
                self.opt_eps,
                self.opt_weight_decay,
            )

    def forward(
        self,
        draft_tok_ids: torch.Tensor,          # [N] i32
        cond_hidden: torch.Tensor,            # [N, D] bf16
        ctx_k: torch.Tensor,                  # [L, C, H_kv, D_h] bf16
        ctx_v: torch.Tensor,                  # [L, C, H_kv, D_h] bf16
        ctx_idx: torch.Tensor,                # [nb, K_ctx] i32
        ctx_valid: torch.Tensor,              # [nb, K_ctx] i32
        topk_ids: torch.Tensor,               # [N, K_top] i32
        topk_probs: torch.Tensor,             # [N, K_top] f32
        row_weights: torch.Tensor,            # [N] f32
        far_bias: torch.Tensor | None = None, # [L, nb, H_q, K_ctx] bf16 or f32
        prev_tok_ids: torch.Tensor | None = None,  # [N] i32 (parallel_block_markov)
    ) -> tuple[torch.Tensor, ...]:
        cfg = self.cfg
        n_tok = cfg.total_tokens
        d = cfg.hidden_size
        h_q = cfg.num_heads
        h_kv = cfg.num_kv_heads
        hd = cfg.head_dim
        kv_dim = h_kv * hd
        c_len = cfg.ctx_len
        eps = cfg.rms_norm_eps
        mask_mode = cfg.mask_mode
        scale = cfg.attn_scale

        # 1. Input token embedding + conditioning hidden fusion (AIR EMBEDDING + CONCAT + LINEAR)
        emb = F.embedding(draft_tok_ids, self.embed_tokens)
        in_pair = torch.cat([emb, cond_hidden], dim=-1)
        x = F.linear(in_pair, self.input_proj)

        layer_caches: list[dict[str, Any]] = []
        for lid in range(cfg.num_layers):
            layer = self.layers[lid]
            x_in = x
            h_norm = torch.ops.mesh.rms_norm(x_in, layer.attn_norm_w, eps)
            q = F.linear(h_norm, layer.wq).reshape(n_tok, h_q, hd)
            k_draft = F.linear(h_norm, layer.wk).reshape(n_tok, h_kv, hd)
            v_draft = F.linear(h_norm, layer.wv).reshape(n_tok, h_kv, hd)

            ck_raw = ctx_k[lid]
            cv_raw = ctx_v[lid]
            if cfg.kv_source == "hybrid":
                assert layer.ctx_k_adapter is not None and layer.ctx_v_adapter is not None
                ck = ck_raw + F.linear(ck_raw.reshape(c_len, kv_dim), layer.ctx_k_adapter).reshape(c_len, h_kv, hd)
                cv = cv_raw + F.linear(cv_raw.reshape(c_len, kv_dim), layer.ctx_v_adapter).reshape(c_len, h_kv, hd)
            else:
                ck = ck_raw
                cv = cv_raw

            fb_l = far_bias[lid] if (cfg.use_far_bias and far_bias is not None) else None
            attn_out, lse = torch.ops.mesh.draft_gather_gqa_fwd(
                q, ck, cv, k_draft, v_draft, ctx_idx, ctx_valid, fb_l,
                scale, cfg.block_size, mask_mode, cfg.sub_block_size,
            )
            attn_flat = attn_out.reshape(n_tok, h_q * hd)
            x_post_attn = x_in + F.linear(attn_flat, layer.wo)

            # SwiGLU MLP (decomposed into AIR LINEAR + AIR EW for exact analytical backward)
            m_norm = torch.ops.mesh.rms_norm(x_post_attn, layer.mlp_norm_w, eps)
            gate = F.linear(m_norm, layer.w_gate)
            up = F.linear(m_norm, layer.w_up)
            sig_g = torch.sigmoid(gate)
            silu_g = gate * sig_g
            mid = silu_g * up
            x = x_post_attn + F.linear(mid, layer.w_down)

            layer_caches.append({
                "x_in": x_in,
                "h_norm": h_norm,
                "q": q,
                "k_draft": k_draft,
                "v_draft": v_draft,
                "ck_raw": ck_raw,
                "cv_raw": cv_raw,
                "ck": ck,
                "cv": cv,
                "fb": fb_l,
                "attn_out": attn_out,
                "attn_flat": attn_flat,
                "lse": lse,
                "x_post_attn": x_post_attn,
                "m_norm": m_norm,
                "gate": gate,
                "up": up,
                "sig_g": sig_g,
                "silu_g": silu_g,
                "mid": mid,
            })

        markov_cache: dict[str, Any] | None = None
        if cfg.topology == "parallel_block_markov":
            assert (
                self.markov_w1 is not None
                and self.markov_proj_x is not None
                and self.markov_proj_tok is not None
                and self.markov_out is not None
            )
            r = cfg.markov_rank
            p_tok = prev_tok_ids if prev_tok_ids is not None else draft_tok_ids
            x_pre_markov = x
            tok_lat = F.embedding(p_tok, self.markov_w1)
            m_raw = F.linear(x_pre_markov, self.markov_proj_x) + F.linear(tok_lat, self.markov_proj_tok)
            m_raw_t = m_raw.reshape(n_tok, 2, r).transpose(0, 1).contiguous()
            m_gate = torch.sigmoid(m_raw_t[0])
            m_cand = torch.tanh(m_raw_t[1])
            m_lat = m_gate * m_cand
            x = x_pre_markov + F.linear(m_lat, self.markov_out)
            markov_cache = {
                "x_pre_markov": x_pre_markov,
                "tok_lat": tok_lat,
                "m_gate": m_gate,
                "m_cand": m_cand,
                "m_lat": m_lat,
            }

        x_pre_final = x
        h_final = torch.ops.mesh.rms_norm(x_pre_final, self.final_norm_w, eps)
        tok_ce, d_h_final = torch.ops.mesh.lm_head_topk_ce_bwd(
            h_final, self.lm_head_weight, topk_ids, topk_probs, row_weights, cfg.softcap
        )

        if not self.compile_bwd:
            return (tok_ce, h_final)

        # ---- Exact Reverse-Mode Adjoint Pass (_AdjointTape / auto-adjoint FX) ----
        tape = _AdjointTape()
        if self.use_auto_adjoint and self._auto_final_norm_joint_gm is not None:
            _, fn_grads = self._auto_final_norm_joint_gm(
                x_pre_final, self.final_norm_w, d_h_final
            )
            d_x = fn_grads[0]
        else:
            d_x = torch.ops.mesh.rms_norm_bwd(d_h_final, x_pre_final, self.final_norm_w, eps)
        tape.add(x_pre_final, d_x)

        weight_grads: list[torch.Tensor] = []

        if markov_cache is not None:
            assert self.markov_out is not None and self.markov_proj_x is not None and self.markov_proj_tok is not None
            d_x_m_out = tape.pop(x_pre_final)
            d_m_lat = torch.ops.mesh.linear_dx(d_x_m_out, self.markov_out)
            self._maybe_dw_and_step(
                self.markov_out, d_x_m_out, markov_cache["m_lat"],
                self.markov_out_m, self.markov_out_v, weight_grads,
            )
            m_gate = markov_cache["m_gate"]
            m_cand = markov_cache["m_cand"]
            d_m_gate_pre = (d_m_lat * m_cand) * (m_gate * (1.0 - m_gate))
            d_m_cand_pre = (d_m_lat * m_gate) * (1.0 - m_cand * m_cand)
            d_m_raw = torch.cat([d_m_gate_pre, d_m_cand_pre], dim=-1)
            d_x_from_m = torch.ops.mesh.linear_dx(d_m_raw, self.markov_proj_x)
            self._maybe_dw_and_step(
                self.markov_proj_x, d_m_raw, markov_cache["x_pre_markov"],
                self.markov_proj_x_m, self.markov_proj_x_v, weight_grads,
            )
            self._maybe_dw_and_step(
                self.markov_proj_tok, d_m_raw, markov_cache["tok_lat"],
                self.markov_proj_tok_m, self.markov_proj_tok_v, weight_grads,
            )
            tape.add(markov_cache["x_pre_markov"], d_x_m_out + d_x_from_m)

        d_ctx_k_layers: list[torch.Tensor] = []
        d_ctx_v_layers: list[torch.Tensor] = []
        d_far_bias_layers: list[torch.Tensor] = []

        for lid in range(cfg.num_layers - 1, -1, -1):
            layer = self.layers[lid]
            lc = layer_caches[lid]
            d_layer_out = tape.pop(lc["x_post_attn"] if lid == -1 else (layer_caches[lid + 1]["x_in"] if lid + 1 < cfg.num_layers else (markov_cache["x_pre_markov"] if markov_cache is not None else x_pre_final)))

            # MLP backward (auto-generated via adjoint_tape.build_adjoint_fx_graph when enabled)
            if self.use_auto_adjoint and self._auto_mlp_joint_gm is not None:
                _, mlp_grads = self._auto_mlp_joint_gm(
                    lc["x_post_attn"],
                    layer.mlp_norm_w,
                    layer.w_gate,
                    layer.w_up,
                    layer.w_down,
                    d_layer_out,
                )
                d_x_post_attn = mlp_grads[0]
                self._apply_precomputed_dw_and_step(layer.w_down, mlp_grads[4], layer.w_down_m, layer.w_down_v, weight_grads)
                self._apply_precomputed_dw_and_step(layer.w_gate, mlp_grads[2], layer.w_gate_m, layer.w_gate_v, weight_grads)
                self._apply_precomputed_dw_and_step(layer.w_up, mlp_grads[3], layer.w_up_m, layer.w_up_v, weight_grads)
            else:
                d_mid = torch.ops.mesh.linear_dx(d_layer_out, layer.w_down)
                d_up = d_mid * lc["silu_g"]
                d_silu_g = d_mid * lc["up"]
                sig_g = lc["sig_g"]
                d_gate = d_silu_g * (sig_g * (1.0 + lc["gate"] * (1.0 - sig_g)))
                d_m_norm = torch.ops.mesh.linear_dx(d_gate, layer.w_gate) + torch.ops.mesh.linear_dx(d_up, layer.w_up)
                d_x_post_attn = d_layer_out + torch.ops.mesh.rms_norm_bwd(d_m_norm, lc["x_post_attn"], layer.mlp_norm_w, eps)

                self._maybe_dw_and_step(layer.w_down, d_layer_out, lc["mid"], layer.w_down_m, layer.w_down_v, weight_grads)
                self._maybe_dw_and_step(layer.w_gate, d_gate, lc["m_norm"], layer.w_gate_m, layer.w_gate_v, weight_grads)
                self._maybe_dw_and_step(layer.w_up, d_up, lc["m_norm"], layer.w_up_m, layer.w_up_v, weight_grads)

            # Attention backward
            d_attn_flat = torch.ops.mesh.linear_dx(d_x_post_attn, layer.wo)
            self._maybe_dw_and_step(layer.wo, d_x_post_attn, lc["attn_flat"], layer.wo_m, layer.wo_v, weight_grads)

            d_q, d_k_draft, d_v_draft, d_fb_l = torch.ops.mesh.draft_gather_gqa_bwd(
                d_attn_flat.reshape(n_tok, h_q, hd),
                lc["q"],
                lc["attn_out"],
                lc["lse"],
                lc["ck"],
                lc["cv"],
                lc["k_draft"],
                lc["v_draft"],
                ctx_idx,
                ctx_valid,
                lc["fb"],
                scale,
                cfg.block_size,
                mask_mode,
                cfg.sub_block_size,
            )
            if cfg.use_far_bias and far_bias is not None:
                d_far_bias_layers.append(d_fb_l)

            if cfg.need_ctx_grad:
                d_ck, d_cv = torch.ops.mesh.draft_gather_gqa_bwd_ctx(
                    d_attn_flat.reshape(n_tok, h_q, hd),
                    lc["q"],
                    lc["attn_out"],
                    lc["lse"],
                    lc["ck"],
                    lc["cv"],
                    ctx_idx,
                    ctx_valid,
                    lc["fb"],
                    scale,
                    cfg.block_size,
                    mask_mode,
                    cfg.sub_block_size,
                )
                if cfg.kv_source == "hybrid":
                    assert layer.ctx_k_adapter is not None and layer.ctx_v_adapter is not None
                    d_ck_flat = d_ck.reshape(c_len, kv_dim)
                    d_cv_flat = d_cv.reshape(c_len, kv_dim)
                    d_ck_in = d_ck + torch.ops.mesh.linear_dx(d_ck_flat, layer.ctx_k_adapter).reshape(c_len, h_kv, hd)
                    d_cv_in = d_cv + torch.ops.mesh.linear_dx(d_cv_flat, layer.ctx_v_adapter).reshape(c_len, h_kv, hd)
                    self._maybe_dw_and_step(
                        layer.ctx_k_adapter, d_ck_flat, lc["ck_raw"].reshape(c_len, kv_dim),
                        layer.ctx_k_adapter_m, layer.ctx_k_adapter_v, weight_grads,
                    )
                    self._maybe_dw_and_step(
                        layer.ctx_v_adapter, d_cv_flat, lc["cv_raw"].reshape(c_len, kv_dim),
                        layer.ctx_v_adapter_m, layer.ctx_v_adapter_v, weight_grads,
                    )
                else:
                    d_ck_in = d_ck
                    d_cv_in = d_cv
                d_ctx_k_layers.append(d_ck_in)
                d_ctx_v_layers.append(d_cv_in)

            d_q_flat = d_q.reshape(n_tok, h_q * hd)
            d_kd_flat = d_k_draft.reshape(n_tok, kv_dim)
            d_vd_flat = d_v_draft.reshape(n_tok, kv_dim)
            d_h_norm = (
                torch.ops.mesh.linear_dx(d_q_flat, layer.wq)
                + torch.ops.mesh.linear_dx(d_kd_flat, layer.wk)
                + torch.ops.mesh.linear_dx(d_vd_flat, layer.wv)
            )
            self._maybe_dw_and_step(layer.wq, d_q_flat, lc["h_norm"], layer.wq_m, layer.wq_v, weight_grads)
            self._maybe_dw_and_step(layer.wk, d_kd_flat, lc["h_norm"], layer.wk_m, layer.wk_v, weight_grads)
            self._maybe_dw_and_step(layer.wv, d_vd_flat, lc["h_norm"], layer.wv_m, layer.wv_v, weight_grads)

            d_x_in = d_x_post_attn + torch.ops.mesh.rms_norm_bwd(d_h_norm, lc["x_in"], layer.attn_norm_w, eps)
            tape.add(lc["x_in"], d_x_in)

        # Input fusion backward -> d_cond_hidden [N, D]
        d_x0 = tape.pop(layer_caches[0]["x_in"])
        d_in_pair = torch.ops.mesh.linear_dx(d_x0, self.input_proj)
        self._maybe_dw_and_step(self.input_proj, d_x0, in_pair, self.input_proj_m, self.input_proj_v, weight_grads)
        d_in_pair_t = d_in_pair.reshape(n_tok, 2, d).transpose(0, 1).contiguous()
        d_cond_hidden = d_in_pair_t[1]

        outs: list[torch.Tensor] = [tok_ce, h_final, d_cond_hidden]
        if cfg.need_ctx_grad:
            d_ctx_k_layers.reverse()
            d_ctx_v_layers.reverse()
            d_ctx_k = (
                d_ctx_k_layers[0].unsqueeze(0)
                if len(d_ctx_k_layers) == 1
                else torch.stack(d_ctx_k_layers, dim=0)
            )
            d_ctx_v = (
                d_ctx_v_layers[0].unsqueeze(0)
                if len(d_ctx_v_layers) == 1
                else torch.stack(d_ctx_v_layers, dim=0)
            )
            outs.extend([d_ctx_k, d_ctx_v])
        if cfg.use_far_bias and far_bias is not None:
            d_far_bias_layers.reverse()
            d_far_bias = (
                d_far_bias_layers[0].unsqueeze(0)
                if len(d_far_bias_layers) == 1
                else torch.stack(d_far_bias_layers, dim=0)
            )
            outs.append(d_far_bias)
        if cfg.compute_weight_grads:
            outs.extend(weight_grads)
        return tuple(outs)


def _sample_meta_inputs(cfg: FactorizedDraftConfig, dev: str = "meta") -> tuple[Any, ...]:
    n_tok = cfg.total_tokens
    fb_dtype = torch.float32 if cfg.far_bias_f32 else torch.bfloat16
    far_bias = (
        torch.zeros((cfg.num_layers, cfg.num_blocks, cfg.num_heads, cfg.k_ctx), dtype=fb_dtype, device=dev)
        if cfg.use_far_bias
        else None
    )
    prev_tok_ids = (
        torch.zeros((n_tok,), dtype=torch.int32, device=dev)
        if cfg.topology == "parallel_block_markov"
        else None
    )
    return (
        torch.zeros((n_tok,), dtype=torch.int32, device=dev),
        torch.zeros((n_tok, cfg.hidden_size), dtype=torch.bfloat16, device=dev),
        torch.zeros((cfg.num_layers, cfg.ctx_len, cfg.num_kv_heads, cfg.head_dim), dtype=torch.bfloat16, device=dev),
        torch.zeros((cfg.num_layers, cfg.ctx_len, cfg.num_kv_heads, cfg.head_dim), dtype=torch.bfloat16, device=dev),
        torch.zeros((cfg.num_blocks, cfg.k_ctx), dtype=torch.int32, device=dev),
        torch.zeros((cfg.num_blocks, cfg.k_ctx), dtype=torch.int32, device=dev),
        torch.zeros((n_tok, cfg.topk), dtype=torch.int32, device=dev),
        torch.zeros((n_tok, cfg.topk), dtype=torch.float32, device=dev),
        torch.zeros((n_tok,), dtype=torch.float32, device=dev),
        far_bias,
        prev_tok_ids,
    )


def _is_optimizer_state_key(name: str) -> bool:
    return name == "opt_scalars" or name.endswith("_m") or name.endswith("_v")


def make_numpy_weight_loader(
    mod: FactorizedDraftFwdBwdStep,
    *,
    seed: int = 1234,
    scale: float = 0.04,
) -> tuple[Callable[[str], torch.Tensor], dict[str, torch.Tensor]]:
    """Create a deterministic CPU weight loader backed by pure PyTorch FP32->BF16 tensors (zero NumPy)."""
    weights_f64: dict[str, torch.Tensor] = {}
    weights_pt: dict[str, torch.Tensor] = {}
    with _allow_frontend("factorized_draft.weight_loader"):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        for name, param in mod.state_dict().items():
            shape = tuple(int(s) for s in param.shape)
            if _is_optimizer_state_key(name):
                weights_pt[name] = torch.zeros(shape, dtype=torch.float32).contiguous()
                continue
            if name.endswith("_norm_w"):
                t_f32 = torch.empty(shape, dtype=torch.float32).uniform_(
                    0.85, 1.15, generator=gen
                )
            else:
                fan_in = shape[-1] if len(shape) >= 2 else 1
                std = min(scale, 0.5 / math.sqrt(max(fan_in, 1)))
                t_f32 = torch.randn(shape, dtype=torch.float32, generator=gen) * std
            t_bf16 = t_f32.to(torch.bfloat16).contiguous()
            weights_pt[name] = t_bf16
            weights_f64[name] = t_bf16.to(torch.float64).contiguous()

    def _loader(name: str) -> torch.Tensor:
        return weights_pt[name]

    return _loader, weights_f64


@dataclass
class CompiledFactorizedDraft:
    """High-level AOT handle for `FactorizedDraftFwdBwdStep` on Apple Silicon Metal 4 + AIR."""

    cfg: FactorizedDraftConfig
    graph: CompiledFXMetal
    compile_bwd: bool
    weight_arrays_f64: dict[str, Any] | None = None
    include_optimizer_step: bool = False
    opt_beta1: float = 0.9
    opt_beta2: float = 0.95
    opt_eps: float = 1e-8
    opt_weight_decay: float = 0.01
    last_step_ms: float = 0.0
    last_wall_ms: float = 0.0

    def __post_init__(self) -> None:
        self._tok_ce_view: torch.Tensor = self.graph.output_views()[0]
        self._opt_scalars_view: torch.Tensor | None = (
            self.graph.state_view("opt_scalars") if self.include_optimizer_step else None
        )

    @property
    def stats(self) -> Any:
        return self.graph.stats

    @property
    def arena_mib(self) -> float:
        st = self.graph.stats
        total_b = int(st.page_table_bytes) if int(st.page_table_bytes) > 0 else int(st.arena_bytes)
        return float(total_b) / (1024.0 * 1024.0)

    def state_view(self, name: str) -> torch.Tensor:
        return self.graph.state_view(name)

    def load_batch(
        self,
        *,
        draft_tok_ids: torch.Tensor | None = None,
        cond_hidden: torch.Tensor | None = None,
        ctx_k: torch.Tensor | None = None,
        ctx_v: torch.Tensor | None = None,
        ctx_idx: torch.Tensor | None = None,
        ctx_valid: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_probs: torch.Tensor | None = None,
        row_weights: torch.Tensor | None = None,
        far_bias: torch.Tensor | None = None,
        prev_tok_ids: torch.Tensor | None = None,
    ) -> None:
        cg = self.graph
        if draft_tok_ids is not None:
            cg.state_view("draft_tok_ids").copy_(draft_tok_ids)
        if cond_hidden is not None:
            cg.state_view("cond_hidden").copy_(cond_hidden)
        if ctx_k is not None:
            cg.state_view("ctx_k").copy_(ctx_k)
        if ctx_v is not None:
            cg.state_view("ctx_v").copy_(ctx_v)
        if ctx_idx is not None:
            cg.state_view("ctx_idx").copy_(ctx_idx)
        if ctx_valid is not None:
            cg.state_view("ctx_valid").copy_(ctx_valid)
        if topk_ids is not None:
            cg.state_view("topk_ids").copy_(topk_ids)
        if topk_probs is not None:
            cg.state_view("topk_probs").copy_(topk_probs)
        if row_weights is not None:
            cg.state_view("row_weights").copy_(row_weights)
        if self.cfg.use_far_bias and far_bias is not None:
            cg.state_view("far_bias").copy_(far_bias)
        if self.cfg.topology == "parallel_block_markov" and prev_tok_ids is not None:
            cg.state_view("prev_tok_ids").copy_(prev_tok_ids)

    def train_step(
        self,
        *,
        draft_tok_ids: torch.Tensor | None = None,
        cond_hidden: torch.Tensor | None = None,
        ctx_k: torch.Tensor | None = None,
        ctx_v: torch.Tensor | None = None,
        ctx_idx: torch.Tensor | None = None,
        ctx_valid: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_probs: torch.Tensor | None = None,
        row_weights: torch.Tensor | None = None,
        far_bias: torch.Tensor | None = None,
        prev_tok_ids: torch.Tensor | None = None,
        step_idx: int = 1,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.95,
        grad_scale: float = 1.0,
    ) -> float:
        """Execute ONE single-MTLCommandBuffer Fwd + Bwd + Linear_dW + AdamW step (zero eager PyTorch)."""
        if not self.include_optimizer_step or self._opt_scalars_view is None:
            raise RuntimeError(
                "train_step() requires compiling with include_optimizer_step=True"
            )
        self.load_batch(
            draft_tok_ids=draft_tok_ids,
            cond_hidden=cond_hidden,
            ctx_k=ctx_k,
            ctx_v=ctx_v,
            ctx_idx=ctx_idx,
            ctx_valid=ctx_valid,
            topk_ids=topk_ids,
            topk_probs=topk_probs,
            row_weights=row_weights,
            far_bias=far_bias,
            prev_tok_ids=prev_tok_ids,
        )
        step = max(1, int(step_idx))
        b1 = float(beta1)
        b2 = float(beta2)
        sc = self._opt_scalars_view
        sc[0] = float(lr)
        sc[1] = 1.0 / max(1.0 - (b1 ** step), 1e-12)
        sc[2] = 1.0 / max(1.0 - (b2 ** step), 1e-12)
        sc[3] = float(grad_scale)

        ms, wall_ms, _ = self.graph.run(1)
        self.last_step_ms = float(ms)
        self.last_wall_ms = float(wall_ms)
        return float(self._tok_ce_view.sum().item())

    def run_step(
        self,
        *,
        draft_tok_ids: torch.Tensor,
        cond_hidden: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        ctx_idx: torch.Tensor,
        ctx_valid: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_probs: torch.Tensor,
        row_weights: torch.Tensor,
        far_bias: torch.Tensor | None = None,
        prev_tok_ids: torch.Tensor | None = None,
        n_steps: int = 1,
        warm_steps: int = 0,
    ) -> dict[str, Any]:
        cg = self.graph
        self.load_batch(
            draft_tok_ids=draft_tok_ids,
            cond_hidden=cond_hidden,
            ctx_k=ctx_k,
            ctx_v=ctx_v,
            ctx_idx=ctx_idx,
            ctx_valid=ctx_valid,
            topk_ids=topk_ids,
            topk_probs=topk_probs,
            row_weights=row_weights,
            far_bias=far_bias,
            prev_tok_ids=prev_tok_ids,
        )

        ms, wall_ms, _ = cg.run(n_steps, warm_steps=warm_steps)
        vs = cg.output_views()
        idx = 0
        out: dict[str, Any] = {
            "ms": float(ms),
            "wall_ms": float(wall_ms),
            "tok_ce": vs[idx].clone(),
            "h_final": vs[idx + 1].clone(),
        }
        idx += 2
        if self.compile_bwd:
            out["d_cond_hidden"] = vs[idx].clone()
            idx += 1
            if self.cfg.need_ctx_grad:
                out["d_ctx_k"] = vs[idx].clone()
                out["d_ctx_v"] = vs[idx + 1].clone()
                idx += 2
            if self.cfg.use_far_bias and far_bias is not None:
                out["d_far_bias"] = vs[idx].clone()
                idx += 1
            if self.cfg.compute_weight_grads:
                out["weight_grads"] = [v.clone() for v in vs[idx:]]
        return out

    def close(self) -> None:
        self.graph.close()


def compile_factorized_draft_metal(
    cfg: FactorizedDraftConfig,
    *,
    compile_bwd: bool = True,
    include_optimizer_step: bool = False,
    use_auto_adjoint: bool = False,
    opt_beta1: float = 0.9,
    opt_beta2: float = 0.95,
    opt_eps: float = 1e-8,
    opt_weight_decay: float = 0.01,
    weight_loader: Callable[[str], torch.Tensor] | None = None,
    seed: int = 1234,
    lowering_backend: str = "air",
    comm_id: str | None = None,
) -> CompiledFactorizedDraft:
    """Compile `FactorizedDraftFwdBwdStep` AOT via `meta` tracing -> `compile_fx_to_metal(lowering_backend='air')`."""
    with torch.device("meta"):
        mod = FactorizedDraftFwdBwdStep(
            cfg,
            compile_bwd=compile_bwd,
            include_optimizer_step=include_optimizer_step,
            use_auto_adjoint=use_auto_adjoint,
            opt_beta1=opt_beta1,
            opt_beta2=opt_beta2,
            opt_eps=opt_eps,
            opt_weight_decay=opt_weight_decay,
        )
    ep = torch.export.export(mod, _sample_meta_inputs(cfg, dev="meta"))

    weights_f64: dict[str, Any] | None = None
    eff_loader = weight_loader
    if eff_loader is None:
        eff_loader, weights_f64 = make_numpy_weight_loader(mod, seed=seed)
    elif include_optimizer_step:
        sd_shapes = {k: tuple(int(s) for s in v.shape) for k, v in mod.state_dict().items()}
        user_loader = eff_loader

        def _opt_wrapped_loader(name: str) -> torch.Tensor:
            if _is_optimizer_state_key(name):
                try:
                    return user_loader(name)
                except KeyError:
                    return torch.zeros(sd_shapes[name], dtype=torch.float32).contiguous()
            return user_loader(name)

        eff_loader = _opt_wrapped_loader

    cid = comm_id or f"fdraft_{cfg.topology}_{cfg.kv_source}_l{cfg.num_layers}_b{cfg.block_size}"
    cg = compile_fx_to_metal(
        ep,
        world_size=1,
        rank=0,
        comm_id=cid,
        weight_loader=eff_loader,
        lowering_backend=lowering_backend,
    )
    return CompiledFactorizedDraft(
        cfg=cfg,
        graph=cg,
        compile_bwd=compile_bwd,
        weight_arrays_f64=weights_f64,
        include_optimizer_step=include_optimizer_step,
        opt_beta1=opt_beta1,
        opt_beta2=opt_beta2,
        opt_eps=opt_eps,
        opt_weight_decay=opt_weight_decay,
    )


def compile_factorized_draft(
    cfg: FactorizedDraftConfig,
    *,
    backend: str = "auto",
    compile_bwd: bool = True,
    include_optimizer_step: bool = False,
    use_auto_adjoint: bool = False,
    opt_beta1: float = 0.9,
    opt_beta2: float = 0.95,
    opt_eps: float = 1e-8,
    opt_weight_decay: float = 0.01,
    weight_loader: Callable[[str], torch.Tensor] | None = None,
    seed: int = 1234,
    lowering_backend: str = "air",
    comm_id: str | None = None,
    **kwargs: Any,
) -> Any:
    """Unified cross-backend dispatcher: MPS/macOS -> Metal 4/AIR, CUDA -> SM120 draft / SASS backend."""
    req = str(backend).strip().lower()
    if req == "auto":
        if platform.system() == "Darwin":
            req = "metal"
        elif torch.cuda.is_available():
            req = "cuda"
        else:
            req = "metal"

    if req in ("metal", "mps", "air"):
        return compile_factorized_draft_metal(
            cfg,
            compile_bwd=compile_bwd,
            include_optimizer_step=include_optimizer_step,
            use_auto_adjoint=use_auto_adjoint,
            opt_beta1=opt_beta1,
            opt_beta2=opt_beta2,
            opt_eps=opt_eps,
            opt_weight_decay=opt_weight_decay,
            weight_loader=weight_loader,
            seed=seed,
            lowering_backend=lowering_backend,
            comm_id=comm_id,
        )

    if req in ("cuda", "sm120", "sass"):
        with torch.device("meta"):
            mod = FactorizedDraftFwdBwdStep(
                cfg,
                compile_bwd=compile_bwd,
                include_optimizer_step=include_optimizer_step,
                use_auto_adjoint=use_auto_adjoint,
                opt_beta1=opt_beta1,
                opt_beta2=opt_beta2,
                opt_eps=opt_eps,
                opt_weight_decay=opt_weight_decay,
            )
        ep = torch.export.export(mod, _sample_meta_inputs(cfg, dev="meta"))
        from . import sm120_backend

        return sm120_backend.compile_factorized_draft_cuda(
            cfg, ep, compile_bwd=compile_bwd, weight_loader=weight_loader, **kwargs
        )

    raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'metal', or 'cuda'")
