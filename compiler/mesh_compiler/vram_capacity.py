# SPDX-License-Identifier: Apache-2.0
"""P2: Coupled Weight + Hybrid Paged-KV + Workspace VRAM Capacity Model.

Implements Section 5.3 of ``design/SPEC-aot-placement-collective-bisimulation.md``.
Models exact per-rank HBM consumption including:
  - Sharded vs replicated dense, expert (MoE), embedding, vision, and lm_head weights
  - Hybrid paged KV cache groups (sliding-window + global k_eq_v unified page sizing)
  - Shared-KV prefix sharing (``shared_prefix_frac`` for speculative/tree verification)
  - Transient ScopedWorkspacePlan, peak activations, and CUDA Graph overhead
  - Detached KV_HOT companion slab when ``keqv_kalomaze`` is active
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .codec_registry import CODEC_DEFINITIONS, MemScope
from .compiled_plan import ScopedWorkspacePlan, WorkspaceSlotSpec
from .placement_ir import DeviceMesh, PlacementTypeError
from .wave_arena_ir import (
    check_vram_capacity_budget,
    compute_coupled_vram_footprint,
)


def _cfg_get(
    primary: Any,
    fallback: Any,
    *keys: str,
    default: Any = None,
) -> Any:
    for obj in (primary, fallback):
        if obj is None:
            continue
        for key in keys:
            if isinstance(obj, Mapping):
                if key in obj and obj[key] is not None:
                    return obj[key]
            else:
                val = getattr(obj, key, None)
                if val is not None:
                    return val
    return default


@dataclass(frozen=True)
class ModelWeightSpec:
    """Unsharded parameter bytes by tenancy class and architecture geometry."""

    model_id: str
    dense_attn_mlp_bytes: int  # QKV/O/dense-FFN projections across all layers
    expert_moe_bytes: int  # all routed MoE expert weights across all layers
    embed_and_head_bytes: int  # tied BF16 embed_tokens + vocab projections
    non_sharded_misc_bytes: (
        int  # norms, routers, vision/audio encoder, CUDA runtime ctx
    )
    num_sliding_layers: int
    num_global_layers: int
    sliding_kv_heads: int
    global_kv_heads: int
    sliding_head_dim: int
    global_head_dim: int
    sliding_window: int
    kv_block_size: int = 16
    hybrid_kv_group_count: int = (
        6  # vLLM hybrid page allocator group count (5 SW + 1 Global)
    )
    activation_peak_bytes: int = int(0.99 * (1024**3))
    cudagraph_pool_bytes: int = int(3.49 * (1024**3))
    runtime_headroom_bytes: int = int(0.55 * (1024**3))
    hidden_size: int = 2816
    vocab_size: int = 262144
    num_heads: int = 16
    moe_topk: int = 8
    moe_activation: str = "gelu_tanh"
    logit_softcap: float | None = 30.0
    global_k_eq_v: bool = True

    @classmethod
    def gemma4_26b_a4b_nvfp4(cls) -> ModelWeightSpec:
        """Measured Gemma-4-26B-A4B-NVFP4 weight tenancy on RTX 5090 silicon.

        Exact two-point decomposition from live ws-1 gpu_worker.py logs:
          - TP=2, EP=2, gpu_util=0.88: 11.46 GiB consumed, 4.48 GiB act+CG, 11.14 GiB KV
            -> 248,699..249,135 tok (sw6), 365,735 tok (sw4)
          - TP=1, EP=1, gpu_util=0.90: 19.67 GiB consumed, 5.11 GiB act+CG, 2.92 GiB KV
            -> 32,629 tok (sw6), 47,985 tok (sw4)
        """
        gib = 1024**3
        return cls(
            model_id="Gemma-4-26B-A4B-NVFP4",
            # Dense QKV + O + dense FFN across 30 layers: ~1.10 GiB total
            dense_attn_mlp_bytes=int(1.10 * gib),
            # 128 NVFP4 experts across 30 layers: 13.43 GiB total
            expert_moe_bytes=int(13.43 * gib),
            # Tied BF16 embed_tokens [262144, 2816]: 1.38 GiB total
            embed_and_head_bytes=int(1.38 * gib),
            # Vision encoder + norms/routers + PyTorch/CUDA runtime context: 3.25 GiB
            non_sharded_misc_bytes=int(3.25 * gib),
            num_sliding_layers=25,
            num_global_layers=5,
            sliding_kv_heads=8,
            global_kv_heads=2,
            sliding_head_dim=256,
            global_head_dim=512,
            sliding_window=1024,
            kv_block_size=16,
            hybrid_kv_group_count=6,
            activation_peak_bytes=int(0.99 * gib),
            cudagraph_pool_bytes=int(3.49 * gib),
            runtime_headroom_bytes=int(0.42 * gib),
            hidden_size=2816,
            vocab_size=262144,
            num_heads=16,
            moe_topk=8,
            moe_activation="gelu_tanh",
            logit_softcap=30.0,
            global_k_eq_v=True,
        )

    @classmethod
    def from_model_config(
        cls,
        config: Mapping[str, Any] | Any,
        *,
        model_id: str | None = None,
        weight_dtype_bytes: float = 2.0,
        moe_weight_dtype_bytes: float = 0.5625,
    ) -> ModelWeightSpec:
        """Build a model-agnostic ``ModelWeightSpec`` from a HF config or dict.

        Supports nested ``text_config`` (multimodal checkpoints), dense and MoE
        architectures, sliding/global hybrid attention, and uncapped or
        softcapped vocabulary heads.

        Args:
            config: HuggingFace-style config object or mapping.
            model_id: Optional explicit model identifier override.
            weight_dtype_bytes: Bytes per dense/embedding parameter (default BF16=2.0).
            moe_weight_dtype_bytes: Bytes per MoE expert parameter
                (default NVFP4=0.5625).

        Returns:
            Populated ``ModelWeightSpec`` derived strictly from ``config``.
        """
        text_cfg = _cfg_get(config, None, "text_config")
        primary = text_cfg if text_cfg is not None else config
        fallback = config if text_cfg is not None else None

        def get(*keys: str, default: Any = None) -> Any:
            return _cfg_get(primary, fallback, *keys, default=default)

        resolved_id = (
            model_id
            or _cfg_get(config, primary, "_name_or_path", "model_id", "model_type")
            or "custom_model"
        )
        hidden_size = int(get("hidden_size", "n_embd", "d_model", default=0))
        if hidden_size <= 0:
            raise ValueError("Model config must specify a positive hidden_size")
        vocab_size = int(get("vocab_size", default=32000))
        num_heads = int(get("num_attention_heads", "n_head", "num_heads", default=0))
        if num_heads <= 0:
            raise ValueError("Model config must specify a positive num_attention_heads")
        num_kv_heads = int(
            get("num_key_value_heads", "num_kv_heads", default=num_heads)
        )
        base_head_dim = int(get("head_dim", default=max(1, hidden_size // num_heads)))
        global_head_dim = int(get("global_head_dim", default=base_head_dim))
        sliding_head_dim = int(get("sliding_head_dim", default=base_head_dim))
        global_kv_heads = int(get("num_global_key_value_heads", default=num_kv_heads))
        sliding_kv_heads = int(get("num_sliding_key_value_heads", default=num_kv_heads))

        num_layers = int(get("num_hidden_layers", "n_layer", "num_layers", default=0))
        explicit_sw = get("num_sliding_layers")
        explicit_gl = get("num_global_layers")
        layer_types = get("layer_types")
        sliding_window = int(get("sliding_window", default=0) or 0)
        use_sliding_window = get("use_sliding_window")
        sw_pattern = int(get("sliding_window_pattern", default=0) or 0)

        if explicit_sw is not None or explicit_gl is not None:
            num_sliding_layers = int(explicit_sw or 0)
            num_global_layers = int(explicit_gl or 0)
            if num_layers <= 0:
                num_layers = num_sliding_layers + num_global_layers
        elif layer_types:
            lt_lower = [str(lt).lower() for lt in layer_types]
            num_layers = num_layers or len(lt_lower)
            num_sliding_layers = sum("sliding" in lt for lt in lt_lower)
            num_global_layers = sum(
                ("full" in lt or "global" in lt) and "sliding" not in lt
                for lt in lt_lower
            )
            if num_sliding_layers + num_global_layers == 0:
                num_global_layers = len(lt_lower)
        elif sw_pattern > 1 and num_layers > 0:
            num_global_layers = num_layers // sw_pattern
            num_sliding_layers = num_layers - num_global_layers
        elif sliding_window > 0 and use_sliding_window is not False and num_layers > 0:
            max_win_layers = get("max_window_layers")
            if max_win_layers is not None:
                num_global_layers = min(num_layers, int(max_win_layers))
                num_sliding_layers = max(0, num_layers - num_global_layers)
            elif use_sliding_window is True:
                num_sliding_layers = num_layers
                num_global_layers = 0
            else:
                num_sliding_layers = 0
                num_global_layers = num_layers
        else:
            if num_layers <= 0:
                raise ValueError(
                    "Model config must specify a positive num_hidden_layers"
                )
            num_sliding_layers = 0
            num_global_layers = num_layers

        if num_sliding_layers == 0:
            sliding_window = 0

        global_k_eq_v = bool(get("attention_k_eq_v", "global_k_eq_v", default=False))
        raw_softcap = get("final_logit_softcapping", "logit_softcap", default=None)
        logit_softcap = (
            float(raw_softcap)
            if raw_softcap is not None and float(raw_softcap) > 0.0
            else None
        )

        num_experts = int(
            get("num_experts", "num_local_experts", "n_routed_experts", default=0) or 0
        )
        if get("enable_moe_block") is False:
            num_experts = 0
        is_moe = num_experts > 1
        raw_topk = get("top_k_experts", "num_experts_per_tok", "moe_topk", default=0)
        moe_topk = int(raw_topk or 0) if is_moe else 0
        if is_moe and moe_topk <= 0:
            moe_topk = 1
        raw_act = str(
            get("moe_activation", "hidden_activation", "hidden_act", default="silu")
        )
        moe_activation = "gelu_tanh" if raw_act == "gelu_pytorch_tanh" else raw_act

        intermediate_size = int(get("intermediate_size", default=hidden_size * 4))
        moe_intermediate_size = int(
            get("moe_intermediate_size", default=intermediate_size)
        )
        shared_exp_inter = int(get("shared_expert_intermediate_size", default=0) or 0)
        first_k_dense = int(get("first_k_dense_replace", default=0) or 0)
        tie_embeddings = bool(get("tie_word_embeddings", default=True))

        sw_attn_params = (
            hidden_size * (num_heads * sliding_head_dim) * 2
            + hidden_size * (sliding_kv_heads * sliding_head_dim) * 2
        )
        gl_kv_mult = 1 if global_k_eq_v else 2
        gl_attn_params = (
            hidden_size * (num_heads * global_head_dim) * 2
            + hidden_size * (global_kv_heads * global_head_dim) * gl_kv_mult
        )
        other_layers = max(0, num_layers - num_sliding_layers - num_global_layers)
        attn_params = (
            num_sliding_layers * sw_attn_params
            + num_global_layers * gl_attn_params
            + other_layers * (4 * hidden_size * hidden_size)
        )

        if is_moe:
            num_moe_layers = max(0, num_layers - first_k_dense)
            dense_ffn_layers = min(num_layers, first_k_dense)
            has_parallel_dense_ffn = (
                get("enable_moe_block") is True and get("intermediate_size") is not None
            )
            dense_ffn_params = dense_ffn_layers * (3 * hidden_size * intermediate_size)
            if shared_exp_inter > 0:
                dense_ffn_params += num_moe_layers * (
                    3 * hidden_size * shared_exp_inter
                )
            elif has_parallel_dense_ffn:
                dense_ffn_params += num_moe_layers * (
                    3 * hidden_size * intermediate_size
                )
            moe_params = (
                num_moe_layers * num_experts * (3 * hidden_size * moe_intermediate_size)
            )
        else:
            dense_ffn_params = num_layers * (3 * hidden_size * intermediate_size)
            moe_params = 0

        dense_attn_mlp_bytes = int(
            round((attn_params + dense_ffn_params) * weight_dtype_bytes)
        )
        expert_moe_bytes = int(round(moe_params * moe_weight_dtype_bytes))
        embed_mult = 1 if tie_embeddings else 2
        embed_and_head_bytes = int(
            round(vocab_size * hidden_size * weight_dtype_bytes * embed_mult)
        )

        router_and_norm_bytes = (
            num_layers
            * (4 * hidden_size + (hidden_size * num_experts if is_moe else 0))
            * 2
        )
        total_w = dense_attn_mlp_bytes + expert_moe_bytes + embed_and_head_bytes
        gib = 1024**3
        mib = 1024**2
        non_sharded_misc_bytes = router_and_norm_bytes + min(
            int(1.5 * gib), max(64 * mib, int(0.05 * total_w))
        )
        scale = min(1.0, total_w / (16.0 * gib))
        activation_peak_bytes = max(32 * mib, int(0.99 * gib * scale))
        cudagraph_pool_bytes = max(64 * mib, int(3.49 * gib * scale))
        runtime_headroom_bytes = max(64 * mib, int(0.42 * gib * scale))
        hybrid_kv_group_count = (
            2 if (num_sliding_layers > 0 and num_global_layers > 0) else 1
        )

        return cls(
            model_id=str(resolved_id),
            dense_attn_mlp_bytes=dense_attn_mlp_bytes,
            expert_moe_bytes=expert_moe_bytes,
            embed_and_head_bytes=embed_and_head_bytes,
            non_sharded_misc_bytes=non_sharded_misc_bytes,
            num_sliding_layers=num_sliding_layers,
            num_global_layers=num_global_layers,
            sliding_kv_heads=sliding_kv_heads,
            global_kv_heads=global_kv_heads,
            sliding_head_dim=sliding_head_dim,
            global_head_dim=global_head_dim,
            sliding_window=sliding_window,
            kv_block_size=int(get("kv_block_size", default=16)),
            hybrid_kv_group_count=hybrid_kv_group_count,
            activation_peak_bytes=activation_peak_bytes,
            cudagraph_pool_bytes=cudagraph_pool_bytes,
            runtime_headroom_bytes=runtime_headroom_bytes,
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            num_heads=num_heads,
            moe_topk=moe_topk,
            moe_activation=moe_activation,
            logit_softcap=logit_softcap,
            global_k_eq_v=global_k_eq_v,
        )


@dataclass(frozen=True)
class WorkloadRegime:
    """Symbolic serving regime (ctx, BS, query tokens/seq, prefix sharing)."""

    name: str
    ctx_len: int
    batch_seqs: int  # total cluster-wide concurrent sequences
    query_tokens_per_seq: int = 1  # 1 = AR decode; B_tree > 1 = continued prefill
    shared_prefix_frac: float = (
        0.0  # 0.0 = independent streams; ~0.95 = shared-KV tree verify
    )
    priority_weight: float = 1.0
    latency_sla_ms: float | None = None


@dataclass(frozen=True)
class TenancyConfig:
    """Physical sharding factors & persisted codecs determining per-rank VRAM."""

    tp_dense: int = 1  # shard factor on dense attn/MLP & embed
    ep_size: int = 1  # shard factor on MoE experts
    cp_size: int = 1  # shard factor on KV sequence length
    dp_size: int = 1  # number of independent data-parallel replicas
    sliding_kv_codec: str = "sw_had6_v1"
    global_kv_codec: str = "keqv_bs46_v1"
    lm_head_codec: str = "lm_head_bs_lt8_v1"
    workspace_bytes: int = 128 * 1024 * 1024
    ep_backend: str = ""
    ipc_workspace: ScopedWorkspacePlan | None = None

    def __post_init__(self) -> None:
        if not self.ep_backend:
            backend = "none" if self.ep_size == 1 else "ag_rs_bf16"
            object.__setattr__(self, "ep_backend", backend)
        legal = (
            ("none",)
            if self.ep_size == 1
            else ("ag_rs_bf16", "mesh_ipc_p2p", "metal_rdma_ep")
        )
        if self.ep_backend not in legal:
            raise PlacementTypeError(f"Invalid {self.ep_backend=} for {self.ep_size=}")
        if self.ipc_workspace is not None:
            if self.ep_backend not in ("mesh_ipc_p2p", "metal_rdma_ep"):
                raise PlacementTypeError(
                    "IPC/RDMA workspace requires mesh_ipc_p2p or metal_rdma_ep"
                )
            self.ipc_workspace.validate()


def ipc_peer_workspace(
    max_tokens: int,
    ep_size: int,
    wire_codec: str,
    hidden: int = 2816,
    top_k: int = 8,
    *,
    dispatch_wire_codec: str | None = None,
) -> ScopedWorkspacePlan:
    """Per-owner receive windows. A peer writes each routed token at most once."""
    combine_codec = CODEC_DEFINITIONS[wire_codec]
    disp_codec = CODEC_DEFINITIONS[
        wire_codec if dispatch_wire_codec is None else dispatch_wire_codec
    ]
    disp_row_bytes = (
        (hidden + disp_codec.block_elems - 1)
        // disp_codec.block_elems
        * disp_codec.block_bytes
    )
    combine_row_bytes = (
        (hidden + combine_codec.block_elems - 1)
        // combine_codec.block_elems
        * combine_codec.block_bytes
    )
    peer_rows = max_tokens * (ep_size - 1)
    offset = 0
    slots = []
    # Dispatch rows carry source indices, expert IDs and FP32 routing weights.
    for name, stride in (
        ("dispatch", disp_row_bytes + 4 + 8 * top_k),
        ("combine", combine_row_bytes),
    ):
        size = peer_rows * stride
        offset = (offset + 255) // 256 * 256
        slots.append(
            WorkspaceSlotSpec(
                len(slots),
                offset,
                size,
                value_names=(name,),
                mem_scope=MemScope.P2P_VISIBLE,
            )
        )
        offset += size
    return ScopedWorkspacePlan("ep_peer_windows", "moe", True, offset, tuple(slots))


@dataclass(frozen=True)
class VRAMBreakdown:
    """Proven per-rank VRAM accounting & maximum KV token capacity."""

    weights_bytes: int
    detached_head_bytes: int
    non_weight_fixed_bytes: int  # activations + cudagraph + workspaces + headroom
    kv_required_bytes: int  # KV needed for the requested WorkloadRegime
    kv_available_bytes: int  # remaining HBM budget for KV cache
    kv_bytes_per_token_per_rank: float
    max_kv_tokens_per_replica: int  # total tokens storable in KV cache per DP replica
    max_concurrent_seqs_per_replica: float
    fits: bool
    vram_budget_bytes: int
    total_used_bytes: int


def kv_slot_bytes_per_head(codec_id: str, head_dim: int, *, is_keqv: bool) -> int:
    """Exact byte footprint per (token, kv_head) for a canonical KV codec."""
    if codec_id not in CODEC_DEFINITIONS:
        raise PlacementTypeError(f"Unknown KV codec {codec_id!r}")
    if is_keqv:
        if codec_id == "keqv_had6_v1":
            return 400
        if codec_id == "keqv_bs46_v1":
            return 304
        if codec_id == "keqv_kalomaze_v1":
            return 264
        if codec_id == "kv_fp8_v1":
            return head_dim
        if codec_id == "bf16":
            return head_dim * 2
    else:
        if codec_id == "sw_had6_v1":
            return 400
        if codec_id == "sw_had4_v1":
            return 272
        if codec_id == "kv_fp8_v1":
            return head_dim * 2  # K + V FP8
        if codec_id == "bf16":
            return head_dim * 4  # K + V BF16
    cdef = CODEC_DEFINITIONS[codec_id]
    n_vecs = 1 if is_keqv else 2
    return round(n_vecs * head_dim * cdef.avg_bpe_payload / 8.0)


def compute_vram_breakdown(
    model: ModelWeightSpec,
    tenancy: TenancyConfig,
    mesh: DeviceMesh,
    regime: WorkloadRegime,
    *,
    unified_hybrid_page_sizing: bool = True,
) -> VRAMBreakdown:
    """Compute coupled per-rank HBM footprint and verify capacity feasibility."""
    if (
        tenancy.tp_dense < 1
        or tenancy.ep_size < 1
        or tenancy.cp_size < 1
        or tenancy.dp_size < 1
    ):
        raise PlacementTypeError(f"All sharding factors must be >= 1, got {tenancy}")

    # 1. Weight bytes per rank
    dense_b = model.dense_attn_mlp_bytes // tenancy.tp_dense
    expert_b = model.expert_moe_bytes // tenancy.ep_size
    embed_b = model.embed_and_head_bytes // tenancy.tp_dense
    # Detached <8 bpe lm_head adds a small compressed copy alongside tied BF16
    # embed_tokens
    if tenancy.lm_head_codec == "lm_head_bs_lt8_v1":
        detached_head_b = int(
            (model.embed_and_head_bytes // tenancy.tp_dense) * (5.89 / 16.0)
        )
    else:
        detached_head_b = 0
    weights_b = dense_b + expert_b + embed_b + model.non_sharded_misc_bytes

    # 2. KV bytes per token per rank (accounting for TP head sharding, CP seq sharding,
    #    and vLLM's hybrid KV group page-size unification!)
    sw_h_local = (
        max(1, model.sliding_kv_heads // tenancy.tp_dense)
        if model.num_sliding_layers > 0 and model.sliding_kv_heads > 0
        else 0
    )
    gl_h_local = (
        max(1, model.global_kv_heads // tenancy.tp_dense)
        if model.num_global_layers > 0 and model.global_kv_heads > 0
        else 0
    )
    sw_slot = (
        kv_slot_bytes_per_head(
            tenancy.sliding_kv_codec, model.sliding_head_dim, is_keqv=False
        )
        if sw_h_local > 0
        else 0
    )
    gl_slot = (
        kv_slot_bytes_per_head(
            tenancy.global_kv_codec,
            model.global_head_dim,
            is_keqv=model.global_k_eq_v,
        )
        if gl_h_local > 0
        else 0
    )

    sw_layer_b_per_tok = sw_h_local * sw_slot
    gl_layer_b_per_tok = gl_h_local * gl_slot

    if (
        unified_hybrid_page_sizing
        and model.num_sliding_layers > 0
        and model.num_global_layers > 0
    ):
        # vLLM aligns hybrid page sizes to max(sw_page, gl_page) across hybrid groups.
        eff_layer_b = max(sw_layer_b_per_tok, gl_layer_b_per_tok)
        sw_layer_b_per_tok = gl_layer_b_per_tok = eff_layer_b
    sw_bytes = model.num_sliding_layers * sw_layer_b_per_tok
    gl_bytes = model.num_global_layers * gl_layer_b_per_tok
    if tenancy.global_kv_codec == "keqv_kalomaze_v1":
        gl_bytes += model.num_global_layers * gl_h_local * 304
    kv_b_per_tok_rank = (sw_bytes + gl_bytes) / tenancy.cp_size

    # 3. Fixed non-weight runtime overhead (activations + CUDA graphs + workspaces +
    # headroom)
    # Unsharded TP=1 captures ~0.63 GiB more activation/CUDA-graph scratch than TP>=2
    tp1_cg_extra = int(0.63 * (1024**3)) if tenancy.tp_dense == 1 else 0
    bs_per_replica = max(
        1, (regime.batch_seqs + tenancy.dp_size - 1) // tenancy.dp_size
    )
    ep_overhead = 0
    if tenancy.ep_backend == "ag_rs_bf16" and tenancy.tp_dense == 1:
        ep_overhead = int(2.92 * 1024**3)
    if tenancy.ep_backend == "mesh_ipc_p2p":
        workspace = tenancy.ipc_workspace or ipc_peer_workspace(
            bs_per_replica * regime.query_tokens_per_seq,
            tenancy.ep_size,
            "bf16",
            hidden=model.hidden_size,
            top_k=model.moe_topk,
        )
        ep_overhead = workspace.total_bytes
    workspace_arena_b = (
        ep_overhead + model.activation_peak_bytes + tenancy.workspace_bytes
    )
    fixed_runtime_b = (
        model.cudagraph_pool_bytes + tp1_cg_extra + model.runtime_headroom_bytes
    )
    fixed_b = workspace_arena_b + fixed_runtime_b

    # 4. Active KV tokens required by ``regime`` on each DP replica
    shared_len = int(regime.ctx_len * max(0.0, min(1.0, regime.shared_prefix_frac)))
    eff_sw_len = (
        min(regime.ctx_len, model.sliding_window)
        if model.sliding_window > 0
        else regime.ctx_len
    )
    shared_sw = max(0, shared_len - (regime.ctx_len - eff_sw_len))
    query = regime.query_tokens_per_seq
    shared_bytes = shared_sw * sw_bytes + shared_len * gl_bytes
    per_seq_bytes = (eff_sw_len - shared_sw + query) * sw_bytes + (
        regime.ctx_len - shared_len + query
    ) * gl_bytes
    active_bytes = shared_bytes + bs_per_replica * per_seq_bytes
    kv_req_b = (active_bytes + tenancy.cp_size - 1) // tenancy.cp_size

    # Delegate coupled (weight + KV + workspace + fixed runtime) footprint and
    # capacity-feasibility verification to the canonical ``wave_arena_ir`` solver.
    coupled_footprint = compute_coupled_vram_footprint(
        static_weight_bytes=weights_b,
        detached_head_bytes=detached_head_b,
        kv_cache_bytes=kv_req_b,
        persistent_state_bytes=0,
        workspace_arena_bytes=workspace_arena_b,
        fixed_runtime_bytes=fixed_runtime_b,
    )
    capacity_env = check_vram_capacity_budget(
        coupled_footprint,
        mesh.vram_bytes_per_rank,
        fail_closed=False,
    )
    kv_avail_b = capacity_env.kv_available_bytes
    # Note: a DP replica spans (cp_size) ranks along sequence axis -> total replica KV
    # capacity is kv_avail_b / kv_b_per_tok_rank tokens!
    max_kv_toks = int(kv_avail_b // max(1.0, kv_b_per_tok_rank))
    total_used_b = capacity_env.footprint.total_bytes
    fits = capacity_env.fits
    max_conc = max(0, kv_avail_b * tenancy.cp_size - shared_bytes) / max(
        1, per_seq_bytes
    )

    return VRAMBreakdown(
        weights_bytes=weights_b,
        detached_head_bytes=detached_head_b,
        non_weight_fixed_bytes=fixed_b,
        kv_required_bytes=kv_req_b,
        kv_available_bytes=kv_avail_b,
        kv_bytes_per_token_per_rank=kv_b_per_tok_rank,
        max_kv_tokens_per_replica=max_kv_toks,
        max_concurrent_seqs_per_replica=max_conc,
        fits=fits,
        vram_budget_bytes=mesh.vram_bytes_per_rank,
        total_used_bytes=total_used_b,
    )
