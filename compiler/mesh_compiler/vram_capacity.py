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

from dataclasses import dataclass

from .codec_registry import CODEC_DEFINITIONS, MemScope
from .compiled_plan import ScopedWorkspacePlan, WorkspaceSlotSpec
from .placement_ir import DeviceMesh, PlacementTypeError


@dataclass(frozen=True)
class ModelWeightSpec:
    """Unsharded parameter bytes by tenancy class."""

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
    sw_h_local = max(1, model.sliding_kv_heads // tenancy.tp_dense)
    gl_h_local = max(1, model.global_kv_heads // tenancy.tp_dense)
    sw_slot = kv_slot_bytes_per_head(
        tenancy.sliding_kv_codec, model.sliding_head_dim, is_keqv=False
    )
    gl_slot = kv_slot_bytes_per_head(
        tenancy.global_kv_codec, model.global_head_dim, is_keqv=True
    )

    sw_layer_b_per_tok = sw_h_local * sw_slot
    gl_layer_b_per_tok = gl_h_local * gl_slot

    if unified_hybrid_page_sizing:
        # vLLM aligns hybrid page sizes to max(sw_page, gl_page) across the 6 groups
        # (5 sliding groups of 5 layers + 1 global group of 5 layers).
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
            bs_per_replica * regime.query_tokens_per_seq, tenancy.ep_size, "bf16"
        )
        ep_overhead = workspace.total_bytes
    fixed_b = (
        ep_overhead
        + model.activation_peak_bytes
        + model.cudagraph_pool_bytes
        + tp1_cg_extra
        + tenancy.workspace_bytes
        + model.runtime_headroom_bytes
    )

    kv_avail_b = max(
        0, mesh.vram_bytes_per_rank - weights_b - detached_head_b - fixed_b
    )
    # Note: a DP replica spans (cp_size) ranks along sequence axis -> total replica KV
    # capacity
    # is kv_avail_b / kv_b_per_tok_rank tokens!
    max_kv_toks = int(kv_avail_b // max(1.0, kv_b_per_tok_rank))

    # 4. Active KV tokens required by ``regime`` on each DP replica
    shared_len = int(regime.ctx_len * max(0.0, min(1.0, regime.shared_prefix_frac)))
    eff_sw_len = min(regime.ctx_len, model.sliding_window)
    shared_sw = max(0, shared_len - (regime.ctx_len - eff_sw_len))
    query = regime.query_tokens_per_seq
    shared_bytes = shared_sw * sw_bytes + shared_len * gl_bytes
    per_seq_bytes = (eff_sw_len - shared_sw + query) * sw_bytes + (
        regime.ctx_len - shared_len + query
    ) * gl_bytes
    active_bytes = shared_bytes + bs_per_replica * per_seq_bytes
    kv_req_b = (active_bytes + tenancy.cp_size - 1) // tenancy.cp_size
    total_used_b = weights_b + detached_head_b + fixed_b + kv_req_b
    fits = total_used_b <= mesh.vram_bytes_per_rank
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
