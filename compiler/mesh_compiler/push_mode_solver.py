"""AOT compiler-solved piecewise 1-push vs 2-push (FFN/attention disaggregation) planner.

For any model architecture, tensor-parallel world size, heterogeneous split vector,
and compiled bucket shape `(batch_size, q_len, seq_len)`, solves analytically whether
each layer (and each bucket) runs faster with:
  - 1-push (`attn_replicated=True`): replicate QKV/SDPA/O locally and skip the attention
    RDMA all-reduce crossing (only 1 crossing per layer, after FFN/MoE).
  - 2-push (`attn_replicated=False`): shard QKV/SDPA/O across TP ranks and pay 1 extra
    attention RDMA all-reduce crossing per layer.

Supports both bucket-level specialization (e.g. 1-push decode + 2-push prefill) and
per-layer piecewise specialization inside a single compiled graph (e.g. 1-push on local
sliding-window layers + 2-push on long-context global layers).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    mem_bw_gbs: float         # Effective DRAM bandwidth (GB/s) for dense/KV reads
    peak_tflops: float        # Effective Metal 4 MPP NAX BF16 compute throughput (TFLOP/s)
    nvfp4_tflops: float       # Effective Metal 4 MPP NAX NVFP4 SRAM-decompress throughput (TFLOP/s)
    sdpa_tflops: float        # Effective causal SDPA prefill throughput (TFLOP/s)
    crossing_base_us: float   # Base /mesh0 TB5 RDMA crossing latency (us) for 1-page frame
    wire_bw_gbs: float        # Per-rank effective TB5 wire throughput (GB/s) for large frames
    weight_bw_eff: float = 0.65
    kv_bw_eff: float = 0.70

    @classmethod
    def m5_ultra(cls) -> HardwareProfile:
        return cls(
            name="m5-ultra",
            mem_bw_gbs=760.0,
            peak_tflops=90.0,
            nvfp4_tflops=22.0,
            sdpa_tflops=14.0,
            crossing_base_us=16.0,
            wire_bw_gbs=16.0,
            weight_bw_eff=0.65,
            kv_bw_eff=0.72,
        )

    @classmethod
    def m5_max(cls) -> HardwareProfile:
        return cls(
            name="m5-max",
            mem_bw_gbs=540.0,
            peak_tflops=45.0,
            nvfp4_tflops=11.0,
            sdpa_tflops=7.0,
            crossing_base_us=16.0,
            wire_bw_gbs=10.0,
            weight_bw_eff=0.65,
            kv_bw_eff=0.72,
        )


@dataclass(frozen=True)
class LayerAttnSpec:
    layer_idx: int
    d_model: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    d_rel: int = 0
    is_sliding: bool = False
    window: int = 0
    has_kv: bool = True
    has_attn_gate: bool = False
    weight_bytes_per_param: float = 2.0  # 2.0 for BF16, 0.5625 for NVFP4
    kv_bytes_per_elem: float = 2.0       # 2.0 for BF16, ~0.625 for mixed compressed KV


@dataclass(frozen=True)
class LayerPushDecision:
    layer_idx: int
    use_1push: bool
    t_1push_us: float
    t_2push_us: float
    saved_us: float


@dataclass(frozen=True)
class BucketPushPlan:
    bucket_name: str
    world_size: int
    M: int
    seq_len: int
    layer_1push: tuple[bool, ...]
    decisions: tuple[LayerPushDecision, ...]
    total_1push_us: float
    total_2push_us: float
    total_piecewise_us: float

    @property
    def n_1push(self) -> int:
        return sum(1 for x in self.layer_1push if x)

    @property
    def n_2push(self) -> int:
        return len(self.layer_1push) - self.n_1push

    @property
    def summary_mode(self) -> str:
        if self.n_1push == len(self.layer_1push):
            return "1-push"
        if self.n_2push == len(self.layer_1push):
            return "2-push"
        return f"piecewise({self.n_1push}x1p+{self.n_2push}x2p)"


def _crossing_us(M: int, d_model: int, world_size: int, hw: HardwareProfile) -> float:
    if world_size <= 1:
        return 0.0
    # Payload bytes per rank: BF16 for <= 2 pages (gather), HAD8 (~1.06 B/elem) for larger frames
    raw_bytes = M * d_model * 2
    wire_bytes = raw_bytes if raw_bytes <= 8192 else int(M * d_model * 1.0625)
    # Multi-rank ring/tree fan-out adds small hop penalty (~1.5 us per doubling beyond 2)
    hop_us = 1.5 * max(0, (world_size - 1).bit_length() - 1)
    return hw.crossing_base_us + hop_us + (wire_bytes / (hw.wire_bw_gbs * 1e3))


def solve_layer_push_mode(
    spec: LayerAttnSpec,
    *,
    world_size: int,
    M: int,
    seq_len: int,
    tp_splits: Sequence[float] | None = None,
    hw: HardwareProfile | None = None,
) -> LayerPushDecision:
    if world_size <= 1:
        return LayerPushDecision(spec.layer_idx, True, 0.0, 0.0, 0.0)
    hw = hw or HardwareProfile.m5_ultra()
    splits = list(tp_splits) if tp_splits is not None else [1.0] * world_size
    max_share = max(splits) / sum(splits)

    # Can KV heads actually be sharded across TP ranks?
    kv_shardable = (spec.n_kv_heads >= world_size) and (spec.n_kv_heads % world_size == 0)
    # Can Q heads be sharded cleanly across TP ranks?
    q_shardable = (spec.n_q_heads >= world_size)
    if not q_shardable:
        return LayerPushDecision(spec.layer_idx, True, 0.0, 1e9, 1e9)

    q_dim = spec.n_q_heads * spec.head_dim
    kv_dim = (spec.n_kv_heads * spec.head_dim) if spec.has_kv else 0
    r_dim = spec.n_q_heads * spec.d_rel
    gate_dim = q_dim if spec.has_attn_gate else 0

    # Weight params for Q/K/V/R/Gate + O projections
    q_params_full = (q_dim + r_dim + gate_dim + q_dim) * spec.d_model  # q + r + gate + o
    kv_params_full = (2 * kv_dim) * spec.d_model
    q_params_shard = q_params_full * max_share
    kv_params_shard = kv_params_full * (max_share if kv_shardable else 1.0)

    eff_tflops = hw.nvfp4_tflops if spec.weight_bytes_per_param < 1.0 else hw.peak_tflops

    def _proj_us(params: float) -> float:
        w_bytes = params * spec.weight_bytes_per_param
        t_mem = w_bytes / (hw.mem_bw_gbs * hw.weight_bw_eff * 1e3)
        t_cmp = (2.0 * M * params) / (eff_tflops * 1e6)
        return max(t_mem, t_cmp) + (4.0 if M <= 4 else 2.0)

    eff_seq = min(seq_len, spec.window) if (spec.is_sliding and spec.window > 0) else seq_len
    eff_seq = max(1, eff_seq)

    # Attention SDPA cost (KV read bandwidth + QK/PV FLOPs)
    kv_read_bytes_full = 2.0 * spec.n_kv_heads * eff_seq * spec.head_dim * spec.kv_bytes_per_elem
    kv_read_bytes_shard = kv_read_bytes_full * (max_share if kv_shardable else 1.0)
    sdpa_flops_full = 4.0 * M * spec.n_q_heads * eff_seq * (spec.head_dim + 0.5 * spec.d_rel)
    sdpa_flops_shard = sdpa_flops_full * max_share

    t_sdpa_full = max(
        kv_read_bytes_full / (hw.mem_bw_gbs * hw.kv_bw_eff * 1e3),
        sdpa_flops_full / (hw.sdpa_tflops * 1e6),
    )
    t_sdpa_shard = max(
        kv_read_bytes_shard / (hw.mem_bw_gbs * hw.kv_bw_eff * 1e3),
        sdpa_flops_shard / (hw.sdpa_tflops * 1e6),
    )

    t_1push = _proj_us(q_params_full + kv_params_full) + t_sdpa_full
    t_2push = _proj_us(q_params_shard + kv_params_shard) + t_sdpa_shard + _crossing_us(M, spec.d_model, world_size, hw)
    use_1p = t_1push <= t_2push
    return LayerPushDecision(
        layer_idx=spec.layer_idx,
        use_1push=use_1p,
        t_1push_us=round(t_1push, 2),
        t_2push_us=round(t_2push, 2),
        saved_us=round(abs(t_2push - t_1push), 2),
    )


def solve_bucket_push_plan(
    bucket_name: str,
    specs: Sequence[LayerAttnSpec],
    *,
    world_size: int,
    M: int,
    seq_len: int,
    tp_splits: Sequence[float] | None = None,
    hw: HardwareProfile | None = None,
    uniform_bucket: bool = False,
) -> BucketPushPlan:
    decisions = tuple(
        solve_layer_push_mode(s, world_size=world_size, M=M, seq_len=seq_len, tp_splits=tp_splits, hw=hw)
        for s in specs
    )
    tot_1p = sum(d.t_1push_us for d in decisions)
    tot_2p = sum(d.t_2push_us for d in decisions)
    if uniform_bucket:
        use_1p_all = tot_1p <= tot_2p
        mask = tuple(use_1p_all for _ in decisions)
        tot_pw = tot_1p if use_1p_all else tot_2p
    else:
        mask = tuple(d.use_1push for d in decisions)
        tot_pw = sum(d.t_1push_us if d.use_1push else d.t_2push_us for d in decisions)
    return BucketPushPlan(
        bucket_name=bucket_name,
        world_size=world_size,
        M=M,
        seq_len=seq_len,
        layer_1push=mask,
        decisions=decisions,
        total_1push_us=round(tot_1p, 1),
        total_2push_us=round(tot_2p, 1),
        total_piecewise_us=round(tot_pw, 1),
    )


def gemma4_attn_specs(cfg: dict, weight_codec: str = "nvfp4") -> list[LayerAttnSpec]:
    n_layers = int(cfg["num_hidden_layers"])
    n_own = n_layers - int(cfg["num_kv_shared_layers"])
    w_bpp = 0.5625 if weight_codec == "nvfp4" else 2.0
    specs: list[LayerAttnSpec] = []
    for i in range(n_layers):
        is_sl = cfg["layer_types"][i] == "sliding_attention"
        hd = int(cfg["head_dim"]) if is_sl else int(cfg["global_head_dim"])
        specs.append(LayerAttnSpec(
            layer_idx=i,
            d_model=int(cfg["hidden_size"]),
            n_q_heads=int(cfg["num_attention_heads"]),
            n_kv_heads=int(cfg["num_key_value_heads"]),
            head_dim=hd,
            is_sliding=is_sl,
            window=int(cfg["sliding_window"]) if is_sl else 0,
            has_kv=(i < n_own),
            weight_bytes_per_param=w_bpp,
            kv_bytes_per_elem=2.0,
        ))
    return specs


def inkling2_attn_specs(cfg, kv_bytes_per_elem: float = 0.75) -> list[LayerAttnSpec]:
    local_set = set(cfg.local_layer_ids)
    specs: list[LayerAttnSpec] = []
    for i in range(cfg.num_hidden_layers):
        is_loc = i in local_set
        specs.append(LayerAttnSpec(
            layer_idx=i,
            d_model=cfg.hidden_size,
            n_q_heads=cfg.num_attention_heads,
            n_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            d_rel=cfg.d_rel,
            is_sliding=is_loc,
            window=cfg.sliding_window_size if is_loc else 0,
            has_kv=True,
            has_attn_gate=True,
            weight_bytes_per_param=2.0,
            kv_bytes_per_elem=kv_bytes_per_elem,
        ))
    return specs
