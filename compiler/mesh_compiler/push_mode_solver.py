"""AOT piecewise 1-push vs 2-push (FFN/attention disaggregation) planner.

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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from .codec import CodecPolicy, select_codec_route
from .codec_registry import CODEC_DEFINITIONS
from .hardware_model import (
    ClusterGraph,
    DmaDriverCaps,
    HwOperand,
    NodeArch,
    TransportProfile,
    derive_cut_comm_cost,
    get_node_arch,
    resolve_node_arch_from_model,
    resolve_transport_profile,
)


def _probe_live_mesh0_wire(
    stat: Mapping[str, Any] | None = None,
) -> tuple[float | None, DmaDriverCaps | None]:
    raw_stat = stat
    if raw_stat is None:
        try:
            from .bridge import probe_live_mesh0_stat
            raw_stat = probe_live_mesh0_stat()
        except Exception:
            raw_stat = None
    if not isinstance(raw_stat, Mapping) or not raw_stat.get("up"):
        return None, None
    caps = DmaDriverCaps.from_mesh_stat(raw_stat)
    m = raw_stat.get("map")
    pair_bw: dict[tuple[int, int], float] = {}
    if isinstance(m, Mapping):
        for e in (m.get("links") or ()):
            if not isinstance(e, Sequence) or isinstance(e, (str, bytes)) or len(e) < 3:
                continue
            bps = float(e[2]) if e[2] is not None else 0.0
            if bps <= 0.0:
                continue
            tr = str(e[3]) if (len(e) >= 4 and e[3] is not None) else "ibv"
            pair = (min(int(e[0]), int(e[1])), max(int(e[0]), int(e[1])))
            pair_bw[pair] = pair_bw.get(pair, 0.0) + float(resolve_transport_profile(bps, tr).rate_gbs)
    if pair_bw:
        return min(pair_bw.values()), caps
    peers = raw_stat.get("peers") or ()
    peer_dicts = [p for p in peers if isinstance(p, Mapping)]
    paired = [p for p in peer_dicts if p.get("phase") in (None, "PAIRED")]
    active = paired if paired else peer_dicts
    rates: list[float] = []
    for pr in active:
        bw = pr.get("bandwidth")
        if bw is not None and float(bw) > 0.0:
            rates.append(float(resolve_transport_profile(float(bw), str(pr.get("transport") or "ibv")).rate_gbs))
    return (min(rates) if rates else None), caps


def _resolve_live_node_arch(stat: Mapping[str, Any] | None = None) -> NodeArch | None:
    if isinstance(stat, Mapping) and stat.get("up"):
        local_nid = stat.get("node")
        nodes = stat.get("nodes") or ()
        ordered = sorted(
            (nd for nd in nodes if isinstance(nd, Mapping)),
            key=lambda nd: 0 if (local_nid is not None and nd.get("node") == local_nid) else 1,
        )
        for nd in ordered:
            model_str = str(nd.get("model") or "").strip()
            if model_str:
                try:
                    return resolve_node_arch_from_model(model_str)
                except KeyError:
                    continue
    try:
        import subprocess
        proc = subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True, timeout=0.5)
        if proc.returncode == 0 and proc.stdout.strip():
            return resolve_node_arch_from_model(proc.stdout.strip())
    except Exception:
        pass
    return None


def _extract_fabric_bw_gbs(fabric: Any) -> float | None:
    links = getattr(fabric, "links", None)
    if not links:
        return None
    inter = [lk for lk in links if not getattr(lk, "is_intra_node", False)]
    active = inter if inter else list(links)
    pair_bw: dict[tuple[int, ...], float] = {}
    for lk in active:
        bw_fn = getattr(lk, "effective_bw_gbs", None)
        bw = (
            float(bw_fn())
            if callable(bw_fn)
            else float(getattr(lk, "rate_gbs", getattr(lk, "bandwidth_gbs", 0.0)))
        )
        if bw <= 0.0:
            continue
        if not getattr(lk, "full_duplex", True):
            bw *= 0.5
        if inter:
            key: tuple[int, ...] = (int(getattr(lk, "src_node", getattr(lk, "src", 0))), int(getattr(lk, "dst_node", getattr(lk, "dst", 0))))
        else:
            key = (
                int(getattr(lk, "src_node", 0)),
                int(getattr(lk, "src_device", 0)),
                int(getattr(lk, "dst_node", 0)),
                int(getattr(lk, "dst_device", 0)),
            )
        pair_bw[key] = pair_bw.get(key, 0.0) + bw
    return min(pair_bw.values()) if pair_bw else None


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    mem_bw_gbs: float
    peak_tflops: float
    nvfp4_tflops: float
    sdpa_tflops: float
    crossing_base_us: float
    wire_bw_gbs: float | None = None
    weight_bw_eff: float = 0.65
    kv_bw_eff: float = 0.70
    node_arch: NodeArch | None = None
    hop_alpha_us: float | None = None

    @classmethod
    def from_node_arch(
        cls,
        target: str | NodeArch,
        *,
        crossing_base_us: float | None = None,
        wire_bw_gbs: float | None = None,
        dma_caps: Any = None,
        transport_profile: TransportProfile | None = None,
        cluster: ClusterGraph | None = None,
        topology: Any = None,
        fabric: Any = None,
    ) -> HardwareProfile:
        node = get_node_arch(target)
        live_bw: float | None = None
        live_caps: DmaDriverCaps | None = None
        if wire_bw_gbs is None and transport_profile is None and cluster is None and topology is None and fabric is None:
            live_bw, live_caps = _probe_live_mesh0_wire()
        eff_caps = (
            dma_caps
            if dma_caps is not None
            else (
                DmaDriverCaps.from_transport_profile(transport_profile)
                if transport_profile is not None
                else (
                    getattr(fabric, "dma_caps", None)
                    if (fabric is not None and getattr(fabric, "dma_caps", None) is not None)
                    else (live_caps if live_caps is not None else DmaDriverCaps.from_live_mesh0())
                )
            )
        )
        eff_wire_bw: float | None = float(wire_bw_gbs) if wire_bw_gbs is not None else None
        if eff_wire_bw is None and transport_profile is not None and float(transport_profile.rate_gbs) > 0.0:
            eff_wire_bw = float(transport_profile.rate_gbs)
        if eff_wire_bw is None and cluster is not None and cluster.topology.links:
            eff_wire_bw = float(cluster.topology.bottleneck_rate_gbs(cluster.node_ids))
        if eff_wire_bw is None and topology is not None and getattr(topology, "links", None):
            eff_wire_bw = float(topology.bottleneck_rate_gbs())
        if eff_wire_bw is None and fabric is not None:
            eff_wire_bw = _extract_fabric_bw_gbs(fabric)
        if eff_wire_bw is None and live_bw is not None:
            eff_wire_bw = live_bw
        if crossing_base_us is not None:
            eff_base_us = float(crossing_base_us)
        elif transport_profile is not None:
            eff_base_us = float(transport_profile.eff_hop_alpha_us) + float(transport_profile.doorbell_alpha_us)
        else:
            eff_base_us = float(eff_caps.hop_alpha_us) + float(eff_caps.doorbell_alpha_us)
        bf16_tf = node.mma_tflops(HwOperand.BF16) or node.alu_f32_tflops
        fp4_tf = node.mma_tflops(HwOperand.FP4) or (0.35 * bf16_tf)
        sdpa_tf = 0.25 * bf16_tf
        return cls(
            name=node.sku_id,
            mem_bw_gbs=node.total_dram_bw_gbs,
            peak_tflops=round(bf16_tf, 2),
            nvfp4_tflops=round(fp4_tf, 2),
            sdpa_tflops=round(sdpa_tf, 2),
            crossing_base_us=eff_base_us,
            wire_bw_gbs=eff_wire_bw,
            weight_bw_eff=node.mem_bw_efficiency * 0.78,
            kv_bw_eff=node.mem_bw_efficiency * 0.82,
            node_arch=node,
            hop_alpha_us=float(eff_caps.hop_alpha_us),
        )

    @classmethod
    def live(
        cls,
        *,
        node_arch: str | NodeArch | None = None,
        crossing_base_us: float | None = None,
        wire_bw_gbs: float | None = None,
        dma_caps: Any = None,
        transport_profile: TransportProfile | None = None,
        cluster: ClusterGraph | None = None,
        topology: Any = None,
        fabric: Any = None,
    ) -> HardwareProfile:
        try:
            from .bridge import probe_live_mesh0_stat
            stat = probe_live_mesh0_stat()
        except Exception:
            stat = None
        target: NodeArch | None = None
        if node_arch is not None:
            target = get_node_arch(node_arch)
        elif cluster is not None and cluster.nodes:
            target = cluster.nodes[0][1]
        elif fabric is not None and getattr(fabric, "node_arches", None):
            target = next(iter(fabric.node_arches.values()), None)
        if target is None:
            target = _resolve_live_node_arch(stat)
        if target is None:
            raise ValueError(
                "HardwareProfile.live() could not resolve NodeArch from /mesh0, hw.model, cluster, or fabric; "
                "pass node_arch or cluster explicitly"
            )
        live_bw, live_caps = _probe_live_mesh0_wire(stat)
        eff_wire_bw = wire_bw_gbs
        if eff_wire_bw is None and transport_profile is None and cluster is None and topology is None and fabric is None:
            eff_wire_bw = live_bw
        eff_caps = dma_caps if dma_caps is not None else live_caps
        return cls.from_node_arch(
            target,
            crossing_base_us=crossing_base_us,
            wire_bw_gbs=eff_wire_bw,
            dma_caps=eff_caps,
            transport_profile=transport_profile,
            cluster=cluster,
            topology=topology,
            fabric=fabric,
        )

    @classmethod
    def m6_mini(
        cls,
        *,
        wire_bw_gbs: float | None = None,
        dma_caps: Any = None,
        transport_profile: TransportProfile | None = None,
        cluster: ClusterGraph | None = None,
        topology: Any = None,
        fabric: Any = None,
    ) -> HardwareProfile:
        return cls.from_node_arch(
            "apple_m6",
            wire_bw_gbs=wire_bw_gbs,
            dma_caps=dma_caps,
            transport_profile=transport_profile,
            cluster=cluster,
            topology=topology,
            fabric=fabric,
        )

    @classmethod
    def m5_ultra(
        cls,
        *,
        wire_bw_gbs: float | None = None,
        dma_caps: Any = None,
        transport_profile: TransportProfile | None = None,
        cluster: ClusterGraph | None = None,
        topology: Any = None,
        fabric: Any = None,
    ) -> HardwareProfile:
        return cls.from_node_arch(
            "m5_ultra",
            wire_bw_gbs=wire_bw_gbs,
            dma_caps=dma_caps,
            transport_profile=transport_profile,
            cluster=cluster,
            topology=topology,
            fabric=fabric,
        )

    @classmethod
    def m5_max(
        cls,
        *,
        wire_bw_gbs: float | None = None,
        dma_caps: Any = None,
        transport_profile: TransportProfile | None = None,
        cluster: ClusterGraph | None = None,
        topology: Any = None,
        fabric: Any = None,
    ) -> HardwareProfile:
        return cls.from_node_arch(
            "m5_max",
            wire_bw_gbs=wire_bw_gbs,
            dma_caps=dma_caps,
            transport_profile=transport_profile,
            cluster=cluster,
            topology=topology,
            fabric=fabric,
        )

    @classmethod
    def m4_pro(
        cls,
        *,
        wire_bw_gbs: float | None = None,
        dma_caps: Any = None,
        transport_profile: TransportProfile | None = None,
        cluster: ClusterGraph | None = None,
        topology: Any = None,
        fabric: Any = None,
    ) -> HardwareProfile:
        return cls.from_node_arch(
            "m4_pro",
            wire_bw_gbs=wire_bw_gbs,
            dma_caps=dma_caps,
            transport_profile=transport_profile,
            cluster=cluster,
            topology=topology,
            fabric=fabric,
        )


def __getattr__(name: str) -> Any:
    if name == "M5_ULTRA":
        return HardwareProfile.m5_ultra()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
    kv_bytes_per_elem: float = 2.0  # 2.0 for BF16, ~0.625 for mixed compressed KV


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


def _resolve_hw_node_arch(hw: HardwareProfile) -> NodeArch:
    if hw.node_arch is not None:
        return hw.node_arch
    return get_node_arch(hw.name)


def _require_wire_bw_gbs(hw: HardwareProfile) -> float:
    bw = hw.wire_bw_gbs
    if bw is None:
        bw, _ = _probe_live_mesh0_wire()
    if bw is None or float(bw) <= 0.0:
        raise ValueError(
            f"HardwareProfile({hw.name!r}) has no wire_bw_gbs; pass wire_bw_gbs, "
            "transport_profile, cluster, topology, or fabric, or run on a live /mesh0 fabric"
        )
    return float(bw)


def _crossing_us(M: int, d_model: int, world_size: int, hw: HardwareProfile) -> float:
    if world_size <= 1:
        return 0.0
    raw_bytes = M * d_model * 2
    node = _resolve_hw_node_arch(hw)
    wire_bw = _require_wire_bw_gbs(hw)
    link_gbps = max(wire_bw, 1e-6) * 8.0
    if (d_model % max(1, int(node.fwht_quantum))) == 0:
        policy = CodecPolicy(mode="sync", max_kl=0.01, require_in_switch_reduce=True)
        decision = select_codec_route(raw_bytes, link_gbps, policy, node=node)
        codec_struct = CODEC_DEFINITIONS[decision.codec_name].codec_structure()
        wire_bytes = codec_struct.header_bytes_fixed + (
            M * d_model * (codec_struct.bpe_payload / 8.0)
        )
        transfer_us = (
            decision.predicted_us
            if link_gbps >= 1.0
            else (wire_bytes / (max(wire_bw, 1e-6) * 1e3))
        )
    else:
        bf16_struct = CODEC_DEFINITIONS["bf16"].codec_structure()
        wire_bytes = bf16_struct.header_bytes_fixed + (
            M * d_model * (bf16_struct.bpe_payload / 8.0)
        )
        transfer_us = wire_bytes / (max(wire_bw, 1e-6) * 1e3)
    eff_hop_us = (
        float(hw.hop_alpha_us)
        if hw.hop_alpha_us is not None
        else float(DmaDriverCaps.from_live_mesh0().hop_alpha_us)
    )
    hop_us = eff_hop_us * max(0, (world_size - 1).bit_length() - 1)
    return hw.crossing_base_us + hop_us + transfer_us


def _attention_cost(
    spec, M, seq_len, hw, head_share, kv_share, *, sequences=1, shared_prefix_frac=0.0
):
    """Local weights, owned KV capacity, kernel time (us), and full weight bytes."""
    q_dim = spec.n_q_heads * spec.head_dim
    kv_dim = spec.n_kv_heads * spec.head_dim if spec.has_kv else 0
    q_width = (2 + spec.has_attn_gate) * q_dim + spec.n_q_heads * spec.d_rel
    params = spec.d_model * (q_width * head_share + 2 * kv_dim * kv_share)
    weights = params * spec.weight_bytes_per_param
    tf = hw.nvfp4_tflops if spec.weight_bytes_per_param < 1 else hw.peak_tflops
    projection = max(
        weights / (hw.mem_bw_gbs * hw.weight_bw_eff * 1e3), 2 * M * params / (tf * 1e6)
    )
    window = (
        min(seq_len, spec.window) if spec.is_sliding and spec.window > 0 else seq_len
    )
    length = max(1, window)
    shared = max(0, int(seq_len * shared_prefix_frac) - (seq_len - length))
    slots = shared + sequences * (length - shared)
    kv = 2 * spec.n_kv_heads * slots * spec.head_dim * spec.kv_bytes_per_elem * kv_share
    flops = 4 * M * spec.n_q_heads * length * (spec.head_dim + 0.5 * spec.d_rel)
    sdpa = max(
        kv / (hw.mem_bw_gbs * hw.kv_bw_eff * 1e3),
        flops * head_share / (hw.sdpa_tflops * 1e6),
    )
    full_weights = spec.d_model * (q_width + 2 * kv_dim) * spec.weight_bytes_per_param
    kv_storage = (
        2
        * spec.n_kv_heads
        * (slots + M)
        * spec.head_dim
        * spec.kv_bytes_per_elem
        * kv_share
        if spec.has_kv
        else 0
    )
    launch_us = float(_resolve_hw_node_arch(hw).launch_alpha_us)
    return (
        weights,
        kv_storage,
        projection + sdpa + launch_us * (2.0 if M <= 4 else 1.0),
        full_weights,
    )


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
    hw = hw or HardwareProfile.live()
    splits = list(tp_splits) if tp_splits is not None else [1.0] * world_size
    max_share = max(splits) / sum(splits)

    # Can KV heads actually be sharded across TP ranks?
    kv_shardable = (spec.n_kv_heads >= world_size) and (
        spec.n_kv_heads % world_size == 0
    )
    # Can Q heads be sharded cleanly across TP ranks?
    q_shardable = spec.n_q_heads >= world_size
    if not q_shardable:
        return LayerPushDecision(spec.layer_idx, True, 0.0, 1e9, 1e9)

    def duration(share, kv_share):
        return _attention_cost(spec, M, seq_len, hw, share, kv_share)[2]

    t_1push = duration(1.0, 1.0)
    t_2push = duration(max_share, max_share if kv_shardable else 1.0)
    t_2push += _crossing_us(M, spec.d_model, world_size, hw)
    use_1p = t_1push <= t_2push
    return LayerPushDecision(
        layer_idx=spec.layer_idx,
        use_1push=use_1p,
        t_1push_us=round(t_1push, 2),
        t_2push_us=round(t_2push, 2),
        saved_us=round(abs(t_2push - t_1push), 2),
    )


def solve_layer_push_mode_graph(
    spec: LayerAttnSpec,
    *,
    cluster: ClusterGraph,
    subgroup: Sequence[Any] | None = None,
    M: int,
    seq_len: int,
    shares: Mapping[Any, float] | None = None,
    wire_codec_id: str = "bf16",
    crossing_base_us: float | None = None,
    dma_caps: DmaDriverCaps | None = None,
) -> LayerPushDecision:
    """Graph- and heterogeneity-aware 1-push vs 2-push decision over ``ClusterGraph``.

    Evaluates the slowest node's attention work under its actual ``NodeArch``
    and the true induced-subgraph collective crossing latency (taking asymmetric
    multi-cable cuts and heterogeneous endpoints as operands).
    """
    sub = tuple(cluster.node_ids if subgroup is None else subgroup)
    world_size = len(sub)
    if world_size <= 1:
        return LayerPushDecision(spec.layer_idx, True, 0.0, 0.0, 0.0)
    q_shardable = spec.n_q_heads >= world_size
    if not q_shardable:
        return LayerPushDecision(spec.layer_idx, True, 0.0, 1e9, 1e9)
    kv_shardable = (spec.n_kv_heads >= world_size) and (
        spec.n_kv_heads % world_size == 0
    )

    eff_caps = dma_caps if dma_caps is not None else DmaDriverCaps.from_live_mesh0()

    if shares is None:
        norm_shares = {u: 1.0 / world_size for u in sub}
    else:
        tot = sum(float(shares[u]) for u in sub)
        norm_shares = {u: float(shares[u]) / max(tot, 1e-12) for u in sub}

    t_1push = max(
        _attention_cost(
            spec,
            M,
            seq_len,
            HardwareProfile.from_node_arch(
                cluster.node_arch(u),
                crossing_base_us=crossing_base_us,
                dma_caps=eff_caps,
                cluster=cluster,
            ),
            1.0,
            1.0,
        )[2]
        for u in sub
    )
    t_2push_local = max(
        _attention_cost(
            spec,
            M,
            seq_len,
            HardwareProfile.from_node_arch(
                cluster.node_arch(u),
                crossing_base_us=crossing_base_us,
                dma_caps=eff_caps,
                cluster=cluster,
            ),
            norm_shares[u],
            norm_shares[u] if kv_shardable else 1.0,
        )[2]
        for u in sub
    )
    wire_struct = CODEC_DEFINITIONS[wire_codec_id].codec_structure()
    comm = derive_cut_comm_cost(
        cluster,
        sub,
        M * spec.d_model,
        wire_struct,
        op_kind="allreduce",
        shares=norm_shares,
        dma_caps=eff_caps,
    )
    extra_base_us = (
        max(0.0, float(crossing_base_us) - float(comm.latency_us))
        if crossing_base_us is not None
        else 0.0
    )
    t_2push = t_2push_local + comm.time_us + extra_base_us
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
        solve_layer_push_mode(
            s, world_size=world_size, M=M, seq_len=seq_len, tp_splits=tp_splits, hw=hw
        )
        for s in specs
    )
    return _bucket_plan(bucket_name, world_size, M, seq_len, decisions, uniform_bucket)


def _bucket_plan(bucket_name, world_size, M, seq_len, decisions, uniform_bucket):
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


def attention_layer_graph(spec: LayerAttnSpec):
    """A head-partitionable attention block ending at the FFN's concrete input."""
    from .placement_ir import OpAlgebraicKind, TensorType, TypedIRNode, TypedLayerGraph

    hidden = TensorType(("M", spec.d_model))
    name = f"attention.{spec.layer_idx}"
    node = TypedIRNode(
        name,
        OpAlgebraicKind.ATTENTION_BLOCK,
        ("hidden",),
        "projected",
        (hidden,),
        hidden,
        attrs={"attention_spec": spec},
    )
    return TypedLayerGraph(name, {"hidden": hidden}, (node,), ("projected",))


def solve_bucket_push_plan_via_graph_solver(
    layers: Sequence[LayerAttnSpec],
    world_size: int,
    M: int,
    seq_len: int,
    hw: HardwareProfile | None = None,
    *,
    tp_splits=None,
    bucket_name="bucket",
    uniform_bucket=False,
    topology=None,
) -> BucketPushPlan:
    """Solve the head placement and report both alternatives at the FFN boundary."""
    from .cluster_solver import QualityBudgetContract, RuntimeCapabilityMatrix
    from .codec_registry import NoFeasiblePlanError
    from .graph_solver import solve_ir_graph
    from .placement_ir import DeviceMesh
    from .topology import DirectedLink, TopologyGraph
    from .vram_capacity import WorkloadRegime

    hw = hw or HardwareProfile.live(topology=topology)
    node_arch = _resolve_hw_node_arch(hw)
    eff_topo = topology
    if eff_topo is None:
        ranks = tuple(range(world_size))
        if world_size > 1:
            link_bw = _require_wire_bw_gbs(hw)
            peers = {(u, (u + d) % world_size) for u in ranks for d in (-1, 1)}
            links = [
                DirectedLink(u, v, 1, link_bw, hw.crossing_base_us)
                for u, v in sorted(peers)
                if u != v
            ]
        else:
            links = []
        eff_topo = TopologyGraph(ranks, links)

    mesh = DeviceMesh.from_topology(
        eff_topo,
        hardware_profile=hw,
        vram_bytes_per_rank=int(node_arch.total_dram_bytes),
        shares=tp_splits,
    )
    if mesh.world_size != world_size:
        raise ValueError("world_size differs from the supplied topology")
    regime = WorkloadRegime(bucket_name, seq_len, 1, M)
    args = (
        mesh,
        regime,
        RuntimeCapabilityMatrix(),
        QualityBudgetContract(),
        mesh.vram_bytes_per_rank,
    )
    decisions = []
    for spec in layers:
        graph = attention_layer_graph(spec)
        solution = solve_ir_graph(graph, *args)
        chosen = solution.lowered_graph.nodes[0]
        replicated = not chosen.attrs["tp_axes"]
        fastest = solution.critical_path_ms * 1000
        other = float("inf")
        if world_size > 1 and spec.n_q_heads >= world_size:
            other_axes = ("node",) if replicated else ()
            (node,) = graph.nodes
            constrained = replace(
                node, attrs={**node.attrs, "attention_tp_axes": other_axes}
            )
            try:
                alternative = solve_ir_graph(
                    replace(graph, nodes=(constrained,)), *args
                )
                other = 1000 * alternative.critical_path_ms
            except NoFeasiblePlanError:
                pass  # The other schedule exceeds capacity.
        full, split = (fastest, other) if replicated else (other, fastest)
        decisions.append(
            LayerPushDecision(
                spec.layer_idx,
                replicated,
                round(full, 2),
                round(split, 2),
                round(abs(full - split), 2),
            )
        )
    return _bucket_plan(
        bucket_name, world_size, M, seq_len, tuple(decisions), uniform_bucket
    )


def gemma4_attn_specs(cfg: dict, weight_codec: str = "nvfp4") -> list[LayerAttnSpec]:
    n_layers = int(cfg["num_hidden_layers"])
    n_own = n_layers - int(cfg["num_kv_shared_layers"])
    w_bpp = 0.5625 if weight_codec == "nvfp4" else 2.0
    specs: list[LayerAttnSpec] = []
    for i in range(n_layers):
        is_sl = cfg["layer_types"][i] == "sliding_attention"
        hd = int(cfg["head_dim"]) if is_sl else int(cfg["global_head_dim"])
        specs.append(
            LayerAttnSpec(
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
            )
        )
    return specs


def inkling2_attn_specs(cfg, kv_bytes_per_elem: float = 0.75) -> list[LayerAttnSpec]:
    local_set = set(cfg.local_layer_ids)
    specs: list[LayerAttnSpec] = []
    for i in range(cfg.num_hidden_layers):
        is_loc = i in local_set
        specs.append(
            LayerAttnSpec(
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
            )
        )
    return specs
