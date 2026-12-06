# SPDX-License-Identifier: Apache-2.0
"""P1: Distributed tensor types and the resharding lattice.

Implements Sections 2 & 3 of ``design/SPEC-aot-placement-collective-bisimulation.md``:
  - ``MeshAxis`` / ``DeviceMesh`` mapped onto ``TopologyGraph`` physical links
  - Placement, reduction state, storage codec, basis and memory scope
  - Closed resharding morphism lattice (collectives as typed coercions)
  - Hierarchical intra/inter-node communication cost model
  - Fail-closed ``type_check_graph`` over coarse typed layer graphs
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import cached_property
from itertools import product
from typing import Any

from .algebra import (
    ALG_C0_COMM,
    ALG_C1_LIFTED,
    ALG_C2_INTERVAL,
    ALG_NONE,
    RED_AFFINE_SCAN_F32,
    RED_GUMBEL_MAX_F32,
    RED_MAX_BF16,
    RED_MAX_F16,
    RED_MAX_F32,
    RED_MIN_BF16,
    RED_MIN_F16,
    RED_MIN_F32,
    RED_NONE,
    RED_ONLINE_LSE_F32,
    RED_ONLINE_SOFTMAX_F32,
    RED_SUM_F32,
    RED_WELFORD_F32,
    is_linear_coalescable_sum,
)
from .codec_registry import (
    CODEC_DEFINITIONS,
    IDENTITY_BASIS,
    RAD_FWHT64_BASIS,
    STORAGE_CODEC_TO_CANONICAL,
    ExecCodomain,
    KVViewSpec,
    MemScope,
    NoFeasiblePlanError,
    OrthoBasis,
    StorageCodec,
)

DEFAULT_STORAGE_CODEC_ID: str = STORAGE_CODEC_TO_CANONICAL[StorageCodec.STREAM_LUT_I8]
from .hardware_model import (
    ClusterGraph,
    DmaDriverCaps,
    HwOperand,
    M5_ULTRA_NODE,
    NodeArch,
    RTX_5090_NODE,
    get_node_arch,
)
from .push_mode_solver import M5_ULTRA, HardwareProfile
from .topology import DirectedLink, TopologyGraph


class PlacementTypeError(NoFeasiblePlanError):
    """Fail-closed error raised on invalid placement, reduction, or resharding."""


@dataclass(frozen=True)
class MeshAxis:
    """One logical/physical axis of a ``DeviceMesh``."""

    name: str
    size: int
    domain: str
    bw_gBps: float
    latency_us: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("MeshAxis.name must be non-empty")
        if self.size < 1:
            raise ValueError(f"MeshAxis.size must be >= 1, got {self.size}")
        if self.bw_gBps <= 0.0:
            raise ValueError(f"MeshAxis.bw_gBps must be > 0, got {self.bw_gBps}")
        if self.latency_us < 0.0:
            raise ValueError(f"MeshAxis.latency_us must be >= 0, got {self.latency_us}")


@dataclass(frozen=True)
class DeviceMesh:
    """Hierarchical device mesh bound to a physical ``TopologyGraph``."""

    axes: tuple[MeshAxis, ...]
    topology: TopologyGraph | None
    vram_bytes_per_rank: int
    hbm_bw_gBps: float
    peak_tflops: tuple[tuple[ExecCodomain, float], ...] = (
        (ExecCodomain.MPP_F16, 419.0),
        (ExecCodomain.MPP_I8, 838.0),
        (ExecCodomain.SIMD_GEMV, 105.0),
        (ExecCodomain.ADC_LUT, 185.0),
    )
    hardware_profile: HardwareProfile | None = None
    rank_shares: tuple[float, ...] | None = None
    node_archs: tuple[NodeArch, ...] | None = None
    tight_subgroups: tuple[tuple[Any, ...], ...] = ()

    def __post_init__(self) -> None:
        if self.rank_shares is not None and (
            len(self.rank_shares) != self.world_size
            or any(not math.isfinite(s) or s <= 0 for s in self.rank_shares)
        ):
            raise ValueError("rank_shares requires one positive finite weight per rank")
        if self.node_archs is not None and len(self.node_archs) != self.world_size:
            raise ValueError(
                f"node_archs length ({len(self.node_archs)}) != world_size ({self.world_size})"
            )

    def rank_node_arch(self, rank: int) -> NodeArch:
        """Return the concrete ``NodeArch`` of ``rank`` (heterogeneous-safe)."""
        if self.node_archs is not None:
            return self.node_archs[rank]
        if self.hardware_profile is not None and self.hardware_profile.node_arch is not None:
            return self.hardware_profile.node_arch
        return RTX_5090_NODE if self.hbm_bw_gBps >= 1200.0 else M5_ULTRA_NODE

    def rank_vram_bytes(self, rank: int) -> int:
        if self.node_archs is not None:
            return self.node_archs[rank].total_dram_bytes
        return self.vram_bytes_per_rank

    def rank_bw_gbs(self, rank: int) -> float:
        if self.node_archs is not None:
            return self.node_archs[rank].total_dram_bw_gbs
        return self.hbm_bw_gBps

    @property
    def is_heterogeneous(self) -> bool:
        if self.node_archs is None:
            return False
        return len({n.sku_id for n in self.node_archs}) > 1

    def to_cluster_graph(self) -> ClusterGraph:
        """Lift this ``DeviceMesh`` into a full heterogeneous ``ClusterGraph``."""
        topo = self.topology
        if topo is None:
            ids = tuple(range(self.world_size))
            topo = TopologyGraph(ids, [])
        else:
            ids = topo.nodes
        nodes = tuple((nid, self.rank_node_arch(i)) for i, nid in enumerate(ids))
        return ClusterGraph(nodes, topo)

    def with_updated_links(self, links: tuple[DirectedLink, ...] | list[DirectedLink]) -> DeviceMesh:
        """Re-evaluate mesh against a fresh runtime topology snapshot between calls."""
        topo = self.topology
        ids = topo.nodes if topo is not None else tuple(range(self.world_size))
        new_topo = TopologyGraph(ids, list(links))
        return replace(self, topology=new_topo)

    @classmethod
    def from_cluster_graph(
        cls,
        cluster: ClusterGraph,
        *,
        shares: Mapping[Any, float] | tuple[float, ...] | None = None,
        vram_utilization: float = 0.88,
        domain: str | None = None,
    ) -> DeviceMesh:
        """Construct a heterogeneous ``DeviceMesh`` directly from a ``ClusterGraph``.

        Supports mixed SKUs (e.g. M5 Ultra + M5 Max + M4 Pro on the same mesh)
        and preserves full per-rank ``NodeArch`` capabilities alongside the
        runtime-evaluable asymmetric ``TopologyGraph``.
        """
        ids = cluster.node_ids
        archs = tuple(cluster.node_arch(nid) for nid in ids)
        eff_domain = domain or (
            "inter_node_fabric"
            if any(a.backend == "cuda_sm120" for a in archs)
            else "tb5_rdma"
        )
        # Discover tight clusters if uniform size, otherwise keep full graph axis.
        tight = cluster.discover_tight_subgroups()
        tight_sizes = {len(g) for g in tight}
        axes: list[MeshAxis] = []
        if len(tight) > 1 and len(tight_sizes) == 1 and next(iter(tight_sizes)) > 1:
            g_sz = next(iter(tight_sizes))
            intra_bw = min(
                cluster.induced_subgraph(g).topology.bottleneck_rate_gbs(g)
                for g in tight
            )
            intra_lat = max(cluster.subgroup_diameter_us(g) for g in tight)
            outer_bw = cluster.topology.bottleneck_rate_gbs(ids)
            outer_lat = cluster.subgroup_diameter_us(ids)
            axes.append(MeshAxis("node", len(tight), eff_domain, max(outer_bw, 0.1), outer_lat))
            axes.append(MeshAxis("local", g_sz, "intra_node_pcie" if eff_domain == "inter_node_fabric" else "tb5_rdma", max(intra_bw, 0.1), intra_lat))
        else:
            bw = cluster.topology.bottleneck_rate_gbs(ids)
            lat = cluster.subgroup_diameter_us(ids) + max(a.launch_alpha_us for a in archs)
            axes.append(MeshAxis("node", len(ids), eff_domain, max(bw, 0.1), lat))

        if isinstance(shares, Mapping):
            share_tuple: tuple[float, ...] | None = tuple(float(shares[nid]) for nid in ids)
        elif shares is not None:
            share_tuple = tuple(float(s) for s in shares)
        else:
            # Auto-derive bandwidth-proportional shares on heterogeneous/asymmetric clusters
            # instead of silently throttling every fast node to min(bw).
            per_node_bw = []
            for idx, nid in enumerate(ids):
                out_bw = sum(
                    float(lk.rate_gbs)
                    for lk in cluster.topology.links
                    if lk.src == nid
                )
                eff = min(float(archs[idx].total_dram_bw_gbs), out_bw) if out_bw > 0.0 else float(archs[idx].total_dram_bw_gbs)
                per_node_bw.append(max(eff, 0.1))
            if len(set(round(x, 2) for x in per_node_bw)) > 1:
                tot = sum(per_node_bw)
                share_tuple = tuple(round(x / tot, 6) for x in per_node_bw)
            else:
                share_tuple = None

        min_vram = int(min(a.total_dram_bytes for a in archs) * vram_utilization)
        min_bw = min(a.total_dram_bw_gbs for a in archs)
        min_f16 = min(a.mma_tflops(HwOperand.BF16) or a.alu_f32_tflops for a in archs)
        min_i8 = min(a.mma_tflops(HwOperand.I8) for a in archs)
        min_alu = min(a.alu_f32_tflops for a in archs)
        peaks = [
            (ExecCodomain.MPP_F16, round(min_f16, 2)),
            (ExecCodomain.SIMD_GEMV, round(min_alu, 2)),
        ]
        if min_i8 > 0.0:
            peaks.append((ExecCodomain.MPP_I8, round(min_i8, 2)))
        return cls(
            axes=tuple(axes),
            topology=cluster.topology,
            vram_bytes_per_rank=min_vram,
            hbm_bw_gBps=min_bw,
            peak_tflops=tuple(peaks),
            hardware_profile=HardwareProfile.from_node_arch(archs[0]),
            rank_shares=share_tuple,
            node_archs=archs,
            tight_subgroups=tuple(tuple(g) for g in tight),
        )

    def to_interconnect_fabric(self, fabric_id: str = "mesh_fabric") -> Any:
        """Lower this ``DeviceMesh`` + asymmetric ``TopologyGraph`` into ``InterconnectFabric``.

        Preserves every directed link, parallel multi-rail bandwidth, non-uniform subgroup
        structure, and per-rank hardware shares without collapsing to ``min(bw)``.
        """
        from .tile_monoid_ir import (
            InterconnectFabric,
            InterconnectLink,
            SyncDomain,
            TransferMechanism,
        )

        is_cuda = any(self.rank_node_arch(r).backend == "cuda_sm120" for r in range(self.world_size))
        links: list[InterconnectLink] = []
        if self.topology is not None and self.topology.links:
            all_nodes: list[Any] = list(self.topology.nodes)
            seen_nodes = set(all_nodes)
            for dl in self.topology.links:
                if dl.src not in seen_nodes:
                    all_nodes.append(dl.src)
                    seen_nodes.add(dl.src)
                if dl.dst not in seen_nodes:
                    all_nodes.append(dl.dst)
                    seen_nodes.add(dl.dst)
            node_index = {nid: idx for idx, nid in enumerate(all_nodes)}
            for i, dl in enumerate(self.topology.links):
                u = node_index[dl.src]
                v = node_index[dl.dst]
                bw = max(0.05, float(dl.rate_gbs))
                lat = max(0.1, float(dl.latency_us))
                if is_cuda and bw >= 35.0:
                    transport, mech, sync = "pcie_p2p", TransferMechanism.POSTED_P2P_WRITE, SyncDomain.SYS_RELEASE_ACQUIRE
                    read_bw = bw * 0.40
                elif is_cuda:
                    transport, mech, sync = "mesh0_one_sided_write", TransferMechanism.POSTED_P2P_WRITE, SyncDomain.SYS_RELEASE_ACQUIRE
                    read_bw = bw
                else:
                    transport, mech, sync = "mesh0_one_sided_write", TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT
                    read_bw = bw
                links.append(
                    InterconnectLink(
                        link_id=f"{fabric_id}_e{i}_n{u}_to_n{v}",
                        transport=transport,
                        bandwidth_gbs=bw,
                        latency_us=lat,
                        full_duplex=True,
                        num_virtual_channels=8,
                        src_node=u,
                        dst_node=v,
                        write_bw_gbs=bw,
                        read_bw_gbs=read_bw,
                        preferred_mechanism=mech,
                        sync_domain=sync,
                    )
                )
        shares = tuple(
            (r, float(self.rank_shares[r]) if self.rank_shares is not None else (1.0 / max(1, self.world_size)))
            for r in range(self.world_size)
        )
        return InterconnectFabric(fabric_id, tuple(links), shares)

    @cached_property
    def interconnect_fabric(self) -> Any:
        """Cached ``InterconnectFabric`` view of this mesh (preserves parallel cables + relay switches)."""
        return self.to_interconnect_fabric()

    def _rank_groups(self, axes: Sequence[str]) -> list[list[int]]:
        groups: dict[tuple[int, ...], list[int]] = {}
        fixed = [i for i, ax in enumerate(self.axes) if ax.name not in axes]
        coords = product(*(range(ax.size) for ax in self.axes))
        for rank, coord in enumerate(coords):
            groups.setdefault(tuple(coord[i] for i in fixed), []).append(rank)
        return list(groups.values())

    def max_share_for_axes(self, axes: tuple[str, ...]) -> float:
        """Largest normalized rank share within any participating subgroup."""
        if self.rank_shares is None or not axes:
            return 1.0 / self.group_size(axes)
        groups = (
            [self.rank_shares[r] for r in group] for group in self._rank_groups(axes)
        )
        return max(max(group) / sum(group) for group in groups)

    @cached_property
    def communication_axes(self) -> dict[str, MeshAxis]:
        """Directional bottleneck and hop latency of the slowest axis group."""
        topo = self.topology
        axes = self.axis_map
        if topo is None or self.world_size == 1:
            return axes
        # Shortest propagation latency for each directed pair (Floyd-Warshall).
        delay = {(u, u): 0.0 for u in topo.nodes}
        for link in topo.links:
            pair = (link.src, link.dst)
            delay[pair] = min(delay.get(pair, math.inf), link.latency_us)
        for k, u, v in product(topo.nodes, repeat=3):
            delay[u, v] = min(
                delay.get((u, v), math.inf),
                delay.get((u, k), math.inf) + delay.get((k, v), math.inf),
            )
        for ax in self.axes:
            if ax.size == 1:
                continue
            groups = [
                tuple(topo.nodes[r] for r in group)
                for group in self._rank_groups((ax.name,))
            ]
            # Short physical propagation times exclude endpoint launch latency.
            endpoint = 0.0
            rate = min(topo.bottleneck_rate_gbs(g) for g in groups)
            if ax.domain == "tb5_rdma":
                hop = min((link.latency_us for link in topo.links), default=0)
                endpoint = max(0.0, ax.latency_us - hop)
            else:
                # SM120 axis calibrations include aggregate fabric bandwidth.
                rate = min(ax.bw_gBps, rate)
            axes[ax.name] = replace(
                ax,
                bw_gBps=rate,
                latency_us=endpoint
                + max(delay[u, v] for g in groups for u, v in product(g, repeat=2)),
            )
        return axes

    @classmethod
    def from_topology(
        cls,
        topology: TopologyGraph,
        *,
        hardware_profile: HardwareProfile = M5_ULTRA,
        vram_bytes_per_rank: int = 256 * 1024**3,
        shares: Mapping[Any, float] | Sequence[float] | None = None,
    ) -> DeviceMesh:
        """One Studio per rank, in topology.nodes order."""
        hw = hardware_profile
        axis = MeshAxis(
            "node",
            len(topology.nodes),
            "tb5_rdma",
            topology.bottleneck_rate_gbs(),
            hw.crossing_base_us,
        )
        if isinstance(shares, Mapping):
            shares = tuple(shares[r] for r in topology.nodes)
        return cls(
            (axis,),
            topology,
            vram_bytes_per_rank,
            hw.mem_bw_gbs,
            peak_tflops=((ExecCodomain.MPP_F16, hw.peak_tflops),),
            hardware_profile=hw,
            rank_shares=None if shares is None else tuple(shares),
        )

    @classmethod
    def m5_ultra_cluster(
        cls,
        nodes: int = 2,
        *,
        topology: TopologyGraph | None = None,
        vram_bytes_per_rank: int = 256 * 1024**3,
        shares: Mapping[Any, float] | Sequence[float] | None = None,
        hardware_profile: HardwareProfile = M5_ULTRA,
        link_gbs: float = 29.5,
    ) -> DeviceMesh:
        """Homogeneous Studio ring with 29.5 GB/s links, or an explicit map."""
        if topology is None:
            ranks = tuple(range(nodes))
            peers = {(u, (u + d) % nodes) for u in ranks for d in (-1, 1)}
            topology = TopologyGraph(
                ranks,
                [
                    DirectedLink(u, v, 3, link_gbs, hardware_profile.crossing_base_us)
                    for u, v in sorted(peers)
                    if u != v
                ],
            )
        return cls.from_topology(
            topology,
            vram_bytes_per_rank=vram_bytes_per_rank,
            shares=shares,
            hardware_profile=hardware_profile,
        )

    @property
    def world_size(self) -> int:
        out = 1
        for ax in self.axes:
            out *= ax.size
        return out

    @property
    def axis_map(self) -> dict[str, MeshAxis]:
        return {ax.name: ax for ax in self.axes}

    def axis(self, name: str) -> MeshAxis:
        am = self.axis_map
        if name not in am:
            raise PlacementTypeError(
                f"Unknown mesh axis {name!r}; available: {tuple(am.keys())}"
            )
        return am[name]

    def group_size(self, axis_names: tuple[str, ...]) -> int:
        sz = 1
        for a in axis_names:
            sz *= self.axis(a).size
        return sz

    def peak_tflops_for(self, codomain: ExecCodomain) -> float:
        for cd, tf in self.peak_tflops:
            if cd == codomain:
                return tf
        return self.hardware_profile.peak_tflops if self.hardware_profile else 209.0

    @classmethod
    def rtx5090_cluster(
        cls,
        nodes: int = 2,
        gpus_per_node: int = 2,
        *,
        gpu_memory_utilization: float = 0.88,
        total_vram_gib: float = 31.40,
        pcie_gbs: float = 50.0,
        pcie_latency_us: float = 3.5,
        fabric_gbs: float = 3.04,
        fabric_latency_us: float = 12.0,
    ) -> DeviceMesh:
        """Canonical RTX 5090 cluster mesh (e.g. ws-1 + ws-2 = 2x2 = 4 GPUs)."""
        topo = TopologyGraph.rtx5090_cluster(
            nodes=nodes,
            gpus_per_node=gpus_per_node,
            pcie_gbs=pcie_gbs,
            pcie_latency_us=pcie_latency_us,
            fabric_gbs=fabric_gbs,
            fabric_latency_us=fabric_latency_us,
        )
        axes: list[MeshAxis] = []
        if nodes > 1:
            axes.append(
                MeshAxis(
                    name="node",
                    size=nodes,
                    domain="inter_node_fabric",
                    bw_gBps=fabric_gbs,
                    latency_us=fabric_latency_us,
                )
            )
        if gpus_per_node > 1:
            axes.append(
                MeshAxis(
                    name="gpu",
                    size=gpus_per_node,
                    domain="intra_node_pcie",
                    bw_gBps=pcie_gbs,
                    latency_us=pcie_latency_us,
                )
            )
        if not axes:
            axes.append(
                MeshAxis(
                    name="gpu",
                    size=1,
                    domain="sm_local",
                    bw_gBps=1790.0,
                    latency_us=0.0,
                )
            )
        usable_bytes = int(total_vram_gib * (1024**3) * gpu_memory_utilization)
        world = nodes * gpus_per_node
        return cls(
            axes=tuple(axes),
            topology=topo,
            vram_bytes_per_rank=usable_bytes,
            hbm_bw_gBps=RTX_5090_NODE.total_dram_bw_gbs,
            peak_tflops=(
                (ExecCodomain.MPP_F16, round(RTX_5090_NODE.mma_tflops(HwOperand.BF16), 2)),
                (ExecCodomain.MPP_I8, round(RTX_5090_NODE.mma_tflops(HwOperand.I8), 2)),
                (ExecCodomain.SIMD_GEMV, round(RTX_5090_NODE.alu_f32_tflops, 2)),
            ),
            node_archs=tuple(RTX_5090_NODE for _ in range(world)),
        )


class DimShardKind(str, Enum):
    REPLICATED = "replicated"
    SHARD = "shard"
    EXPERT_SHARD = "expert_shard"
    PAGED_KV_SEQ = "paged_kv_seq"


@dataclass(frozen=True)
class PlacementSpec:
    """Maps tensor dimensions (or symbolic 'expert'/'kv_seq') to mesh axis names."""

    dim_map: tuple[tuple[int | str, tuple[str, ...]], ...] = ()

    @staticmethod
    def replicated() -> PlacementSpec:
        return PlacementSpec(())

    @staticmethod
    def shard(dim: int | str, *axes: str) -> PlacementSpec:
        clean = tuple(a for a in axes if a)
        if not clean:
            return PlacementSpec(())
        return PlacementSpec(((dim, clean),))

    def axes_for(self, dim: int | str) -> tuple[str, ...]:
        for d, ax in self.dim_map:
            if d == dim:
                return ax
        return ()

    def all_sharded_axes(self) -> tuple[str, ...]:
        out: list[str] = []
        for _, ax in self.dim_map:
            out.extend(ax)
        return tuple(out)

    def shard_factor(self, dim: int | str, mesh: DeviceMesh) -> int:
        return mesh.group_size(self.axes_for(dim))

    def total_shard_factor(self, mesh: DeviceMesh) -> int:
        return mesh.group_size(self.all_sharded_axes())


@dataclass(frozen=True)
class ReductionState:
    """Tracks unreduced partial state along one or more mesh axes."""

    alg_class: int = ALG_NONE
    red_op: int = RED_NONE
    pending_axes: tuple[str, ...] = ()

    @staticmethod
    def concrete() -> ReductionState:
        return ReductionState(ALG_NONE, RED_NONE, ())

    @staticmethod
    def partial_sum(*axes: str, red_op: int = RED_SUM_F32) -> ReductionState:
        clean = tuple(a for a in axes if a)
        if not clean:
            return ReductionState.concrete()
        return ReductionState(ALG_C0_COMM, red_op, clean)

    @staticmethod
    def partial_max(*axes: str, red_op: int = RED_MAX_F32) -> ReductionState:
        clean = tuple(a for a in axes if a)
        if not clean:
            return ReductionState.concrete()
        return ReductionState(ALG_C0_COMM, red_op, clean)

    @staticmethod
    def partial_min(*axes: str, red_op: int = RED_MIN_F32) -> ReductionState:
        clean = tuple(a for a in axes if a)
        if not clean:
            return ReductionState.concrete()
        return ReductionState(ALG_C0_COMM, red_op, clean)

    @staticmethod
    def partial_online_softmax(*axes: str) -> ReductionState:
        clean = tuple(a for a in axes if a)
        if not clean:
            return ReductionState.concrete()
        return ReductionState(ALG_C1_LIFTED, RED_ONLINE_SOFTMAX_F32, clean)

    @staticmethod
    def partial_welford(*axes: str) -> ReductionState:
        clean = tuple(a for a in axes if a)
        if not clean:
            return ReductionState.concrete()
        return ReductionState(ALG_C1_LIFTED, RED_WELFORD_F32, clean)

    @staticmethod
    def partial_online_lse(*axes: str) -> ReductionState:
        clean = tuple(a for a in axes if a)
        if not clean:
            return ReductionState.concrete()
        return ReductionState(ALG_C1_LIFTED, RED_ONLINE_LSE_F32, clean)

    @staticmethod
    def partial_gumbel_max(*axes: str) -> ReductionState:
        clean = tuple(a for a in axes if a)
        if not clean:
            return ReductionState.concrete()
        return ReductionState(ALG_C1_LIFTED, RED_GUMBEL_MAX_F32, clean)

    @staticmethod
    def partial_affine_scan(*axes: str) -> ReductionState:
        clean = tuple(a for a in axes if a)
        if not clean:
            return ReductionState.concrete()
        return ReductionState(ALG_C2_INTERVAL, RED_AFFINE_SCAN_F32, clean)

    @property
    def is_partial(self) -> bool:
        return len(self.pending_axes) > 0


@dataclass(frozen=True)
class DistributedTensorType:
    """Full 6-component MeshIR product type for distributed + codec-aware IR."""

    shape: tuple[int | str, ...]
    placement: PlacementSpec = field(default_factory=PlacementSpec.replicated)
    reduction: ReductionState = field(default_factory=ReductionState.concrete)
    storage_codec: str = DEFAULT_STORAGE_CODEC_ID
    ortho_basis: OrthoBasis | None = None
    mem_scope: MemScope = MemScope.LOCAL_HBM
    kv_view: KVViewSpec | None = None

    def __post_init__(self) -> None:
        if self.ortho_basis is None:
            cdef = CODEC_DEFINITIONS.get(self.storage_codec)
            object.__setattr__(
                self,
                "ortho_basis",
                cdef.basis if cdef is not None else RAD_FWHT64_BASIS,
            )

    def validate(self, mesh: DeviceMesh) -> None:
        """Check mesh axes, reduction state and registered codec basis."""
        seen: set[str] = set()
        for dim, axes in self.placement.dim_map:
            for a in axes:
                mesh.axis(a)  # verifies existence
                if a in seen:
                    raise PlacementTypeError(
                        f"Mesh axis {a!r} appears multiple times in PlacementSpec "
                        f"{self.placement} (dim={dim!r})"
                    )
                seen.add(a)
        if bool(self.reduction.pending_axes) != (self.reduction.alg_class != ALG_NONE):
            raise PlacementTypeError(
                f"Inconsistent ReductionState: alg_class={self.reduction.alg_class}, "
                f"pending_axes={self.reduction.pending_axes}"
            )
        for a in self.reduction.pending_axes:
            mesh.axis(a)
            if a in seen:
                raise PlacementTypeError(
                    f"Mesh axis {a!r} cannot be both sharded and pending-partial "
                    f"on the same value ({self.placement}, {self.reduction})"
                )
            seen.add(a)
        if self.storage_codec not in CODEC_DEFINITIONS:
            raise PlacementTypeError(
                f"Unknown storage_codec {self.storage_codec!r} not in CODEC_DEFINITIONS"
            )
        cdef = CODEC_DEFINITIONS[self.storage_codec]
        if cdef.basis != self.ortho_basis:
            raise PlacementTypeError(
                f"storage_codec {self.storage_codec!r} requires ortho_basis "
                f"{cdef.basis}, got {self.ortho_basis}"
            )
        if self.kv_view is not None:
            self.kv_view.validate()


# Backward-compatible module-level alias (canonical ``class TensorType`` lives in ``tile_monoid_ir.py``).
TensorType = DistributedTensorType


class CollectiveKind(str, Enum):
    LOCAL_SLICE = "local_slice"
    ALL_GATHER = "all_gather"
    ALL_REDUCE = "all_reduce"
    REDUCE_SCATTER = "reduce_scatter"
    BROADCAST = "broadcast"
    ALL_TO_ALL = "all_to_all"
    P2P = "p2p"
    AFFINE_SCAN = "affine_scan"
    HIER_SOFTMAX_REDUCE = "hier_softmax_reduce"
    ALL_TO_ALL_DISPATCH = "all_to_all_dispatch"
    ALL_TO_ALL_COMBINE = "all_to_all_combine"
    CODEC_TRANSCODE = "codec_transcode"
    BASIS_TRANSFORM = "basis_transform"


@dataclass(frozen=True)
class ReshardMorphism:
    """Typed collective or local coercion edge bridging two ``TensorType``s."""

    kind: CollectiveKind
    axes: tuple[str, ...] = ()
    dim: int | str | None = None
    alg_class: int = ALG_NONE
    wire_codec: str = DEFAULT_STORAGE_CODEC_ID
    top_k: int = 1  # used for MoE AllToAllDispatch / AllToAllCombine

    token_axes: tuple[str, ...] = ()
    red_op: int = RED_NONE
    scan_direction: str = "forward"   # "forward" | "reverse" (for ALG_C2_INTERVAL)
    scan_gain_mode: str = "scalar"    # "scalar" | "diag" (for ALG_C2_INTERVAL)
    src_rank: int | None = None       # used for P2P
    dst_rank: int | None = None       # used for P2P
    root_rank: int | None = None      # used for BROADCAST <-> rooted ALL_REDUCE

    def wire_ratio(self) -> float:
        cdef = CODEC_DEFINITIONS.get(self.wire_codec)
        if cdef is None:
            raise PlacementTypeError(f"Unknown wire_codec {self.wire_codec!r}")
        return cdef.avg_bpe_payload / 16.0  # relative to BF16 (16 bpe)

    def aux_bytes_per_row(self, row_elems: int) -> int:
        """Exact per-row auxiliary state bytes required on the wire for lifted/interval monoids."""
        if self.red_op == RED_WELFORD_F32:
            return 12
        if self.red_op == RED_GUMBEL_MAX_F32:
            return 12
        if (
            self.red_op in (RED_ONLINE_SOFTMAX_F32, RED_ONLINE_LSE_F32)
            or self.kind == CollectiveKind.HIER_SOFTMAX_REDUCE
        ):
            return 8
        if (
            self.alg_class == ALG_C2_INTERVAL
            or self.red_op == RED_AFFINE_SCAN_F32
            or self.kind == CollectiveKind.AFFINE_SCAN
        ):
            return int(row_elems) * 4 if self.scan_gain_mode == "diag" else 4
        return 0

    def _tile_monoid_kind_and_alg(self) -> tuple[str, int]:
        if self.red_op == RED_WELFORD_F32:
            return "welford", ALG_C1_LIFTED
        if self.red_op == RED_ONLINE_LSE_F32:
            return "online_lse", ALG_C1_LIFTED
        if self.red_op == RED_GUMBEL_MAX_F32:
            return "gumbel_max", ALG_C1_LIFTED
        if (
            self.kind == CollectiveKind.HIER_SOFTMAX_REDUCE
            or self.red_op == RED_ONLINE_SOFTMAX_F32
        ):
            return "online_softmax", ALG_C1_LIFTED
        if (
            self.alg_class == ALG_C2_INTERVAL
            or self.red_op == RED_AFFINE_SCAN_F32
            or self.kind == CollectiveKind.AFFINE_SCAN
        ):
            return "affine_scan", ALG_C2_INTERVAL
        if self.red_op in (RED_MAX_F32, RED_MAX_F16, RED_MAX_BF16):
            return "max", ALG_C0_COMM
        if self.red_op in (RED_MIN_F32, RED_MIN_F16, RED_MIN_BF16):
            return "min", ALG_C0_COMM
        if self.kind in (CollectiveKind.ALL_GATHER, CollectiveKind.BROADCAST, CollectiveKind.P2P):
            return "overwrite", ALG_C0_COMM
        return "add", ALG_C0_COMM

    def estimate_comm_us(
        self,
        mesh: DeviceMesh,
        logical_bytes: float,
        *,
        tensor_shape: Sequence[int] | None = None,
        elem_bytes: float = 2.0,
        dma_caps: DmaDriverCaps | None = None,
    ) -> float:
        """Estimate communication latency in microseconds via ``InterconnectFabric`` max-flow & ``NodeArch``."""
        node_bw_gbs = max(1.0, float(mesh.rank_node_arch(0).total_dram_bw_gbs))
        if self.kind in (
            CollectiveKind.LOCAL_SLICE,
            CollectiveKind.CODEC_TRANSCODE,
            CollectiveKind.BASIS_TRANSFORM,
        ):
            if self.kind == CollectiveKind.LOCAL_SLICE:
                return 0.0
            return 1.0 + (logical_bytes / (node_bw_gbs * 0.78 * 1e3))

        if not self.axes:
            return 0.0

        # Unified InterconnectFabric pricing (exact max-flow + KKT water-filling + switch relays + cut-through)
        if (
            mesh.topology is not None
            and mesh.topology.links
            and self.kind
            in (
                CollectiveKind.ALL_REDUCE,
                CollectiveKind.REDUCE_SCATTER,
                CollectiveKind.ALL_GATHER,
                CollectiveKind.HIER_SOFTMAX_REDUCE,
                CollectiveKind.AFFINE_SCAN,
                CollectiveKind.BROADCAST,
            )
        ):
            from .tile_monoid_ir import (
                Placement as TilePlacement,
                WIRE_CODEC_BF16,
                WIRE_CODEC_HAD6_PK,
                WIRE_CODEC_HAD8,
                pass_decompose_hierarchical_collective,
                pass_schedule_fabric_tile_transfers,
            )

            fab = mesh.interconnect_fabric
            if fab.links:
                groups = list(mesh._rank_groups(self.axes))
                eff_caps = dma_caps if dma_caps is not None else DmaDriverCaps.default_mesh0()
                elem_b = max(1e-6, float(elem_bytes))
                page_elems = max(1, int(eff_caps.page_bytes // elem_b))
                if tensor_shape:
                    shape_dims = tuple(max(1, int(d)) for d in tensor_shape)
                    row_elems = shape_dims[-1]
                    num_rows = max(1, math.prod(shape_dims[:-1])) if len(shape_dims) > 1 else 1
                else:
                    total_elems = max(1, int(round(logical_bytes / elem_b)))
                    row_elems = min(total_elems, page_elems)
                    num_rows = max(1, int(math.ceil(total_elems / max(1, row_elems))))
                monoid_kind, eff_alg = self._tile_monoid_kind_and_alg()
                aux_bpr = self.aux_bytes_per_row(row_elems)
                bcast = self.kind in (
                    CollectiveKind.ALL_REDUCE,
                    CollectiveKind.ALL_GATHER,
                    CollectiveKind.HIER_SOFTMAX_REDUCE,
                    CollectiveKind.AFFINE_SCAN,
                    CollectiveKind.BROADCAST,
                )
                wc_override = (
                    WIRE_CODEC_HAD6_PK
                    if self.wire_codec == "had_int6_pk"
                    else (WIRE_CODEC_HAD8 if self.wire_codec == "had_int8" else (WIRE_CODEC_BF16 if self.wire_codec == "bf16" else None))
                )
                all_group_edges: list[Any] = []
                for g_idx, grp in enumerate(groups):
                    if len(grp) <= 1:
                        continue
                    parts = tuple(TilePlacement(int(r), 0) for r in grp)
                    edges = pass_decompose_hierarchical_collective(
                        f"reshard_{self.kind.value}_g{g_idx}",
                        parts,
                        num_rows=num_rows,
                        row_elems=row_elems,
                        monoid_kind=monoid_kind,
                        alg_class=eff_alg,
                        fabric=fab,
                        aux_bytes_per_row=aux_bpr,
                        broadcast_result=bcast,
                    )
                    if wc_override is not None:
                        edges = tuple(replace(e, wire_codec=wc_override) for e in edges)
                    all_group_edges.extend(edges)
                worst_us = 0.0
                if all_group_edges:
                    # Co-schedule ALL concurrent rank groups on the SAME shared InterconnectFabric
                    # so cross-group link/relay contention yields true Coflow Completion Time (CCT)!
                    sched = pass_schedule_fabric_tile_transfers(all_group_edges, fab)
                    worst_us = float(sched.est_makespan_us)
                if worst_us > 0.0:
                    codec_us = 0.0 if self.wire_codec == "bf16" else (1.5 + logical_bytes / (node_bw_gbs * 0.78 * 1e3))
                    return worst_us + codec_us

        ordered_axes = sorted(
            (mesh.communication_axes[a] for a in self.axes), key=lambda ax: -ax.bw_gBps
        )
        rho = self.wire_ratio()
        total_us = 0.0
        group_size = mesh.group_size(self.axes)
        inner_size = 1
        for ax in ordered_axes:
            p = ax.size
            if p <= 1:
                continue
            frac = (p - 1) / p
            if self.kind in (CollectiveKind.ALL_REDUCE, CollectiveKind.AFFINE_SCAN):
                rounds = 1 if p == 2 else 2 * math.ceil(math.log2(p))
                wire_b = logical_bytes * rho * (1.0 if p == 2 else 2.0 * frac)
                codec_us = (
                    0.0 if self.wire_codec == "bf16" else (1.5 + logical_bytes / (node_bw_gbs * 0.78 * 1e3))
                )
                total_us += ax.latency_us * rounds + wire_b / (ax.bw_gBps * 1e3) + codec_us
            elif self.kind in (
                CollectiveKind.REDUCE_SCATTER,
                CollectiveKind.ALL_GATHER,
                CollectiveKind.BROADCAST,
            ):
                rounds = max(1, math.ceil(math.log2(p)))
                wire_b = logical_bytes * rho * frac
                total_us += ax.latency_us * rounds + wire_b / (ax.bw_gBps * 1e3)
            elif self.kind == CollectiveKind.P2P:
                wire_b = logical_bytes * rho
                total_us += ax.latency_us + wire_b / (ax.bw_gBps * 1e3)
            elif self.kind == CollectiveKind.ALL_TO_ALL:
                wire_b = logical_bytes * rho * frac
                total_us += ax.latency_us + wire_b / (ax.bw_gBps * 1e3)
            elif self.kind == CollectiveKind.HIER_SOFTMAX_REDUCE:
                rounds = max(1, math.ceil(math.log2(p)))
                wire_b = logical_bytes * (rho + 0.015) * frac
                codec_us = (
                    0.0
                    if self.wire_codec == "bf16"
                    else (2.0 + logical_bytes * frac / (node_bw_gbs * 0.78 * 1e3))
                )
                total_us += (ax.latency_us + 1.5) * rounds + wire_b / (ax.bw_gBps * 1e3) + codec_us
            elif self.kind in (
                CollectiveKind.ALL_TO_ALL_DISPATCH,
                CollectiveKind.ALL_TO_ALL_COMBINE,
            ):
                peers = min(self.top_k, group_size - 1)
                axis_peers = peers * inner_size * (p - 1) / (group_size - 1)
                wire_b = logical_bytes * rho * axis_peers
                codec_us = (
                    0.0
                    if self.wire_codec in ("bf16", "nvfp4_wire_v1")
                    else (2.0 + logical_bytes * axis_peers / (node_bw_gbs * 0.78 * 1e3))
                )
                total_us += (ax.latency_us * 1.2) + wire_b / (ax.bw_gBps * 1e3) + codec_us
            else:
                raise PlacementTypeError(f"Unsupported CollectiveKind {self.kind}")
            inner_size *= p
        return total_us


def derive_reshard_path(
    src: TensorType,
    dst: TensorType,
    mesh: DeviceMesh,
    *,
    wire_codec: str = DEFAULT_STORAGE_CODEC_ID,
    top_k: int = 8,
) -> tuple[ReshardMorphism, ...]:
    """Derive the minimal legal typed resharding path from ``src`` to ``dst``.

    Fail-closed: raises ``PlacementTypeError`` on illegal transitions.
    """
    src.validate(mesh)
    dst.validate(mesh)
    if src.shape != dst.shape:
        raise PlacementTypeError(f"Resharding changes shape {src.shape} -> {dst.shape}")
    if src.mem_scope != dst.mem_scope:
        raise PlacementTypeError("Resharding cannot change mem_scope")
    if src.storage_codec != dst.storage_codec or src.ortho_basis != dst.ortho_basis:
        raise PlacementTypeError("Changing codec or ortho_basis needs an explicit cast")
    if src.kv_view != dst.kv_view:
        raise PlacementTypeError("Resharding cannot change the logical KV view")
    path: list[ReshardMorphism] = []

    # 1. Handle reduction discharge if src has pending partial axes not preserved by
    # dst.
    src_p = set(src.reduction.pending_axes)
    dst_p = set(dst.reduction.pending_axes)
    if dst_p - src_p:
        raise PlacementTypeError(
            f"Resharding cannot fabricate new pending partial axes {dst_p - src_p}"
        )
    if dst_p and (
        src.reduction.red_op != dst.reduction.red_op
        or src.reduction.alg_class != dst.reduction.alg_class
    ):
        raise PlacementTypeError(
            "Retained partial axes require the same red_op and algebra"
        )
    to_reduce = tuple(a for a in src.reduction.pending_axes if a not in dst_p)
    reduced_into_shard_axes: set[str] = set()
    if to_reduce:
        if src.reduction.alg_class == ALG_C0_COMM:
            # Check if dst shards some dim along these exact axes -> 1-phase
            # ReduceScatter!
            rs_dim = None
            for dim, d_axes in dst.placement.dim_map:
                if (
                    dim != "expert"
                    and d_axes == src.placement.axes_for(dim) + to_reduce
                ):
                    rs_dim = dim
                    break
            if rs_dim is not None:
                path.append(
                    ReshardMorphism(
                        CollectiveKind.REDUCE_SCATTER,
                        axes=to_reduce,
                        dim=rs_dim,
                        alg_class=ALG_C0_COMM,
                        red_op=src.reduction.red_op,
                        wire_codec=wire_codec,
                    )
                )
                reduced_into_shard_axes.update(to_reduce)
            else:
                path.append(
                    ReshardMorphism(
                        CollectiveKind.ALL_REDUCE,
                        axes=to_reduce,
                        alg_class=ALG_C0_COMM,
                        red_op=src.reduction.red_op,
                        wire_codec=wire_codec,
                    )
                )
        elif src.reduction.alg_class == ALG_C1_LIFTED:
            c1_kind = (
                CollectiveKind.HIER_SOFTMAX_REDUCE
                if src.reduction.red_op == RED_ONLINE_SOFTMAX_F32
                else CollectiveKind.ALL_REDUCE
            )
            path.append(
                ReshardMorphism(
                    c1_kind,
                    axes=to_reduce,
                    alg_class=ALG_C1_LIFTED,
                    red_op=src.reduction.red_op,
                    wire_codec="bf16",
                )
            )
        elif src.reduction.alg_class == ALG_C2_INTERVAL:
            path.append(
                ReshardMorphism(
                    CollectiveKind.ALL_REDUCE,
                    axes=to_reduce,
                    alg_class=ALG_C2_INTERVAL,
                    red_op=src.reduction.red_op,
                    wire_codec="bf16",
                )
            )
        else:
            raise PlacementTypeError(
                f"Cannot discharge {to_reduce} with algebra {src.reduction.alg_class}"
            )

    # 2. Handle placement transitions (dim sharding / expert routing).
    src_dims = dict(src.placement.dim_map)
    dst_dims = dict(dst.placement.dim_map)

    src_exp = src_dims.pop("expert", ())
    dst_exp = dst_dims.pop("expert", ())
    if src_exp and dst_exp and src_exp != dst_exp:
        raise PlacementTypeError("Changing expert groups requires an explicit reroute")
    # A dispatch consumes batch shards on its own EP axes. Combine returns
    # those tokens to their original owners. Other batch axes are independent.
    if src_exp and not dst_exp:
        token_axes = tuple(a for a in dst_dims.get(0, ()) if a in src_exp)
        path.append(
            ReshardMorphism(
                CollectiveKind.ALL_TO_ALL_COMBINE,
                src_exp,
                "expert",
                wire_codec=wire_codec,
                top_k=top_k,
                token_axes=token_axes,
            )
        )
    slices = []
    for dim in dict.fromkeys((*src_dims, *dst_dims)):
        sa = src_dims.get(dim, ())
        da = dst_dims.get(dim, ())
        # Keep the common outer partition. An inner shard cannot remain in
        # place when an outer shard is removed or the axis order changes.
        prefix = 0
        while prefix < min(len(sa), len(da)) and sa[prefix] == da[prefix]:
            prefix += 1
        gather = tuple(a for a in sa[prefix:] if dim != 0 or a not in dst_exp)
        if gather:
            path.append(
                ReshardMorphism(
                    CollectiveKind.ALL_GATHER, gather, dim, wire_codec=wire_codec
                )
            )
        shard = tuple(
            a
            for a in da[prefix:]
            if a not in reduced_into_shard_axes and (dim != 0 or a not in src_exp)
        )
        if shard:
            slices.append(ReshardMorphism(CollectiveKind.LOCAL_SLICE, shard, dim))
    path.extend(slices)
    if dst_exp and not src_exp:
        token_axes = tuple(a for a in src_dims.get(0, ()) if a in dst_exp)
        path.append(
            ReshardMorphism(
                CollectiveKind.ALL_TO_ALL_DISPATCH,
                dst_exp,
                "expert",
                wire_codec=wire_codec,
                top_k=top_k,
                token_axes=token_axes,
            )
        )
    return tuple(path)


class OpAlgebraicKind(str, Enum):
    CONTRACTION = "contraction"
    RANK_ZERO_INJECT = "rank_zero_inject"
    RESIDUAL_ADD = "residual_add"
    ROW_LOCAL_NONLINEAR = "row_local_nonlinear"
    ROW_REDUCE_NONLINEAR = "row_reduce_nonlinear"
    PAGED_ATTENTION = "paged_attention"
    ATTENTION_BLOCK = "attention_block"  # Q/K/V, SDPA, row-parallel O
    MOE_BLOCK = "moe_block"
    KV_STORE_SEAL = "kv_store_seal"


@dataclass(frozen=True)
class TypedIRNode:
    """Coarse layer-graph operator carrying explicit input/output ``TensorType``s."""

    name: str
    op_kind: OpAlgebraicKind
    inputs: tuple[str, ...]
    output: str
    in_types: tuple[TensorType, ...]
    out_type: TensorType
    allow_partial_input: bool = False
    wire_codec: str = DEFAULT_STORAGE_CODEC_ID
    top_k: int = 8
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TypedLayerGraph:
    """Typed graph of one canonical stratum."""

    name: str
    input_types: dict[str, TensorType]
    nodes: tuple[TypedIRNode, ...]
    outputs: tuple[str, ...] = ()


def type_check_graph(
    graph: TypedLayerGraph, mesh: DeviceMesh
) -> dict[tuple[str, str], tuple[ReshardMorphism, ...]]:
    """Type-check the graph and return the resharding path for each edge."""
    env: dict[str, TensorType] = {}
    for vname, vtype in graph.input_types.items():
        vtype.validate(mesh)
        env[vname] = vtype

    edge_morphisms: dict[tuple[str, str], tuple[ReshardMorphism, ...]] = {}
    for node in graph.nodes:
        if len(node.inputs) != len(node.in_types):
            raise PlacementTypeError(
                f"Node {node.name!r}: len(inputs)={len(node.inputs)} != "
                f"len(in_types)={len(node.in_types)}"
            )
        node.out_type.validate(mesh)

        if node.op_kind == OpAlgebraicKind.RANK_ZERO_INJECT:
            red = node.out_type.reduction
            if (
                not red.is_partial
                or not is_linear_coalescable_sum(red.red_op)
                or red.alg_class != ALG_C0_COMM
                or node.attrs.get("axes") != red.pending_axes
                or node.in_types
                != (replace(node.out_type, reduction=ReductionState.concrete()),)
            ):
                raise PlacementTypeError(
                    "Rank-zero injection requires a replicated linear-coalescable C0 SUM operand"
                )

        # Enforce algebraic contract on non-linear operators!
        if node.op_kind in (
            OpAlgebraicKind.ROW_LOCAL_NONLINEAR,
            OpAlgebraicKind.ROW_REDUCE_NONLINEAR,
        ):
            for req_t in node.in_types:
                if req_t.reduction.is_partial and (
                    node.op_kind == OpAlgebraicKind.ROW_REDUCE_NONLINEAR
                    or not node.allow_partial_input
                ):
                    raise PlacementTypeError(
                        f"Node {node.name!r} ({node.op_kind.value}) cannot consume "
                        f"unreduced Partial input {req_t.reduction}"
                    )
            if node.op_kind == OpAlgebraicKind.ROW_REDUCE_NONLINEAR:
                # Last dim (-1) is reduced by RMSNorm/Softmax and cannot be sharded!
                for req_t in node.in_types:
                    last_dim = len(req_t.shape) - 1
                    if req_t.placement.axes_for(last_dim) or req_t.placement.axes_for(
                        -1
                    ):
                        raise PlacementTypeError(
                            f"Node {node.name!r} ({node.op_kind.value}) cannot shard "
                            f"reduced hidden dim {last_dim} in {req_t.placement}"
                        )

        for idx, (inp_name, req_t) in enumerate(zip(node.inputs, node.in_types)):
            if inp_name not in env:
                raise PlacementTypeError(
                    f"Node {node.name!r} references undefined value {inp_name!r}"
                )
            prod_t = env[inp_name]
            req_t.validate(mesh)
            morphs = derive_reshard_path(
                prod_t,
                req_t,
                mesh,
                wire_codec=node.wire_codec,
                top_k=node.top_k,
            )
            edge_morphisms[(inp_name, f"{node.name}:in{idx}")] = morphs

        env[node.output] = node.out_type

    return edge_morphisms


# ---------------------------------------------------------------------------
# First-Class Collective & Monoid Adjoint Functor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CollectivePlan:
    """Ordered sequence of typed collective morphisms (forward or adjoint)."""

    name: str
    ops: tuple[ReshardMorphism, ...]
    metadata: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class AdjointCollectiveDecomposition:
    """Multi-op VJP decomposition for non-linear lifted collectives (e.g. C1 online softmax).

    Forward ``C1_ONLINE_SOFTMAX`` decomposes in reverse mode into:
      - ``ALL_REDUCE(C0_SUM)`` on ``dQ``
      - reverse ``REDUCE_SCATTER(C0_SUM)`` on ``dK, dV``
    """

    forward_op: ReshardMorphism
    ops: tuple[ReshardMorphism, ...]
    grad_roles: tuple[str, ...] = ("dQ", "dK_dV")

    def to_plan(self, name: str = "adjoint_decomposition") -> CollectivePlan:
        return CollectivePlan(
            name=name,
            ops=self.ops,
            metadata=(
                ("forward_op", self.forward_op),
                ("grad_roles", self.grad_roles),
            ),
        )


def adjoint_collective_op(
    op: ReshardMorphism,
) -> ReshardMorphism | AdjointCollectiveDecomposition:
    """Exact algebraic VJP / linear-adjoint functor on a single ``ReshardMorphism``.

    Adjoint dualities:
      - ``ALL_GATHER <-> REDUCE_SCATTER(C0_SUM)``
      - ``BROADCAST(root) <-> ALL_REDUCE(C0_SUM, root)``
      - ``ALL_REDUCE(C0_SUM) <-> ALL_REDUCE(C0_SUM)`` (self-adjoint)
      - ``ALL_TO_ALL <-> ALL_TO_ALL`` and ``ALL_TO_ALL_DISPATCH <-> ALL_TO_ALL_COMBINE``
      - ``P2P(src -> dst) <-> P2P(dst -> src)``
      - ``C1_ONLINE_SOFTMAX`` -> ``ALL_REDUCE(C0_SUM)`` on ``dQ`` + ``REDUCE_SCATTER(C0_SUM)`` on ``dK, dV``
      - ``C2_AFFINE_SCAN`` forward <-> reverse-time adjoint (preserving scalar vs diagonal gain)
      - ``BASIS_TRANSFORM`` -> ``BASIS_TRANSFORM`` (self-adjoint involution ``H^T = H = H^{-1}``)
    """
    kind = op.kind

    # C2 non-commutative associative affine scan: forward <-> reverse-time adjoint
    if (
        kind == CollectiveKind.AFFINE_SCAN
        or op.alg_class == ALG_C2_INTERVAL
        or op.red_op == RED_AFFINE_SCAN_F32
    ):
        flipped_dir = "reverse" if op.scan_direction == "forward" else "forward"
        return replace(
            op,
            alg_class=ALG_C2_INTERVAL,
            red_op=op.red_op if op.red_op != RED_NONE else RED_AFFINE_SCAN_F32,
            scan_direction=flipped_dir,
            scan_gain_mode=op.scan_gain_mode,
        )

    # C1 lifted online softmax: VJP decomposes into C0 sum AllReduce(dQ) + ReduceScatter(dK, dV)
    if (
        kind == CollectiveKind.HIER_SOFTMAX_REDUCE
        or op.red_op == RED_ONLINE_SOFTMAX_F32
    ):
        dq_op = ReshardMorphism(
            kind=CollectiveKind.ALL_REDUCE,
            axes=op.axes,
            dim=op.dim,
            alg_class=ALG_C0_COMM,
            wire_codec=op.wire_codec,
            red_op=RED_SUM_F32,
        )
        dkv_op = ReshardMorphism(
            kind=CollectiveKind.REDUCE_SCATTER,
            axes=op.axes,
            dim=op.dim,
            alg_class=ALG_C0_COMM,
            wire_codec=op.wire_codec,
            red_op=RED_SUM_F32,
        )
        return AdjointCollectiveDecomposition(
            forward_op=op,
            ops=(dq_op, dkv_op),
            grad_roles=("dQ", "dK_dV"),
        )

    if kind == CollectiveKind.ALL_GATHER:
        eff_op = op.red_op if is_linear_coalescable_sum(op.red_op) else RED_SUM_F32
        return replace(
            op,
            kind=CollectiveKind.REDUCE_SCATTER,
            alg_class=ALG_C0_COMM,
            red_op=eff_op,
        )

    if kind == CollectiveKind.REDUCE_SCATTER:
        if op.red_op != RED_NONE and not is_linear_coalescable_sum(op.red_op):
            raise PlacementTypeError(
                f"Cannot form linear adjoint of non-sum REDUCE_SCATTER red_op={op.red_op:#x}"
            )
        return replace(
            op,
            kind=CollectiveKind.ALL_GATHER,
            alg_class=ALG_NONE,
            red_op=RED_NONE,
        )

    if kind == CollectiveKind.BROADCAST:
        eff_root = 0 if op.root_rank is None else op.root_rank
        return replace(
            op,
            kind=CollectiveKind.ALL_REDUCE,
            alg_class=ALG_C0_COMM,
            red_op=RED_SUM_F32,
            root_rank=eff_root,
        )

    if kind == CollectiveKind.ALL_REDUCE:
        if op.root_rank is not None:
            return replace(
                op,
                kind=CollectiveKind.BROADCAST,
                alg_class=ALG_NONE,
                red_op=RED_NONE,
                root_rank=op.root_rank,
            )
        if op.red_op != RED_NONE and not is_linear_coalescable_sum(op.red_op):
            raise PlacementTypeError(
                f"Cannot form linear self-adjoint of non-sum ALL_REDUCE red_op={op.red_op:#x}"
            )
        return replace(
            op,
            kind=CollectiveKind.ALL_REDUCE,
            alg_class=ALG_C0_COMM,
            red_op=op.red_op if op.red_op != RED_NONE else RED_SUM_F32,
        )

    if kind == CollectiveKind.ALL_TO_ALL:
        return op

    if kind == CollectiveKind.ALL_TO_ALL_DISPATCH:
        return replace(op, kind=CollectiveKind.ALL_TO_ALL_COMBINE)

    if kind == CollectiveKind.ALL_TO_ALL_COMBINE:
        return replace(op, kind=CollectiveKind.ALL_TO_ALL_DISPATCH)

    if kind == CollectiveKind.P2P:
        return replace(op, src_rank=op.dst_rank, dst_rank=op.src_rank)

    if kind in (CollectiveKind.BASIS_TRANSFORM, CollectiveKind.CODEC_TRANSCODE):
        return op

    if kind == CollectiveKind.LOCAL_SLICE:
        return replace(op, kind=CollectiveKind.ALL_GATHER, alg_class=ALG_NONE, red_op=RED_NONE)

    raise PlacementTypeError(f"Unsupported CollectiveKind for adjoint: {kind}")


def adjoint_collective_plan(
    plan: CollectivePlan | Sequence[ReshardMorphism],
) -> CollectivePlan:
    """Apply the contravariant adjoint functor to a ``CollectivePlan`` (or op sequence).

    Reverses operation order ``(F_k o ... o F_1)^* = F_1^* o ... o F_k^*`` and maps each
    collective through ``adjoint_collective_op``. Guarantees ``adjoint(adjoint(p)) == p``
    for all involutive plans (linear collectives + C2 affine scans).
    """
    if isinstance(plan, CollectivePlan):
        name = plan.name
        ops = plan.ops
        base_meta = list(plan.metadata)
    else:
        name = "collective_plan"
        ops = tuple(plan)
        base_meta = []

    adj_ops: list[ReshardMorphism] = []
    decomps: list[AdjointCollectiveDecomposition] = []
    for op in reversed(ops):
        res = adjoint_collective_op(op)
        if isinstance(res, AdjointCollectiveDecomposition):
            adj_ops.extend(res.ops)
            decomps.append(res)
        else:
            adj_ops.append(res)

    if decomps:
        base_meta.append(("decompositions", tuple(decomps)))
    return CollectivePlan(name=name, ops=tuple(adj_ops), metadata=tuple(base_meta))
