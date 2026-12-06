# SPDX-License-Identifier: Apache-2.0
"""Distributed Tensor Types, DeviceMesh, Resharding Lattice & Collective Adjoint Functor."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import cached_property
from itertools import product
from typing import Any

from . import algebra as alg
from .codec_algebra import (
    IDENTITY_BASIS, RAD_FWHT64_BASIS, CodecExpr, KVViewSpec, MemScope, NoFeasiblePlanError,
    OrthoBasis, codec_expr_to_wire_codec_name, effective_bpe, infer_wire_codec_expr,
)
from .hardware_model import ClusterGraph, DmaDriverCaps, HwOperand, M5_ULTRA_NODE, NodeArch, RTX_5090_NODE
from .topology import DirectedLink, TopologyGraph

DEFAULT_STORAGE_CODEC_ID: str = "had4"


def _resolve_codec_expr(codec: str | CodecExpr) -> CodecExpr:
    if isinstance(codec, CodecExpr):
        return codec
    low = str(codec).strip().lower()
    return infer_wire_codec_expr(codec, -1.0, "fwht64" if ("had" in low or "lut" in low) else "id")


def _codec_expr_basis(expr: CodecExpr) -> OrthoBasis:
    unw = expr.unwrap_transforms()
    return unw.ortho_bases[0] if unw.ortho_bases else IDENTITY_BASIS


class PlacementTypeError(NoFeasiblePlanError):
    pass


@dataclass(frozen=True)
class MeshAxis:
    name: str
    size: int
    domain: str
    bw_gBps: float
    latency_us: float

    def __post_init__(self) -> None:
        if not self.name or self.size < 1 or self.bw_gBps <= 0.0 or self.latency_us < 0.0:
            raise ValueError(f"Invalid MeshAxis {self.name!r}")


@dataclass(frozen=True)
class DeviceMesh:
    axes: tuple[MeshAxis, ...]
    topology: TopologyGraph | None
    vram_bytes_per_rank: int
    hbm_bw_gBps: float
    peak_tflops: tuple[tuple[HwOperand, float], ...] = ((HwOperand.BF16, 419.0), (HwOperand.I8, 838.0), (HwOperand.F32, 105.0), (HwOperand.FP4, 838.0))
    hardware_profile: NodeArch | None = None
    rank_shares: tuple[float, ...] | None = None
    node_archs: tuple[NodeArch, ...] | None = None
    tight_subgroups: tuple[tuple[Any, ...], ...] = ()

    def __post_init__(self) -> None:
        if self.rank_shares is not None and (len(self.rank_shares) != self.world_size or any(not math.isfinite(s) or s <= 0 for s in self.rank_shares)):
            raise ValueError("Invalid rank_shares")
        if self.node_archs is not None and len(self.node_archs) != self.world_size:
            raise ValueError("node_archs length != world_size")

    world_size = property(lambda self: math.prod(a.size for a in self.axes) if self.axes else 1)
    axis_map = property(lambda self: {a.name: a for a in self.axes})
    is_heterogeneous = property(lambda self: self.node_archs is not None and len({n.sku_id for n in self.node_archs}) > 1)

    def axis(self, name: str) -> MeshAxis:
        if name not in (am := self.axis_map):
            raise PlacementTypeError(f"Unknown mesh axis {name!r}")
        return am[name]

    def group_size(self, axis_names: tuple[str, ...]) -> int:
        return math.prod(self.axis(a).size for a in axis_names) if axis_names else 1

    def rank_node_arch(self, rank: int) -> NodeArch:
        if self.node_archs is not None:
            return self.node_archs[rank]
        if self.hardware_profile is not None:
            return self.hardware_profile
        return RTX_5090_NODE if self.hbm_bw_gBps >= 1200.0 else M5_ULTRA_NODE

    def rank_vram_bytes(self, rank: int) -> int:
        return self.node_archs[rank].total_dram_bytes if self.node_archs is not None else self.vram_bytes_per_rank

    def rank_bw_gbs(self, rank: int) -> float:
        return self.node_archs[rank].total_dram_bw_gbs if self.node_archs is not None else self.hbm_bw_gBps

    def peak_tflops_for(self, operand: HwOperand) -> float:
        default_tf = float(self.hardware_profile.mma_tflops(HwOperand.BF16) or self.hardware_profile.alu_f32_tflops) if self.hardware_profile is not None else 209.0
        return next((tf for op, tf in self.peak_tflops if op == operand), default_tf)

    def to_cluster_graph(self) -> ClusterGraph:
        topo = self.topology or TopologyGraph(tuple(range(self.world_size)), [])
        return ClusterGraph(tuple((nid, self.rank_node_arch(i)) for i, nid in enumerate(topo.nodes)), topo)

    def with_updated_links(self, links: tuple[DirectedLink, ...] | list[DirectedLink]) -> DeviceMesh:
        return replace(self, topology=TopologyGraph(self.topology.nodes if self.topology else tuple(range(self.world_size)), list(links)))

    def _rank_groups(self, axes: Sequence[str]) -> list[list[int]]:
        groups: dict[tuple[int, ...], list[int]] = {}
        fixed = [i for i, a in enumerate(self.axes) if a.name not in axes]
        for r, c in enumerate(product(*(range(a.size) for a in self.axes))):
            groups.setdefault(tuple(c[i] for i in fixed), []).append(r)
        return list(groups.values())

    def max_share_for_axes(self, axes: tuple[str, ...]) -> float:
        if self.rank_shares is None or not axes:
            return 1.0 / self.group_size(axes)
        return max(max(g) / sum(g) for g in ([self.rank_shares[r] for r in grp] for grp in self._rank_groups(axes)))

    @cached_property
    def communication_axes(self) -> dict[str, MeshAxis]:
        topo, axes = self.topology, self.axis_map
        if topo is None or self.world_size == 1:
            return axes
        delay: dict[tuple[Any, Any], float] = {(u, u): 0.0 for u in topo.nodes}
        for lk in topo.links:
            delay[(lk.src, lk.dst)] = min(delay.get((lk.src, lk.dst), math.inf), lk.latency_us)
        for k, u, v in product(topo.nodes, repeat=3):
            delay[u, v] = min(delay.get((u, v), math.inf), delay.get((u, k), math.inf) + delay.get((k, v), math.inf))
        hop = min((lk.latency_us for lk in topo.links), default=0.0)
        for ax in self.axes:
            if ax.size > 1:
                grps = [tuple(topo.nodes[r] for r in g) for g in self._rank_groups((ax.name,))]
                rate = min(topo.bottleneck_rate_gbs(g) for g in grps)
                ep = max(0.0, ax.latency_us - hop) if ax.domain == "tb5_rdma" else 0.0
                axes[ax.name] = replace(ax, bw_gBps=rate if ax.domain == "tb5_rdma" else min(ax.bw_gBps, rate), latency_us=ep + max(delay[u, v] for g in grps for u, v in product(g, repeat=2)))
        return axes

    def to_interconnect_fabric(self, fabric_id: str = "mesh_fabric") -> Any:
        from .tile_monoid_ir import InterconnectFabric, InterconnectLink, SyncDomain, TransferMechanism

        is_cuda = any(self.rank_node_arch(r).backend == "cuda_sm120" for r in range(self.world_size))
        links = []
        if self.topology and self.topology.links:
            nidx = {nid: i for i, nid in enumerate(dict.fromkeys([*self.topology.nodes, *(n for dl in self.topology.links for n in (dl.src, dl.dst))]))}
            for i, dl in enumerate(self.topology.links):
                u, v, bw, lat = nidx[dl.src], nidx[dl.dst], max(0.05, float(dl.rate_gbs)), max(0.1, float(dl.latency_us))
                tr, mech, sync, rbw = ("pcie_p2p", TransferMechanism.POSTED_P2P_WRITE, SyncDomain.SYS_RELEASE_ACQUIRE, bw * 0.40) if (is_cuda and bw >= 35.0) else (("mesh0_one_sided_write", TransferMechanism.POSTED_P2P_WRITE, SyncDomain.SYS_RELEASE_ACQUIRE, bw) if is_cuda else ("mesh0_one_sided_write", TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT, bw))
                links.append(InterconnectLink(f"{fabric_id}_e{i}_n{u}_to_n{v}", tr, bw, lat, True, 8, src_node=u, dst_node=v, write_bw_gbs=bw, read_bw_gbs=rbw, preferred_mechanism=mech, sync_domain=sync))
        return InterconnectFabric(fabric_id, tuple(links), tuple((r, float(self.rank_shares[r]) if self.rank_shares else 1.0 / max(1, self.world_size)) for r in range(self.world_size)))

    @cached_property
    def interconnect_fabric(self) -> Any:
        return self.to_interconnect_fabric()

    @classmethod
    def from_cluster_graph(cls, cluster: ClusterGraph, *, shares: Mapping[Any, float] | tuple[float, ...] | None = None, vram_utilization: float = 0.88, domain: str | None = None) -> DeviceMesh:
        ids, tight = cluster.node_ids, cluster.discover_tight_subgroups()
        archs = tuple(cluster.node_arch(n) for n in ids)
        dom = domain or ("inter_node_fabric" if any(a.backend == "cuda_sm120" for a in archs) else "tb5_rdma")
        ts = {len(g) for g in tight}
        axes = (MeshAxis("node", len(tight), dom, max(cluster.topology.bottleneck_rate_gbs(ids), 0.1), cluster.subgroup_diameter_us(ids)), MeshAxis("local", next(iter(ts)), "intra_node_pcie" if dom == "inter_node_fabric" else "tb5_rdma", max(min(cluster.induced_subgraph(g).topology.bottleneck_rate_gbs(g) for g in tight), 0.1), max(cluster.subgroup_diameter_us(g) for g in tight))) if (len(tight) > 1 and len(ts) == 1 and next(iter(ts)) > 1) else (MeshAxis("node", len(ids), dom, max(cluster.topology.bottleneck_rate_gbs(ids), 0.1), cluster.subgroup_diameter_us(ids) + max(a.launch_alpha_us for a in archs)),)
        if isinstance(shares, Mapping):
            st: tuple[float, ...] | None = tuple(float(shares[n]) for n in ids)
        elif shares is not None:
            st = tuple(float(s) for s in shares)
        else:
            pbw = [max(min(float(archs[i].total_dram_bw_gbs), sum(float(l.rate_gbs) for l in cluster.topology.links if l.src == n)) if any(l.src == n for l in cluster.topology.links) else float(archs[i].total_dram_bw_gbs), 0.1) for i, n in enumerate(ids)]
            st = tuple(round(x / sum(pbw), 6) for x in pbw) if len({round(x, 2) for x in pbw}) > 1 else None
        mi8 = min(a.mma_tflops(HwOperand.I8) for a in archs)
        mfp4 = min(a.mma_tflops(HwOperand.FP4) for a in archs)
        pks: list[tuple[HwOperand, float]] = [
            (HwOperand.BF16, round(min(a.mma_tflops(HwOperand.BF16) or a.alu_f32_tflops for a in archs), 2)),
            (HwOperand.F32, round(min(a.alu_f32_tflops for a in archs), 2)),
        ]
        if mi8 > 0.0:
            pks.append((HwOperand.I8, round(mi8, 2)))
        if mfp4 > 0.0:
            pks.append((HwOperand.FP4, round(mfp4, 2)))
        return cls(axes, cluster.topology, int(min(a.total_dram_bytes for a in archs) * vram_utilization), min(a.total_dram_bw_gbs for a in archs), tuple(pks), archs[0], st, archs, tuple(tuple(g) for g in tight))

    @classmethod
    def from_topology(cls, topology: TopologyGraph, *, hardware_profile: NodeArch = M5_ULTRA_NODE, vram_bytes_per_rank: int = 256 * 1024**3, shares: Mapping[Any, float] | Sequence[float] | None = None) -> DeviceMesh:
        hw = hardware_profile
        sh = tuple(shares[r] for r in topology.nodes) if isinstance(shares, Mapping) else (None if shares is None else tuple(shares))
        peak = float(hw.mma_tflops(HwOperand.BF16) or hw.alu_f32_tflops)
        return cls((MeshAxis("node", len(topology.nodes), "tb5_rdma", topology.bottleneck_rate_gbs(), 4.5),), topology, vram_bytes_per_rank, hw.total_dram_bw_gbs, ((HwOperand.BF16, peak),), hw, sh)

    @classmethod
    def m5_ultra_cluster(cls, nodes: int = 2, *, topology: TopologyGraph | None = None, vram_bytes_per_rank: int = 256 * 1024**3, shares: Mapping[Any, float] | Sequence[float] | None = None, hardware_profile: NodeArch = M5_ULTRA_NODE, link_gbs: float = 29.5) -> DeviceMesh:
        if topology is None:
            ranks = tuple(range(nodes))
            topology = TopologyGraph(ranks, [DirectedLink(u, v, 3, link_gbs, 4.5) for u, v in sorted({(u, (u + d) % nodes) for u in ranks for d in (-1, 1) if (u + d) % nodes != u})])
        return cls.from_topology(topology, vram_bytes_per_rank=vram_bytes_per_rank, shares=shares, hardware_profile=hardware_profile)

    @classmethod
    def rtx5090_cluster(cls, nodes: int = 2, gpus_per_node: int = 2, *, gpu_memory_utilization: float = 0.88, total_vram_gib: float = 31.40, pcie_gbs: float = 50.0, pcie_latency_us: float = 3.5, fabric_gbs: float = 3.04, fabric_latency_us: float = 12.0) -> DeviceMesh:
        topo = TopologyGraph.rtx5090_cluster(nodes=nodes, gpus_per_node=gpus_per_node, pcie_gbs=pcie_gbs, pcie_latency_us=pcie_latency_us, fabric_gbs=fabric_gbs, fabric_latency_us=fabric_latency_us)
        axes = ([MeshAxis("node", nodes, "inter_node_fabric", fabric_gbs, fabric_latency_us)] if nodes > 1 else []) + ([MeshAxis("gpu", gpus_per_node, "intra_node_pcie", pcie_gbs, pcie_latency_us)] if gpus_per_node > 1 else []) or [MeshAxis("gpu", 1, "sm_local", 1790.0, 0.0)]
        pks = (
            (HwOperand.BF16, round(RTX_5090_NODE.mma_tflops(HwOperand.BF16), 2)),
            (HwOperand.I8, round(RTX_5090_NODE.mma_tflops(HwOperand.I8), 2)),
            (HwOperand.FP8, round(RTX_5090_NODE.mma_tflops(HwOperand.FP8), 2)),
            (HwOperand.FP4, round(RTX_5090_NODE.mma_tflops(HwOperand.FP4), 2)),
            (HwOperand.F32, round(RTX_5090_NODE.alu_f32_tflops, 2)),
        )
        return cls(tuple(axes), topo, int(total_vram_gib * (1024**3) * gpu_memory_utilization), RTX_5090_NODE.total_dram_bw_gbs, pks, node_archs=tuple(RTX_5090_NODE for _ in range(nodes * gpus_per_node)))


class DimShardKind(str, Enum):
    REPLICATED, SHARD, EXPERT_SHARD, PAGED_KV_SEQ = "replicated", "shard", "expert_shard", "paged_kv_seq"


@dataclass(frozen=True)
class PlacementSpec:
    dim_map: tuple[tuple[int | str, tuple[str, ...]], ...] = ()
    replicated = staticmethod(lambda: PlacementSpec(()))
    shard = staticmethod(lambda dim, *axes: PlacementSpec(((dim, c),)) if (c := tuple(a for a in axes if a)) else PlacementSpec(()))
    axes_for = lambda self, dim: next((ax for d, ax in self.dim_map if d == dim), ())
    all_sharded_axes = lambda self: tuple(a for _, ax in self.dim_map for a in ax)
    shard_factor = lambda self, dim, mesh: mesh.group_size(self.axes_for(dim))
    total_shard_factor = lambda self, mesh: mesh.group_size(self.all_sharded_axes())


@dataclass(frozen=True)
class ReductionState:
    alg_class: int = alg.ALG_NONE
    red_op: int = alg.RED_NONE
    pending_axes: tuple[str, ...] = ()
    is_partial = property(lambda self: bool(self.pending_axes))
    concrete = staticmethod(lambda: ReductionState())
    _mk = staticmethod(lambda ac, r, ax: ReductionState(ac, r, c) if (c := tuple(a for a in ax if a)) else ReductionState())
    partial_sum = staticmethod(lambda *a, red_op=alg.RED_SUM_F32: ReductionState._mk(alg.ALG_C0_COMM, red_op, a))
    partial_max = staticmethod(lambda *a, red_op=alg.RED_MAX_F32: ReductionState._mk(alg.ALG_C0_COMM, red_op, a))
    partial_min = staticmethod(lambda *a, red_op=alg.RED_MIN_F32: ReductionState._mk(alg.ALG_C0_COMM, red_op, a))
    partial_online_softmax = staticmethod(lambda *a: ReductionState._mk(alg.ALG_C1_LIFTED, alg.RED_ONLINE_SOFTMAX_F32, a))
    partial_welford = staticmethod(lambda *a: ReductionState._mk(alg.ALG_C1_LIFTED, alg.RED_WELFORD_F32, a))
    partial_online_lse = staticmethod(lambda *a: ReductionState._mk(alg.ALG_C1_LIFTED, alg.RED_ONLINE_LSE_F32, a))
    partial_gumbel_max = staticmethod(lambda *a: ReductionState._mk(alg.ALG_C1_LIFTED, alg.RED_GUMBEL_MAX_F32, a))
    partial_affine_scan = staticmethod(lambda *a: ReductionState._mk(alg.ALG_C2_INTERVAL, alg.RED_AFFINE_SCAN_F32, a))


@dataclass(frozen=True)
class DistributedTensorType:
    shape: tuple[int | str, ...]
    placement: PlacementSpec = field(default_factory=PlacementSpec.replicated)
    reduction: ReductionState = field(default_factory=ReductionState.concrete)
    storage_codec: str | CodecExpr = DEFAULT_STORAGE_CODEC_ID
    ortho_basis: OrthoBasis | None = None
    mem_scope: MemScope = MemScope.LOCAL_HBM
    kv_view: KVViewSpec | None = None

    def __post_init__(self) -> None:
        if self.ortho_basis is None:
            object.__setattr__(self, "ortho_basis", _codec_expr_basis(_resolve_codec_expr(self.storage_codec)))

    def validate(self, mesh: DeviceMesh) -> None:
        seen: set[str] = set()
        for a in (*self.placement.all_sharded_axes(), *self.reduction.pending_axes):
            mesh.axis(a)
            if a in seen:
                raise PlacementTypeError(f"Mesh axis {a!r} duplicated across placement/reduction")
            seen.add(a)
        expr = _resolve_codec_expr(self.storage_codec)
        if bool(self.reduction.pending_axes) != (self.reduction.alg_class != alg.ALG_NONE) or _codec_expr_basis(expr) != self.ortho_basis:
            raise PlacementTypeError(f"Invalid DistributedTensorType({self.storage_codec!r}, {self.reduction})")
        if self.kv_view is not None:
            self.kv_view.validate()


TensorType = DistributedTensorType


class CollectiveKind(str, Enum):
    LOCAL_SLICE, ALL_GATHER, ALL_REDUCE, REDUCE_SCATTER = "local_slice", "all_gather", "all_reduce", "reduce_scatter"
    BROADCAST, ALL_TO_ALL, P2P, AFFINE_SCAN = "broadcast", "all_to_all", "p2p", "affine_scan"
    HIER_SOFTMAX_REDUCE, ALL_TO_ALL_DISPATCH, ALL_TO_ALL_COMBINE = "hier_softmax_reduce", "all_to_all_dispatch", "all_to_all_combine"
    CODEC_TRANSCODE, BASIS_TRANSFORM = "codec_transcode", "basis_transform"


@dataclass(frozen=True)
class ReshardMorphism:
    kind: CollectiveKind
    axes: tuple[str, ...] = ()
    dim: int | str | None = None
    alg_class: int = alg.ALG_NONE
    wire_codec: str = DEFAULT_STORAGE_CODEC_ID
    top_k: int = 1
    token_axes: tuple[str, ...] = ()
    red_op: int = alg.RED_NONE
    scan_direction: str = "forward"
    scan_gain_mode: str = "scalar"
    src_rank: int | None = None
    dst_rank: int | None = None
    root_rank: int | None = None

    def wire_ratio(self) -> float:
        if not self.wire_codec:
            raise PlacementTypeError("Empty wire_codec")
        return effective_bpe(_resolve_codec_expr(self.wire_codec)) / 16.0

    def aux_bytes_per_row(self, row_elems: int) -> int:
        if self.red_op in (alg.RED_WELFORD_F32, alg.RED_GUMBEL_MAX_F32):
            return 12
        if self.red_op in (alg.RED_ONLINE_SOFTMAX_F32, alg.RED_ONLINE_LSE_F32) or self.kind == CollectiveKind.HIER_SOFTMAX_REDUCE:
            return 8
        if self.alg_class == alg.ALG_C2_INTERVAL or self.red_op == alg.RED_AFFINE_SCAN_F32 or self.kind == CollectiveKind.AFFINE_SCAN:
            return int(row_elems) * 4 if self.scan_gain_mode == "diag" else 4
        return 0

    def _tile_monoid_kind_and_alg(self) -> tuple[str, int]:
        tbl = {alg.RED_WELFORD_F32: ("welford", alg.ALG_C1_LIFTED), alg.RED_ONLINE_LSE_F32: ("online_lse", alg.ALG_C1_LIFTED), alg.RED_GUMBEL_MAX_F32: ("gumbel_max", alg.ALG_C1_LIFTED), alg.RED_ONLINE_SOFTMAX_F32: ("online_softmax", alg.ALG_C1_LIFTED), alg.RED_AFFINE_SCAN_F32: ("affine_scan", alg.ALG_C2_INTERVAL), alg.RED_MAX_F32: ("max", alg.ALG_C0_COMM), alg.RED_MAX_F16: ("max", alg.ALG_C0_COMM), alg.RED_MAX_BF16: ("max", alg.ALG_C0_COMM), alg.RED_MIN_F32: ("min", alg.ALG_C0_COMM), alg.RED_MIN_F16: ("min", alg.ALG_C0_COMM), alg.RED_MIN_BF16: ("min", alg.ALG_C0_COMM)}
        if self.red_op in tbl:
            return tbl[self.red_op]
        if self.kind == CollectiveKind.HIER_SOFTMAX_REDUCE:
            return "online_softmax", alg.ALG_C1_LIFTED
        if self.alg_class == alg.ALG_C2_INTERVAL or self.kind == CollectiveKind.AFFINE_SCAN:
            return "affine_scan", alg.ALG_C2_INTERVAL
        return ("overwrite", alg.ALG_C0_COMM) if self.kind in (CollectiveKind.ALL_GATHER, CollectiveKind.BROADCAST, CollectiveKind.P2P) else ("add", alg.ALG_C0_COMM)

    def estimate_comm_us(self, mesh: DeviceMesh, logical_bytes: float, *, tensor_shape: Sequence[int] | None = None, elem_bytes: float = 2.0, dma_caps: DmaDriverCaps | None = None) -> float:
        nbw = max(1.0, float(mesh.rank_node_arch(0).total_dram_bw_gbs))
        if self.kind == CollectiveKind.LOCAL_SLICE or not self.axes:
            return 0.0
        if self.kind in (CollectiveKind.CODEC_TRANSCODE, CollectiveKind.BASIS_TRANSFORM):
            return 1.0 + logical_bytes / (nbw * 0.78 * 1e3)
        if mesh.topology and mesh.topology.links and self.kind in (CollectiveKind.ALL_REDUCE, CollectiveKind.REDUCE_SCATTER, CollectiveKind.ALL_GATHER, CollectiveKind.HIER_SOFTMAX_REDUCE, CollectiveKind.AFFINE_SCAN, CollectiveKind.BROADCAST) and mesh.interconnect_fabric.links:
            from .fabric_flow_ir import WireCodecSpec
            from .tile_monoid_ir import Placement as TilePlacement, pass_decompose_hierarchical_collective, pass_schedule_fabric_tile_transfers

            fab, eb = mesh.interconnect_fabric, max(1e-6, float(elem_bytes))
            re, nr = (int(tensor_shape[-1]), max(1, math.prod(max(1, int(d)) for d in tensor_shape[:-1])) if len(tensor_shape) > 1 else 1) if tensor_shape else (min(max(1, int(round(logical_bytes / eb))), max(1, int((dma_caps or DmaDriverCaps.default_mesh0()).page_bytes // eb))), max(1, math.ceil(max(1, int(round(logical_bytes / eb))) / max(1, min(max(1, int(round(logical_bytes / eb))), max(1, int((dma_caps or DmaDriverCaps.default_mesh0()).page_bytes // eb)))))))
            mk, ealg = self._tile_monoid_kind_and_alg()
            w_expr = _resolve_codec_expr(self.wire_codec)
            wc_ov = WireCodecSpec.from_codec_expr(w_expr, name=codec_expr_to_wire_codec_name(w_expr))
            edges = [replace(e, wire_codec=wc_ov) for gi, g in enumerate(mesh._rank_groups(self.axes)) if len(g) > 1 for e in pass_decompose_hierarchical_collective(f"reshard_{self.kind.value}_g{gi}", tuple(TilePlacement(int(r), 0) for r in g), num_rows=nr, row_elems=re, monoid_kind=mk, alg_class=ealg, fabric=fab, aux_bytes_per_row=self.aux_bytes_per_row(re), broadcast_result=self.kind != CollectiveKind.REDUCE_SCATTER)]
            if edges and (worst := float(pass_schedule_fabric_tile_transfers(edges, fab).est_makespan_us)) > 0.0:
                return worst + (0.0 if self.wire_codec == "bf16" else (1.5 + logical_bytes / (nbw * 0.78 * 1e3)))
        rho, tot, gsz, inner = self.wire_ratio(), 0.0, mesh.group_size(self.axes), 1
        for ax in sorted((mesh.communication_axes[a] for a in self.axes), key=lambda x: -x.bw_gBps):
            if (p := ax.size) <= 1:
                continue
            fr = (p - 1) / p
            if self.kind in (CollectiveKind.ALL_REDUCE, CollectiveKind.AFFINE_SCAN):
                tot += ax.latency_us * (1 if p == 2 else 2 * math.ceil(math.log2(p))) + (logical_bytes * rho * (1.0 if p == 2 else 2.0 * fr)) / (ax.bw_gBps * 1e3) + (0.0 if self.wire_codec == "bf16" else (1.5 + logical_bytes / (nbw * 0.78 * 1e3)))
            elif self.kind in (CollectiveKind.REDUCE_SCATTER, CollectiveKind.ALL_GATHER, CollectiveKind.BROADCAST):
                tot += ax.latency_us * max(1, math.ceil(math.log2(p))) + (logical_bytes * rho * fr) / (ax.bw_gBps * 1e3)
            elif self.kind in (CollectiveKind.P2P, CollectiveKind.ALL_TO_ALL):
                tot += ax.latency_us + (logical_bytes * rho * (1.0 if self.kind == CollectiveKind.P2P else fr)) / (ax.bw_gBps * 1e3)
            elif self.kind == CollectiveKind.HIER_SOFTMAX_REDUCE:
                tot += (ax.latency_us + 1.5) * max(1, math.ceil(math.log2(p))) + (logical_bytes * (rho + 0.015) * fr) / (ax.bw_gBps * 1e3) + (0.0 if self.wire_codec == "bf16" else (2.0 + logical_bytes * fr / (nbw * 0.78 * 1e3)))
            elif self.kind in (CollectiveKind.ALL_TO_ALL_DISPATCH, CollectiveKind.ALL_TO_ALL_COMBINE):
                ap = min(self.top_k, gsz - 1) * inner * (p - 1) / (gsz - 1)
                tot += ax.latency_us * 1.2 + (logical_bytes * rho * ap) / (ax.bw_gBps * 1e3) + (0.0 if self.wire_codec in ("bf16", "nvfp4_wire_v1") else (2.0 + logical_bytes * ap / (nbw * 0.78 * 1e3)))
            else:
                raise PlacementTypeError(f"Unsupported CollectiveKind {self.kind}")
            inner *= p
        return tot


def derive_reshard_path(src: TensorType, dst: TensorType, mesh: DeviceMesh, *, wire_codec: str = DEFAULT_STORAGE_CODEC_ID, top_k: int = 8) -> tuple[ReshardMorphism, ...]:
    src.validate(mesh)
    dst.validate(mesh)
    if (src.shape, src.mem_scope, src.storage_codec, src.ortho_basis, src.kv_view) != (dst.shape, dst.mem_scope, dst.storage_codec, dst.ortho_basis, dst.kv_view):
        raise PlacementTypeError("Resharding cannot change shape, mem_scope, codec, ortho_basis, or kv_view")
    sp, dp = set(src.reduction.pending_axes), set(dst.reduction.pending_axes)
    if dp - sp or (dp and (src.reduction.red_op != dst.reduction.red_op or src.reduction.alg_class != dst.reduction.alg_class)):
        raise PlacementTypeError("Illegal reduction transition")
    path: list[ReshardMorphism] = []
    red_sh: set[str] = set()
    if to_red := tuple(a for a in src.reduction.pending_axes if a not in dp):
        ac = src.reduction.alg_class
        if ac == alg.ALG_C0_COMM:
            if (rsd := next((d for d, da in dst.placement.dim_map if d != "expert" and da == src.placement.axes_for(d) + to_red), None)) is not None:
                path.append(ReshardMorphism(CollectiveKind.REDUCE_SCATTER, to_red, rsd, alg.ALG_C0_COMM, wire_codec, red_op=src.reduction.red_op))
                red_sh.update(to_red)
            else:
                path.append(ReshardMorphism(CollectiveKind.ALL_REDUCE, to_red, alg_class=alg.ALG_C0_COMM, wire_codec=wire_codec, red_op=src.reduction.red_op))
        elif ac in (alg.ALG_C1_LIFTED, alg.ALG_C2_INTERVAL):
            path.append(ReshardMorphism(CollectiveKind.HIER_SOFTMAX_REDUCE if (ac == alg.ALG_C1_LIFTED and src.reduction.red_op == alg.RED_ONLINE_SOFTMAX_F32) else CollectiveKind.ALL_REDUCE, to_red, alg_class=ac, wire_codec="bf16", red_op=src.reduction.red_op))
        else:
            raise PlacementTypeError(f"Cannot discharge {to_red} with algebra {ac}")
    sd, dd = dict(src.placement.dim_map), dict(dst.placement.dim_map)
    se, de = sd.pop("expert", ()), dd.pop("expert", ())
    if se and de and se != de:
        raise PlacementTypeError("Changing expert groups requires an explicit reroute")
    if se and not de:
        path.append(ReshardMorphism(CollectiveKind.ALL_TO_ALL_COMBINE, se, "expert", wire_codec=wire_codec, top_k=top_k, token_axes=tuple(a for a in dd.get(0, ()) if a in se)))
    slices = []
    for dim in dict.fromkeys((*sd, *dd)):
        sa, da = sd.get(dim, ()), dd.get(dim, ())
        pr = next((i for i in range(min(len(sa), len(da))) if sa[i] != da[i]), min(len(sa), len(da)))
        if g := tuple(a for a in sa[pr:] if dim != 0 or a not in de):
            path.append(ReshardMorphism(CollectiveKind.ALL_GATHER, g, dim, wire_codec=wire_codec))
        if sh := tuple(a for a in da[pr:] if a not in red_sh and (dim != 0 or a not in se)):
            slices.append(ReshardMorphism(CollectiveKind.LOCAL_SLICE, sh, dim))
    path.extend(slices)
    if de and not se:
        path.append(ReshardMorphism(CollectiveKind.ALL_TO_ALL_DISPATCH, de, "expert", wire_codec=wire_codec, top_k=top_k, token_axes=tuple(a for a in sd.get(0, ()) if a in de)))
    return tuple(path)


class OpAlgebraicKind(str, Enum):
    CONTRACTION, RANK_ZERO_INJECT, RESIDUAL_ADD = "contraction", "rank_zero_inject", "residual_add"
    ROW_LOCAL_NONLINEAR, ROW_REDUCE_NONLINEAR = "row_local_nonlinear", "row_reduce_nonlinear"
    PAGED_ATTENTION, ATTENTION_BLOCK, MOE_BLOCK, KV_STORE_SEAL = "paged_attention", "attention_block", "moe_block", "kv_store_seal"


@dataclass(frozen=True)
class TypedIRNode:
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
    name: str
    input_types: dict[str, TensorType]
    nodes: tuple[TypedIRNode, ...]
    outputs: tuple[str, ...] = ()


def type_check_graph(graph: TypedLayerGraph, mesh: DeviceMesh) -> dict[tuple[str, str], tuple[ReshardMorphism, ...]]:
    env: dict[str, TensorType] = {}
    for k, v in graph.input_types.items():
        v.validate(mesh)
        env[k] = v
    edges: dict[tuple[str, str], tuple[ReshardMorphism, ...]] = {}
    for nd in graph.nodes:
        if len(nd.inputs) != len(nd.in_types):
            raise PlacementTypeError(f"Node {nd.name!r}: input arity mismatch")
        nd.out_type.validate(mesh)
        if nd.op_kind == OpAlgebraicKind.RANK_ZERO_INJECT:
            r = nd.out_type.reduction
            if not (r.is_partial and alg.is_linear_coalescable_sum(r.red_op) and r.alg_class == alg.ALG_C0_COMM and nd.attrs.get("axes") == r.pending_axes and nd.in_types == (replace(nd.out_type, reduction=ReductionState.concrete()),)):
                raise PlacementTypeError("Invalid RANK_ZERO_INJECT")
        if nd.op_kind in (OpAlgebraicKind.ROW_LOCAL_NONLINEAR, OpAlgebraicKind.ROW_REDUCE_NONLINEAR):
            for rt in nd.in_types:
                if (rt.reduction.is_partial and (nd.op_kind == OpAlgebraicKind.ROW_REDUCE_NONLINEAR or not nd.allow_partial_input)) or (nd.op_kind == OpAlgebraicKind.ROW_REDUCE_NONLINEAR and (rt.placement.axes_for(len(rt.shape) - 1) or rt.placement.axes_for(-1))):
                    raise PlacementTypeError(f"Illegal input {rt} for {nd.name!r}")
        for i, (inm, rt) in enumerate(zip(nd.inputs, nd.in_types)):
            if inm not in env:
                raise PlacementTypeError(f"Undefined value {inm!r} in {nd.name!r}")
            rt.validate(mesh)
            edges[(inm, f"{nd.name}:in{i}")] = derive_reshard_path(env[inm], rt, mesh, wire_codec=nd.wire_codec, top_k=nd.top_k)
        env[nd.output] = nd.out_type
    return edges


@dataclass(frozen=True)
class CollectivePlan:
    name: str
    ops: tuple[ReshardMorphism, ...]
    metadata: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class AdjointCollectiveDecomposition:
    forward_op: ReshardMorphism
    ops: tuple[ReshardMorphism, ...]
    grad_roles: tuple[str, ...] = ("dQ", "dK_dV")
    to_plan = lambda self, name="adjoint_decomposition": CollectivePlan(name, self.ops, (("forward_op", self.forward_op), ("grad_roles", self.grad_roles)))


def adjoint_collective_op(op: ReshardMorphism) -> ReshardMorphism | AdjointCollectiveDecomposition:
    k = op.kind
    if k == CollectiveKind.AFFINE_SCAN or op.alg_class == alg.ALG_C2_INTERVAL or op.red_op == alg.RED_AFFINE_SCAN_F32:
        return replace(op, alg_class=alg.ALG_C2_INTERVAL, red_op=op.red_op or alg.RED_AFFINE_SCAN_F32, scan_direction="reverse" if op.scan_direction == "forward" else "forward")
    if k == CollectiveKind.HIER_SOFTMAX_REDUCE or op.red_op == alg.RED_ONLINE_SOFTMAX_F32:
        return AdjointCollectiveDecomposition(op, (ReshardMorphism(CollectiveKind.ALL_REDUCE, op.axes, op.dim, alg.ALG_C0_COMM, op.wire_codec, red_op=alg.RED_SUM_F32), ReshardMorphism(CollectiveKind.REDUCE_SCATTER, op.axes, op.dim, alg.ALG_C0_COMM, op.wire_codec, red_op=alg.RED_SUM_F32)))
    if k == CollectiveKind.ALL_GATHER:
        return replace(op, kind=CollectiveKind.REDUCE_SCATTER, alg_class=alg.ALG_C0_COMM, red_op=op.red_op if alg.is_linear_coalescable_sum(op.red_op) else alg.RED_SUM_F32)
    if k == CollectiveKind.REDUCE_SCATTER:
        if op.red_op != alg.RED_NONE and not alg.is_linear_coalescable_sum(op.red_op):
            raise PlacementTypeError(f"Non-sum REDUCE_SCATTER red_op={op.red_op:#x}")
        return replace(op, kind=CollectiveKind.ALL_GATHER, alg_class=alg.ALG_NONE, red_op=alg.RED_NONE)
    if k == CollectiveKind.BROADCAST:
        return replace(op, kind=CollectiveKind.ALL_REDUCE, alg_class=alg.ALG_C0_COMM, red_op=alg.RED_SUM_F32, root_rank=0 if op.root_rank is None else op.root_rank)
    if k == CollectiveKind.ALL_REDUCE:
        if op.root_rank is not None:
            return replace(op, kind=CollectiveKind.BROADCAST, alg_class=alg.ALG_NONE, red_op=alg.RED_NONE)
        if op.red_op != alg.RED_NONE and not alg.is_linear_coalescable_sum(op.red_op):
            raise PlacementTypeError(f"Non-sum ALL_REDUCE red_op={op.red_op:#x}")
        return replace(op, alg_class=alg.ALG_C0_COMM, red_op=op.red_op or alg.RED_SUM_F32)
    dual = {CollectiveKind.ALL_TO_ALL: op, CollectiveKind.ALL_TO_ALL_DISPATCH: replace(op, kind=CollectiveKind.ALL_TO_ALL_COMBINE), CollectiveKind.ALL_TO_ALL_COMBINE: replace(op, kind=CollectiveKind.ALL_TO_ALL_DISPATCH), CollectiveKind.P2P: replace(op, src_rank=op.dst_rank, dst_rank=op.src_rank), CollectiveKind.BASIS_TRANSFORM: op, CollectiveKind.CODEC_TRANSCODE: op, CollectiveKind.LOCAL_SLICE: replace(op, kind=CollectiveKind.ALL_GATHER, alg_class=alg.ALG_NONE, red_op=alg.RED_NONE)}
    if k in dual:
        return dual[k]
    raise PlacementTypeError(f"Unsupported CollectiveKind {k}")


def adjoint_collective_plan(plan: CollectivePlan | Sequence[ReshardMorphism]) -> CollectivePlan:
    name, ops, meta = (plan.name, plan.ops, list(plan.metadata)) if isinstance(plan, CollectivePlan) else ("collective_plan", tuple(plan), [])
    adj: list[ReshardMorphism] = []
    dec: list[AdjointCollectiveDecomposition] = []
    for op in reversed(ops):
        r = adjoint_collective_op(op)
        if isinstance(r, AdjointCollectiveDecomposition):
            adj.extend(r.ops)
            dec.append(r)
        else:
            adj.append(r)
    if dec:
        meta.append(("decompositions", tuple(dec)))
    return CollectivePlan(name, tuple(adj), tuple(meta))
