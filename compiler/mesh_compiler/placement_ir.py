# SPDX-License-Identifier: Apache-2.0
"""P1: First-class distributed PlacementSpec, ReductionState, TensorType & Resharding Lattice.

Implements Sections 2 & 3 of ``design/SPEC-aot-placement-collective-bisimulation.md``:
  - ``MeshAxis`` / ``DeviceMesh`` mapped onto ``TopologyGraph`` physical links
  - ``PlacementSpec`` x ``ReductionState`` x ``StorageCodec`` x ``OrthoBasis`` x ``MemScope``
  - Closed resharding morphism lattice (collectives as typed coercions)
  - Hierarchical intra/inter-node communication cost model
  - Fail-closed ``type_check_graph`` over coarse typed layer graphs
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any

from .algebra import (
    ALG_C0_COMM,
    ALG_C1_LIFTED,
    ALG_C2_INTERVAL,
    ALG_NONE,
    RED_NONE,
    RED_ONLINE_SOFTMAX_F32,
    RED_SUM_F32,
)
from .codec_registry import (
    CODEC_DEFINITIONS,
    IDENTITY_BASIS,
    ExecCodomain,
    KVViewSpec,
    MemScope,
    NoFeasiblePlanError,
    OrthoBasis,
)
from .topology import TopologyGraph


class PlacementTypeError(NoFeasiblePlanError):
    """Fail-closed error raised on invalid placement, reduction, or resharding."""


@dataclass(frozen=True)
class MeshAxis:
    """One logical/physical axis of a ``DeviceMesh``."""

    name: str
    size: int
    domain: str  # "sm_local" | "intra_node_pcie" | "intra_node_nvlink" | "inter_node_fabric"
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
    topology: TopologyGraph
    vram_bytes_per_rank: int
    hbm_bw_gBps: float
    peak_tflops: tuple[tuple[ExecCodomain, float], ...] = (
        (ExecCodomain.MPP_F16, 419.0),
        (ExecCodomain.MPP_I8, 838.0),
        (ExecCodomain.SIMD_GEMV, 105.0),
        (ExecCodomain.ADC_LUT, 185.0),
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
        return 209.0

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
    ) -> "DeviceMesh":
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
        return cls(
            axes=tuple(axes),
            topology=topo,
            vram_bytes_per_rank=usable_bytes,
            hbm_bw_gBps=1790.0,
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
    def replicated() -> "PlacementSpec":
        return PlacementSpec(())

    @staticmethod
    def shard(dim: int | str, *axes: str) -> "PlacementSpec":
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
    def concrete() -> "ReductionState":
        return ReductionState(ALG_NONE, RED_NONE, ())

    @staticmethod
    def partial_sum(*axes: str) -> "ReductionState":
        clean = tuple(a for a in axes if a)
        if not clean:
            return ReductionState.concrete()
        return ReductionState(ALG_C0_COMM, RED_SUM_F32, clean)

    @staticmethod
    def partial_online_softmax(*axes: str) -> "ReductionState":
        clean = tuple(a for a in axes if a)
        if not clean:
            return ReductionState.concrete()
        return ReductionState(ALG_C1_LIFTED, RED_ONLINE_SOFTMAX_F32, clean)

    @property
    def is_partial(self) -> bool:
        return len(self.pending_axes) > 0


@dataclass(frozen=True)
class TensorType:
    """Full 6-component MeshIR product type for distributed + codec-aware IR."""

    shape: tuple[int | str, ...]
    placement: PlacementSpec = field(default_factory=PlacementSpec.replicated)
    reduction: ReductionState = field(default_factory=ReductionState.concrete)
    storage_codec: str = "bf16"
    ortho_basis: OrthoBasis = IDENTITY_BASIS
    mem_scope: MemScope = MemScope.LOCAL_HBM
    kv_view: KVViewSpec | None = None

    def validate(self, mesh: DeviceMesh) -> None:
        """Fail-closed well-formedness check against ``mesh`` and ``CODEC_DEFINITIONS``."""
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
        if cdef.basis != self.ortho_basis and cdef.basis != IDENTITY_BASIS:
            raise PlacementTypeError(
                f"storage_codec {self.storage_codec!r} requires ortho_basis "
                f"{cdef.basis}, got {self.ortho_basis}"
            )
        if self.kv_view is not None:
            self.kv_view.validate()


class CollectiveKind(str, Enum):
    LOCAL_SLICE = "local_slice"
    ALL_GATHER = "all_gather"
    ALL_REDUCE = "all_reduce"
    REDUCE_SCATTER = "reduce_scatter"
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
    wire_codec: str = "bf16"
    top_k: int = 1  # used for MoE AllToAllDispatch / AllToAllCombine

    def wire_ratio(self) -> float:
        cdef = CODEC_DEFINITIONS.get(self.wire_codec)
        if cdef is None:
            raise PlacementTypeError(f"Unknown wire_codec {self.wire_codec!r}")
        return cdef.avg_bpe_payload / 16.0  # relative to BF16 (16 bpe)

    def estimate_comm_us(self, mesh: DeviceMesh, logical_bytes: float) -> float:
        """Hierarchical communication latency (us) over ``mesh`` without double-routing."""
        if self.kind in (
            CollectiveKind.LOCAL_SLICE,
            CollectiveKind.CODEC_TRANSCODE,
            CollectiveKind.BASIS_TRANSFORM,
        ):
            if self.kind == CollectiveKind.LOCAL_SLICE:
                return 0.0
            # Local register/SMEM codec or FWHT cost (~1.4 TB/s on SM120)
            return 1.0 + (logical_bytes / (mesh.hbm_bw_gBps * 0.78 * 1e3))

        if not self.axes:
            return 0.0

        # Order axes fastest-first (intra-node before inter-node) for hierarchical reduction!
        ordered_axes = sorted(
            (mesh.axis(a) for a in self.axes), key=lambda ax: -ax.bw_gBps
        )
        rho = self.wire_ratio()
        total_us = 0.0

        for ax in ordered_axes:
            p = ax.size
            if p <= 1:
                continue
            frac = (p - 1) / p
            if self.kind == CollectiveKind.ALL_REDUCE:
                # p=2 direct P2P or Rabenseifner RS+AG (2*(p-1)/p)
                rounds = 1 if p == 2 else 2 * int(math.ceil(math.log2(p)))
                wire_b = logical_bytes * rho * (1.0 if p == 2 else 2.0 * frac)
                codec_us = 0.0 if self.wire_codec == "bf16" else (2.0 + logical_bytes / 1.4e6)
                total_us += ax.latency_us * rounds + wire_b / (ax.bw_gBps * 1e3) + codec_us
            elif self.kind == CollectiveKind.REDUCE_SCATTER:
                rounds = max(1, int(math.ceil(math.log2(p))))
                wire_b = logical_bytes * rho * frac
                total_us += ax.latency_us * rounds + wire_b / (ax.bw_gBps * 1e3)
            elif self.kind == CollectiveKind.ALL_GATHER:
                rounds = max(1, int(math.ceil(math.log2(p))))
                wire_b = logical_bytes * rho * frac
                total_us += ax.latency_us * rounds + wire_b / (ax.bw_gBps * 1e3)
            elif self.kind == CollectiveKind.HIER_SOFTMAX_REDUCE:
                # Lifted ALG_C1_LIFTED tree reduction of (o, m, l): log2(p) hops
                rounds = max(1, int(math.ceil(math.log2(p))))
                wire_b = logical_bytes * 1.015 * frac  # +1.5% for FP32 (m, l) scalars
                total_us += (ax.latency_us + 1.5) * rounds + wire_b / (ax.bw_gBps * 1e3)
            elif self.kind in (
                CollectiveKind.ALL_TO_ALL_DISPATCH,
                CollectiveKind.ALL_TO_ALL_COMBINE,
            ):
                # Sparse top-k routed tokens across EP ranks
                wire_b = logical_bytes * float(self.top_k) * rho * frac
                codec_us = 0.0 if self.wire_codec == "bf16" else (2.5 + logical_bytes * self.top_k / 1.4e6)
                total_us += (ax.latency_us * 1.2) + wire_b / (ax.bw_gBps * 1e3) + codec_us
            else:
                raise PlacementTypeError(f"Unsupported CollectiveKind {self.kind}")
        return total_us


def derive_reshard_path(
    src: TensorType,
    dst: TensorType,
    mesh: DeviceMesh,
    *,
    wire_codec: str = "bf16",
    top_k: int = 8,
) -> tuple[ReshardMorphism, ...]:
    """Derive the minimal legal typed resharding path from ``src`` to ``dst``.

    Fail-closed: raises ``PlacementTypeError`` on illegal transitions.
    """
    src.validate(mesh)
    dst.validate(mesh)
    path: list[ReshardMorphism] = []

    # 1. Handle reduction discharge if src has pending partial axes not preserved by dst.
    src_p = set(src.reduction.pending_axes)
    dst_p = set(dst.reduction.pending_axes)
    if dst_p - src_p:
        raise PlacementTypeError(
            f"Resharding cannot fabricate new pending partial axes {dst_p - src_p}"
        )
    to_reduce = tuple(a for a in src.reduction.pending_axes if a not in dst_p)
    reduced_into_shard_axes: set[str] = set()
    if to_reduce:
        if src.reduction.alg_class == ALG_C0_COMM:
            # Check if dst shards some dim along these exact axes -> 1-phase ReduceScatter!
            rs_dim = None
            for dim, d_axes in dst.placement.dim_map:
                if set(d_axes) == set(to_reduce) and dim not in dict(src.placement.dim_map):
                    rs_dim = dim
                    break
            if rs_dim is not None:
                path.append(
                    ReshardMorphism(
                        CollectiveKind.REDUCE_SCATTER,
                        axes=to_reduce,
                        dim=rs_dim,
                        alg_class=ALG_C0_COMM,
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
                        wire_codec=wire_codec,
                    )
                )
        elif src.reduction.alg_class == ALG_C1_LIFTED:
            path.append(
                ReshardMorphism(
                    CollectiveKind.HIER_SOFTMAX_REDUCE,
                    axes=to_reduce,
                    alg_class=ALG_C1_LIFTED,
                    wire_codec="bf16",
                )
            )
        elif src.reduction.alg_class == ALG_C2_INTERVAL:
            path.append(
                ReshardMorphism(
                    CollectiveKind.ALL_REDUCE,
                    axes=to_reduce,
                    alg_class=ALG_C2_INTERVAL,
                    wire_codec="bf16",
                )
            )
        else:
            raise PlacementTypeError(
                f"Cannot discharge pending axes {to_reduce} with alg_class={src.reduction.alg_class}"
            )

    # 2. Handle placement transitions (dim sharding / expert routing).
    src_dims = dict(src.placement.dim_map)
    dst_dims = dict(dst.placement.dim_map)

    # Special case: Expert dispatch / combine (token-sharded or replicated <-> expert-sharded)
    src_exp = src_dims.get("expert", ())
    dst_exp = dst_dims.get("expert", ())
    if not src_exp and dst_exp:
        path.append(
            ReshardMorphism(
                CollectiveKind.ALL_TO_ALL_DISPATCH,
                axes=dst_exp,
                dim="expert",
                wire_codec=wire_codec,
                top_k=top_k,
            )
        )
    elif src_exp and not dst_exp:
        path.append(
            ReshardMorphism(
                CollectiveKind.ALL_TO_ALL_COMBINE,
                axes=src_exp,
                dim="expert",
                wire_codec=wire_codec,
                top_k=top_k,
            )
        )
    else:
        # Standard tensor-dim sharding transitions
        all_dims = list(dict.fromkeys([*src_dims.keys(), *dst_dims.keys()]))
        for d in all_dims:
            if d == "expert":
                continue
            sa = src_dims.get(d, ())
            da = dst_dims.get(d, ())
            if sa == da:
                continue
            if set(da).issubset(reduced_into_shard_axes) and not sa:
                continue
            # Unshard axes present in src but not dst -> AllGather
            unshard = tuple(a for a in sa if a not in da)
            if unshard:
                path.append(
                    ReshardMorphism(
                        CollectiveKind.ALL_GATHER,
                        axes=unshard,
                        dim=d,
                        wire_codec=wire_codec,
                    )
                )
            # Newly sharded axes present in dst but not src -> LocalSlice (zero wire)
            new_shard = tuple(a for a in da if a not in sa and a not in reduced_into_shard_axes)
            if new_shard:
                path.append(
                    ReshardMorphism(
                        CollectiveKind.LOCAL_SLICE,
                        axes=new_shard,
                        dim=d,
                    )
                )

    # 3. Basis / codec coercion if needed
    if src.ortho_basis != dst.ortho_basis:
        path.append(ReshardMorphism(CollectiveKind.BASIS_TRANSFORM))
    if src.storage_codec != dst.storage_codec:
        path.append(
            ReshardMorphism(CollectiveKind.CODEC_TRANSCODE, wire_codec=dst.storage_codec)
        )

    return tuple(path)


class OpAlgebraicKind(str, Enum):
    CONTRACTION = "contraction"
    RESIDUAL_ADD = "residual_add"
    ROW_LOCAL_NONLINEAR = "row_local_nonlinear"
    ROW_REDUCE_NONLINEAR = "row_reduce_nonlinear"
    PAGED_ATTENTION = "paged_attention"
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
    wire_codec: str = "bf16"
    top_k: int = 8
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TypedLayerGraph:
    """Typed coarse graph of one canonical stratum (e.g. sliding layer / global layer)."""

    name: str
    input_types: dict[str, TensorType]
    nodes: tuple[TypedIRNode, ...]


def type_check_graph(
    graph: TypedLayerGraph, mesh: DeviceMesh
) -> dict[tuple[str, str], tuple[ReshardMorphism, ...]]:
    """Fail-closed type check of ``graph`` over ``mesh``; returns edge resharding map."""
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

        # Enforce algebraic contract on non-linear operators!
        if node.op_kind in (
            OpAlgebraicKind.ROW_LOCAL_NONLINEAR,
            OpAlgebraicKind.ROW_REDUCE_NONLINEAR,
        ):
            for req_t in node.in_types:
                if req_t.reduction.is_partial and not node.allow_partial_input:
                    raise PlacementTypeError(
                        f"Node {node.name!r} ({node.op_kind.value}) cannot consume "
                        f"unreduced Partial input {req_t.reduction} without fused reducer"
                    )
            if node.op_kind == OpAlgebraicKind.ROW_REDUCE_NONLINEAR:
                # Last dim (-1) is reduced by RMSNorm/Softmax and cannot be sharded!
                for req_t in node.in_types:
                    last_dim = len(req_t.shape) - 1
                    if req_t.placement.axes_for(last_dim) or req_t.placement.axes_for(-1):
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
