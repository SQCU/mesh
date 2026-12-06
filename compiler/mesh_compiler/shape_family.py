# SPDX-License-Identifier: Apache-2.0
"""Parametric Symbolic Affine & Piecewise Shape-Family Compilation over ``SolvedTileGraph``."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .graph_lowering_dp import EdgeReprState, SolvedTileGraph, compile_to_solved_tile_graph
from .hardware_model import NodeArch
from .magnitude_ir import CodedIR
from .numerics_ir import MeshIRGraph
from .wave_arena_ir import PersistentStatePort


@dataclass(frozen=True)
class SymAffine:
    """Exact integer affine expression ``a * S + b`` over symbolic shape parameter ``S``."""

    a: int
    b: int

    def eval(self, s: int) -> int:
        return self.a * int(s) + self.b

    @classmethod
    def infer(cls, v1: int, v2: int, s1: int, s2: int, *, context: str = "") -> SymAffine:
        ds, dv = int(s2) - int(s1), int(v2) - int(v1)
        if ds == 0 or (dv % ds) != 0:
            raise ValueError(f"Non-affine parameter {context}: v({s1})={v1}, v({s2})={v2}")
        a = dv // ds
        return cls(a=a, b=int(v1) - a * int(s1))


@dataclass(frozen=True)
class ShapeBucketSpec:
    """Piecewise shape-family bucket upper bound ``(max_m, max_seq_len, extra_dims)``."""

    bucket_id: str
    max_m: int
    max_seq_len: int = 0
    extra_dims: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if not self.bucket_id or not self.bucket_id.strip():
            raise ValueError("ShapeBucketSpec.bucket_id must be non-empty")
        if int(self.max_m) <= 0 or int(self.max_seq_len) < 0:
            raise ValueError(f"ShapeBucketSpec({self.bucket_id!r}): invalid bounds ({self.max_m}, {self.max_seq_len})")
        seen: set[str] = set()
        for dn, dv in self.extra_dims:
            if not dn or not dn.strip() or dn in seen or int(dv) < 0:
                raise ValueError(f"ShapeBucketSpec({self.bucket_id!r}): invalid extra_dim ({dn!r}, {dv})")
            seen.add(dn)

    def covers(self, m: int, seq_len: int = 0) -> bool:
        return m > 0 and seq_len >= 0 and m <= self.max_m and seq_len <= self.max_seq_len


def _bucket_peak_scratch_bytes(sg: SolvedTileGraph) -> int:
    by_step: dict[int, int] = {}
    for sp in sg.scratch_specs:
        by_step[sp.op_step] = by_step.get(sp.op_step, 0) + int(sp.aligned_size_bytes)
    return max(by_step.values(), default=0)


@dataclass(frozen=True)
class SolvedShapeFamilyBundle:
    """Piecewise shape-family bundle of pre-solved ``SolvedTileGraph``s sharing one arena."""

    node_sku: str
    buckets: tuple[ShapeBucketSpec, ...]
    solved_graphs: dict[str, SolvedTileGraph]
    max_arena_bytes: int
    shared_scratch_high_water_bytes: int
    bucket_isa_summary: dict[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        if not self.buckets or any(b.bucket_id not in self.solved_graphs for b in self.buckets):
            raise ValueError("SolvedShapeFamilyBundle requires non-empty buckets all present in solved_graphs")
        if self.max_arena_bytes < 0 or self.shared_scratch_high_water_bytes < 0:
            raise ValueError("SolvedShapeFamilyBundle arena/scratch sizes must be >= 0")

    def select_bucket(self, m: int, seq_len: int = 0) -> tuple[ShapeBucketSpec, SolvedTileGraph]:
        mi, si = int(m), int(seq_len)
        if mi <= 0 or si < 0:
            raise ValueError(f"Invalid query (m={mi}, seq_len={si})")
        for b in self.buckets:
            if b.covers(mi, si):
                return b, self.solved_graphs[b.bucket_id]
        raise ValueError(f"SolvedShapeFamilyBundle({self.node_sku}): (m={mi}, seq_len={si}) exceeds compiled buckets")

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "node_sku": self.node_sku,
            "num_buckets": len(self.buckets),
            "max_arena_bytes": int(self.max_arena_bytes),
            "shared_scratch_high_water_bytes": int(self.shared_scratch_high_water_bytes),
            "buckets": [
                {
                    "bucket_id": b.bucket_id, "max_m": int(b.max_m), "max_seq_len": int(b.max_seq_len),
                    "extra_dims": [[k, int(v)] for k, v in b.extra_dims],
                    "total_arena_bytes": int(self.solved_graphs[b.bucket_id].total_arena_bytes),
                    "num_ops": len(self.solved_graphs[b.bucket_id].ops),
                    "total_est_us": round(float(self.solved_graphs[b.bucket_id].dp_plan.total_est_us), 4),
                    "isas": list(self.bucket_isa_summary.get(b.bucket_id, ())),
                }
                for b in self.buckets
            ],
            "bucket_isa_summary": {bid: list(isas) for bid, isas in self.bucket_isa_summary.items()},
        }


def compile_shape_family_to_solved_tile_graphs(
    ir_graph_builder: Callable[[ShapeBucketSpec], MeshIRGraph | CodedIR],
    buckets: Sequence[ShapeBucketSpec],
    node_arch: NodeArch,
    *,
    enforce_weight_basis: bool = True,
    candidate_states: Sequence[EdgeReprState] | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    memory_budget_bytes: int | None = None,
    run_egraph: bool = True,
    state_pairs: Sequence[tuple[str, str]] = (),
    persistent_ports: Sequence[PersistentStatePort] = (),
    pinned_edge_states: Mapping[str, EdgeReprState] | None = None,
) -> SolvedShapeFamilyBundle:
    """Compile a strictly sorted piecewise shape family into a single-arena ``SolvedShapeFamilyBundle``."""
    bt = tuple(buckets)
    if not bt:
        raise ValueError("buckets must be non-empty")
    seen: set[str] = set()
    prev_k: tuple[int, int] | None = None
    for b in bt:
        if not isinstance(b, ShapeBucketSpec):
            raise TypeError(f"Expected ShapeBucketSpec, got {type(b).__name__}")
        if b.bucket_id in seen:
            raise ValueError(f"Duplicate bucket_id {b.bucket_id!r}")
        seen.add(b.bucket_id)
        key = (b.max_m, b.max_seq_len)
        if prev_k is not None and key <= prev_k:
            raise ValueError(f"Buckets must be strictly sorted by (max_m, max_seq_len): {key} <= {prev_k}")
        prev_k = key

    solved_graphs: dict[str, SolvedTileGraph] = {}
    isa_summary: dict[str, tuple[str, ...]] = {}
    max_arena, max_scratch = 0, 0
    for b in bt:
        sg = compile_to_solved_tile_graph(
            ir_graph_builder(b), node_arch, candidate_states=candidate_states,
            input_names=input_names, output_names=output_names, memory_budget_bytes=memory_budget_bytes,
            enforce_weight_basis=enforce_weight_basis, run_egraph=run_egraph,
            state_pairs=state_pairs, persistent_ports=persistent_ports, pinned_edge_states=pinned_edge_states,
        )
        solved_graphs[b.bucket_id] = sg
        isa_summary[b.bucket_id] = tuple(sorted({op.lowering_isa.value for op in sg.ops}))
        max_arena = max(max_arena, int(sg.total_arena_bytes))
        max_scratch = max(max_scratch, _bucket_peak_scratch_bytes(sg))
    return SolvedShapeFamilyBundle(node_arch.sku_id, bt, solved_graphs, max_arena, max_scratch, isa_summary)


__all__ = [
    "ShapeBucketSpec",
    "SolvedShapeFamilyBundle",
    "SymAffine",
    "compile_shape_family_to_solved_tile_graphs",
]
