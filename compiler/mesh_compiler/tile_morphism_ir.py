# SPDX-License-Identifier: Apache-2.0
"""Unified Scheduled Morphism on Distributed Tile Sets (TileSet -> TileSet).

Replaces five disconnected special cases (1D strip_count/strip_axis, unlowered
OuterAxisFissionPlan, hardcoded CTA swizzle width, whole-op OpConcurrencyPlan,
and named collective templates) with one occurrence-indexed computation DAG,
typed monoid reduction fibers, and a jointly solved physical realization
(Placement, Traversal bijection sigma, Synchronization quotient q).

Pure Python stdlib + local compiler algebra only (zero numpy).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
import math
from typing import Any, Generic, Literal, TypeVar

from .algebra import ALG_C2_INTERVAL, MonoidCombineIR, classify_monoid_algebra
from .basis_gauge_types import AlgebraicFrame, ErrorCertificate, IDENTITY_FRAME, SyncDomainKind
from .codec_algebra import ATOM_WIRE_BF16, CodecExpr, adjoint_codec_expr, is_homomorphic_for_monoid
from .tile_monoid_ir import AffineGuard, IndirectTileDomain, LayoutMorphism

S = TypeVar("S")

MemSpace = Literal["REG", "SRAM", "L2_SLC", "HBM_UNIFIED", "RDMA_RING", "IPC_PEER"]
EngineKind = Literal["COMPUTE_CU", "COPY_DMA", "RDMA_NIC", "ANE_SME"]
OccPhase = Literal["compute", "copy", "hop_tx", "hop_rx", "fold", "use", "retire"]

Coord = tuple[int, ...]
Key = tuple[int, str, Coord]              # (ValueVersion, PortId, Coord)
Occ = tuple[Key, int, OccPhase]           # (Key, InstanceId, Phase)
SyncGroup = tuple[SyncDomainKind, int, int, int]  # (domain, channel, epoch, group_id)


class TileMorphismError(ValueError):
    """Raised when a TileMorphism or ScheduledTileMorphism violates an algebraic law."""


class VisibilityScope(str, Enum):
    THREAD = "thread"
    THREADGROUP = "threadgroup"
    DEVICE = "device"
    SYSTEM = "system"
    FABRIC = "fabric"


@dataclass(frozen=True)
class Locus:
    node_id: int
    device_id: int
    engine: EngineKind = "COMPUTE_CU"
    space: MemSpace = "HBM_UNIFIED"


@dataclass(frozen=True)
class TileIndexSpace:
    """Finite typed tile lattice I = disjoint_union_s prod_a [0, E_{s,a})."""

    axes: tuple[str, ...]
    strata_extents: tuple[tuple[int, ...], ...]
    tile_shape: tuple[int, ...]
    valid_lanes: Callable[[Coord], tuple[tuple[int, int], ...]] | None = None
    indirect_pullback: IndirectTileDomain | None = None

    def __post_init__(self) -> None:
        if not self.strata_extents:
            raise TileMorphismError("TileIndexSpace requires at least one stratum")
        n_ax = len(self.axes)
        for ex in self.strata_extents:
            if len(ex) != n_ax or any(int(d) < 0 for d in ex):
                raise TileMorphismError(f"Stratum extent {ex!r} incompatible with axes {self.axes!r}")

    def total_tiles(self) -> int:
        return sum(int(math.prod(max(0, int(d)) for d in ex)) for ex in self.strata_extents)

    def iter_coords(self) -> tuple[Coord, ...]:
        out: list[Coord] = []
        for s_idx, ex in enumerate(self.strata_extents):
            if any(int(d) <= 0 for d in ex):
                continue
            cur: list[Coord] = [(s_idx,)]
            for dim in ex:
                cur = [(*prefix, c) for prefix in cur for c in range(int(dim))]
            out.extend(cur)
        return tuple(out)


@dataclass(frozen=True)
class TileFiberState:
    """Complete representation sheaf value at a tile key."""

    frame: AlgebraicFrame = IDENTITY_FRAME
    codec: CodecExpr = ATOM_WIRE_BF16
    layout: LayoutMorphism = field(default_factory=lambda: LayoutMorphism((1,), (1,), 2))
    numerics_tag: str = "bounded_rounding"


@dataclass(frozen=True)
class DistributedTileSet:
    """Object in the category of distributed, framed, coded tile sets."""

    spaces: Mapping[tuple[int, str], TileIndexSpace]
    states: Mapping[Key, TileFiberState]
    owners: Mapping[Key, frozenset[Locus]]
    default_state: TileFiberState = field(default_factory=TileFiberState)

    def state_of(self, key: Key) -> TileFiberState:
        return self.states.get(key, self.default_state)

    def owners_of(self, key: Key) -> frozenset[Locus]:
        return self.owners.get(key, frozenset())

    def all_keys(self) -> tuple[Key, ...]:
        keys: list[Key] = []
        for (ver, port), sp in self.spaces.items():
            for coord in sp.iter_coords():
                keys.append((ver, port, coord))
        return tuple(keys)


@dataclass(frozen=True)
class MonoidSpecLaw(Generic[S]):
    """Algebraic reduction monoid with explicit structural law witness."""

    combine_ir: MonoidCombineIR
    is_associative: bool = True
    is_commutative: bool = True
    requires_contiguous_intervals: bool = False
    error_witness: ErrorCertificate = field(default_factory=ErrorCertificate.identity)

    def __post_init__(self) -> None:
        if int(self.combine_ir.alg_class) == ALG_C2_INTERVAL:
            object.__setattr__(self, "requires_contiguous_intervals", True)
            object.__setattr__(self, "is_commutative", False)

    @classmethod
    def from_combine_ir(
        cls, combine_ir: MonoidCombineIR, *, error_witness: ErrorCertificate | None = None
    ) -> MonoidSpecLaw[Any]:
        is_c2 = int(combine_ir.alg_class) == ALG_C2_INTERVAL
        return cls(
            combine_ir=combine_ir,
            is_associative=bool(combine_ir.is_associative),
            is_commutative=bool(combine_ir.is_commutative) and not is_c2,
            requires_contiguous_intervals=is_c2,
            error_witness=error_witness or ErrorCertificate.identity(),
        )


@dataclass(frozen=True)
class Term(Generic[S]):
    """One leaf occurrence contributing to an output fiber (retains multiplicity)."""

    occurrence: str
    reads: tuple[Key, ...]
    lift_op: str = "identity"
    valid: AffineGuard = field(default_factory=AffineGuard.always_true)
    interval: tuple[int, int] | None = None


@dataclass(frozen=True)
class Fiber(Generic[S]):
    """Reduction fiber F_u = pi^{-1}(u): ordered or unordered terms folded by monoid."""

    terms: tuple[Term[S], ...]
    order: tuple[tuple[str, str], ...] = ()
    monoid: MonoidSpecLaw[S] | None = None
    finish_op: str = "identity"

    def read_keys(self) -> tuple[Key, ...]:
        return tuple(k for t in self.terms for k in t.reads)


@dataclass(frozen=True)
class RegionEffects:
    reads: frozenset[Key] = frozenset()
    writes: frozenset[Key] = frozenset()
    mutates: frozenset[Key] = frozenset()
    external_tokens: frozenset[str] = frozenset()

    def compose(self, other: RegionEffects) -> RegionEffects:
        return RegionEffects(
            reads=self.reads | other.reads,
            writes=self.writes | other.writes,
            mutates=self.mutates | other.mutates,
            external_tokens=self.external_tokens | other.external_tokens,
        )


@dataclass(frozen=True)
class TileMorphism:
    """Semantic morphism F: dom -> cod over distributed tile sets."""

    name: str
    dom: DistributedTileSet
    cod: DistributedTileSet
    fibers: Mapping[Key, Fiber[Any]]
    internal_keys: tuple[Key, ...] = ()
    effects: RegionEffects = field(default_factory=RegionEffects)

    def direct_causality(self) -> dict[Key, frozenset[Key]]:
        return {o: frozenset(fib.read_keys()) for o, fib in self.fibers.items()}

    def boundary_causality(self) -> dict[Key, frozenset[Key]]:
        """Exact reachability relation D subset cod x dom through internal keys."""
        dom_keys = set(self.dom.all_keys()) | {
            k for fib in self.fibers.values() for k in fib.read_keys() if k not in self.fibers
        }
        memo: dict[Key, frozenset[Key]] = {}

        def _reach(k: Key, stack: frozenset[Key]) -> frozenset[Key]:
            if k in memo:
                return memo[k]
            if k in stack:
                raise TileMorphismError(f"Cycle detected in TileMorphism {self.name!r} at {k!r}")
            fib = self.fibers.get(k)
            if fib is None:
                res = frozenset({k}) if k in dom_keys else frozenset()
                memo[k] = res
                return res
            acc: set[Key] = set()
            nxt = stack | {k}
            for rk in fib.read_keys():
                if rk in self.fibers:
                    acc.update(_reach(rk, nxt))
                else:
                    acc.add(rk)
            memo[k] = frozenset(acc)
            return memo[k]

        return {o: _reach(o, frozenset()) for o in self.cod.all_keys() if o in self.fibers}


@dataclass(frozen=True)
class Hop:
    src: Locus
    dst: Locus
    link_id: str
    wire_codec: CodecExpr = ATOM_WIRE_BF16
    wire_layout: LayoutMorphism = field(default_factory=lambda: LayoutMorphism((1,), (1,), 2))
    vc_id: int = 0
    completion_scope: VisibilityScope = VisibilityScope.FABRIC
    is_reversed: bool = False


@dataclass(frozen=True)
class FoldVertex:
    locus: Locus
    monoid: MonoidSpecLaw[Any]
    state: TileFiberState
    input_intervals: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class RoutingHypergraph:
    """Directed Steiner reduction/multicast hypergraph R_u for fiber F_u."""

    sources: tuple[tuple[Occ, Locus], ...]
    sinks: tuple[tuple[Occ, Locus], ...]
    hops: tuple[Hop, ...] = ()
    fold_vertices: tuple[FoldVertex, ...] = ()


@dataclass(frozen=True)
class PhysicalRegion:
    region_id: str
    offset_bytes: int
    size_bytes: int
    version: int = 0


@dataclass(frozen=True)
class Placement:
    at: Mapping[Occ, Locus]
    routes: Mapping[Key, RoutingHypergraph]
    layout: Mapping[Occ, LayoutMorphism]
    allocation: Mapping[Occ, PhysicalRegion] = field(default_factory=dict)


@dataclass(frozen=True)
class Traversal:
    """Bijection sigma: Occ -> range(|I|) + per-occurrence engine issue metadata."""

    rank: Mapping[Occ, int]
    issue: Mapping[Occ, tuple[EngineKind, int]] = field(default_factory=dict)

    def inverse_order(self) -> tuple[Occ, ...]:
        return tuple(occ for occ, _ in sorted(self.rank.items(), key=lambda kv: kv[1]))


@dataclass(frozen=True)
class Synchronization:
    """Sync quotient q: Occ ->> G, poset edges, waits, visibility, and page retirements."""

    group: Mapping[Occ, SyncGroup]
    quotient_dag: tuple[tuple[SyncGroup, SyncGroup], ...] = ()
    waits: tuple[tuple[Occ, SyncGroup], ...] = ()
    scope: Mapping[SyncGroup, VisibilityScope] = field(default_factory=dict)
    retire_after: tuple[tuple[tuple[str, int], SyncGroup], ...] = ()

    def fiber_cardinality(self, g: SyncGroup) -> int:
        return sum(1 for grp in self.group.values() if grp == g)


@dataclass(frozen=True)
class ScheduledTileMorphism:
    morphism: TileMorphism
    placement: Placement
    traversal: Traversal
    sync: Synchronization
    occ_deps: tuple[tuple[Occ, Occ], ...] = ()
    reindex: Mapping[tuple[Occ, Occ], Callable[[Coord], Coord]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Composition & Algebraic Law Verification
# ---------------------------------------------------------------------------


def compose_tile_morphisms(f1: TileMorphism, f2: TileMorphism, *, name: str | None = None) -> TileMorphism:
    """Functorial composition F2 o F1 preserving causality, multiplicity, and effects."""
    if set(f1.cod.spaces.keys()) != set(f2.dom.spaces.keys()):
        raise TileMorphismError(
            f"Port isomorphism mismatch composing {f1.name!r} -> {f2.name!r}: "
            f"cod={sorted(f1.cod.spaces.keys())!r} vs dom={sorted(f2.dom.spaces.keys())!r}"
        )
    for port in f1.cod.spaces:
        sp1, sp2 = f1.cod.spaces[port], f2.dom.spaces[port]
        if (
            sp1.axes != sp2.axes
            or sp1.strata_extents != sp2.strata_extents
            or sp1.tile_shape != sp2.tile_shape
            or sp1.indirect_pullback != sp2.indirect_pullback
        ):
            raise TileMorphismError(f"TileIndexSpace mismatch at seam port {port!r}")
        if (sp1.valid_lanes is None) != (sp2.valid_lanes is None):
            raise TileMorphismError(f"valid_lanes presence mismatch at seam port {port!r}")
        if sp1.valid_lanes is not None and sp2.valid_lanes is not None:
            for c in sp1.iter_coords():
                if sp1.valid_lanes(c) != sp2.valid_lanes(c):
                    raise TileMorphismError(f"valid_lanes mismatch at seam port {port!r} coord {c!r}")
    for key in f2.dom.all_keys():
        s1, s2 = f1.cod.state_of(key), f2.dom.state_of(key)
        if s1.frame != s2.frame or s1.codec != s2.codec or s1.layout != s2.layout or s1.numerics_tag != s2.numerics_tag:
            raise TileMorphismError(f"TileFiberState mismatch at seam key {key!r}: {s1} vs {s2}")

    # Preserve internal producer keys; alpha-rename private f1 keys colliding with f2 outputs,
    # and alpha-rename private f2 keys colliding with f1 fibers, inputs, internal_keys, reads, OR effect keys.
    seam_keys = set(f1.cod.all_keys())
    f1_dom_keys = set(f1.dom.all_keys())
    f2_cod_keys = set(f2.cod.all_keys())
    f1_eff_keys = f1.effects.reads | f1.effects.writes | f1.effects.mutates
    f2_eff_keys = f2.effects.reads | f2.effects.writes | f2.effects.mutates
    f1_raw_occupied = (
        set(f1.fibers)
        | f1_dom_keys
        | set(f1.internal_keys)
        | {r for fib in f1.fibers.values() for r in fib.read_keys()}
        | f1_eff_keys
    )
    used_versions = (
        {k[0] for k in (f1_raw_occupied | f2_eff_keys | f2_cod_keys)}
        | {k[0] for k in f2.fibers}
        | {k[0] for k in f2.internal_keys}
    )
    next_ver = (max(used_versions) + 1) if used_versions else 1
    f1_private_keys = (set(f1.fibers) | set(f1.internal_keys)) - f1_dom_keys - seam_keys
    rename_f1: dict[Key, Key] = {}
    for k in dict.fromkeys((*f2_cod_keys, *f2_eff_keys)):
        if k in f1_raw_occupied:
            if k in f2_cod_keys and (k in f1_dom_keys or k in seam_keys):
                raise TileMorphismError(f"Output key collision {k!r} in composition {f1.name!r} -> {f2.name!r}")
            if k in f1_private_keys:
                new_k1: Key = (next_ver, k[1], k[2])
                next_ver += 1
                rename_f1[k] = new_k1

    def _remap_f1(k: Key) -> Key:
        return rename_f1.get(k, k)

    merged_fibers: dict[Key, Fiber[Any]] = {}
    for k, fib in f1.fibers.items():
        rk = _remap_f1(k)
        new_terms = tuple(replace(t, reads=tuple(_remap_f1(r) for r in t.reads)) for t in fib.terms)
        merged_fibers[rk] = replace(fib, terms=new_terms)
    f1_eff = RegionEffects(
        reads=frozenset(_remap_f1(k) for k in f1.effects.reads),
        writes=frozenset(_remap_f1(k) for k in f1.effects.writes),
        mutates=frozenset(_remap_f1(k) for k in f1.effects.mutates),
        external_tokens=f1.effects.external_tokens,
    )
    f1_internal_remapped = tuple(_remap_f1(k) for k in f1.internal_keys)
    f1_eff_remapped = f1_eff.reads | f1_eff.writes | f1_eff.mutates
    f1_occupied = (
        set(merged_fibers)
        | f1_dom_keys
        | set(f1_internal_remapped)
        | {r for fib in merged_fibers.values() for r in fib.read_keys()}
        | f1_eff_remapped
    )
    rename_f2: dict[Key, Key] = {}
    for k in dict.fromkeys((*f2.fibers.keys(), *f2.internal_keys)):
        if k in f1_occupied:
            if k in f2_cod_keys:
                raise TileMorphismError(f"Output key collision {k!r} in composition {f1.name!r} -> {f2.name!r}")
            new_k: Key = (next_ver, k[1], k[2])
            next_ver += 1
            rename_f2[k] = new_k

    def _remap_key(k: Key) -> Key:
        return rename_f2.get(k, k)

    for k, fib in f2.fibers.items():
        rk = _remap_key(k)
        new_terms = tuple(
            replace(t, reads=tuple(_remap_key(r) for r in t.reads))
            for t in fib.terms
        )
        merged_fibers[rk] = replace(fib, terms=new_terms)
    f2_eff = RegionEffects(
        reads=frozenset(_remap_key(k) for k in f2.effects.reads),
        writes=frozenset(_remap_key(k) for k in f2.effects.writes),
        mutates=frozenset(_remap_key(k) for k in f2.effects.mutates),
        external_tokens=f2.effects.external_tokens,
    )
    internal = tuple(dict.fromkeys((*f1_internal_remapped, *seam_keys, *(_remap_key(k) for k in f2.internal_keys))))
    return TileMorphism(
        name=name or f"({f2.name} o {f1.name})",
        dom=f1.dom,
        cod=f2.cod,
        fibers=merged_fibers,
        internal_keys=internal,
        effects=f1_eff.compose(f2_eff),
    )


def verify_zero_copy_swizzle_compatibility(
    prod_layout: LayoutMorphism,
    cons_layout: LayoutMorphism,
    sample_coords: Sequence[Coord],
    reindex: Callable[[Coord], Coord] | None = None,
) -> bool:
    """Law: addr_cons(j) == addr_prod(r(j)) for every valid lane coordinate j."""
    fn = reindex or (lambda c: c)
    return all(cons_layout.physical_byte_offset(c) == prod_layout.physical_byte_offset(fn(c)) for c in sample_coords)


def _is_acyclic(edges: Sequence[tuple[Any, Any]]) -> bool:
    adj: dict[Any, list[Any]] = {}
    indeg: dict[Any, int] = {}
    for u, v in edges:
        if u == v:
            return False
        adj.setdefault(u, []).append(v)
        indeg.setdefault(u, 0)
        indeg[v] = indeg.get(v, 0) + 1
    q = deque(n for n, d in indeg.items() if d == 0)
    visited = 0
    while q:
        cur = q.popleft()
        visited += 1
        for nxt in adj.get(cur, ()):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    return visited == len(indeg)


def verify_scheduled_tile_morphism(sched: ScheduledTileMorphism) -> None:
    """Verify all six load-bearing algebraic laws on a ScheduledTileMorphism."""
    m, loc, sigma, sync = sched.morphism, sched.placement, sched.traversal, sched.sync
    occs = set(loc.at.keys())

    # 1. Traversal bijection sigma: I -> range(|I|)
    if set(sigma.rank.keys()) != occs:
        raise TileMorphismError("Traversal sigma domain does not match realized occurrence set")
    ranks = sorted(sigma.rank.values())
    if ranks != list(range(len(occs))):
        raise TileMorphismError("Traversal sigma is not a bijection onto range(|I|)")

    # 2. Causal monotonicity per locus & 4. Cross-engine quotient separation
    q_edges = set(sync.quotient_dag)
    # Transitive reachability in quotient_dag
    q_adj: dict[SyncGroup, set[SyncGroup]] = {}
    for ga, gb in q_edges:
        q_adj.setdefault(ga, set()).add(gb)

    def _q_reaches(src_g: SyncGroup, dst_g: SyncGroup) -> bool:
        if src_g == dst_g:
            return False
        seen = {src_g}
        dq = deque([src_g])
        while dq:
            cur = dq.popleft()
            for nxt in q_adj.get(cur, ()):
                if nxt == dst_g:
                    return True
                if nxt not in seen:
                    seen.add(nxt)
                    dq.append(nxt)
        return False

    for a, b in sched.occ_deps:
        if a not in occs or b not in occs:
            raise TileMorphismError(f"Dependency references unknown occurrence: {(a, b)!r}")
        la, lb = loc.at[a], loc.at[b]
        if la == lb and sigma.rank[a] >= sigma.rank[b]:
            raise TileMorphismError(f"Causal monotonicity violated on {la}: sigma({a})={sigma.rank[a]} >= sigma({b})={sigma.rank[b]}")
        if la.engine != lb.engine or la.node_id != lb.node_id or la.device_id != lb.device_id:
            ga_opt, gb_opt = sync.group.get(a), sync.group.get(b)
            if ga_opt is None or gb_opt is None or not _q_reaches(ga_opt, gb_opt):
                raise TileMorphismError(f"Cross-engine/rank dependency {a!r} -> {b!r} not separated in quotient DAG")

    # 3. Monoid-class fiber well-formedness & interior-hop codec homomorphism
    for key, rhg in loc.routes.items():
        fib = m.fibers.get(key)
        fib_mon_ir = fib.monoid.combine_ir if (fib is not None and fib.monoid is not None) else None
        for hop in rhg.hops:
            if fib_mon_ir is not None and not is_homomorphic_for_monoid(hop.wire_codec, fib_mon_ir):
                raise TileMorphismError(
                    f"Hop {hop.link_id!r} for {key!r} violates codec-monoid homomorphism "
                    f"({hop.wire_codec.label()} vs {classify_monoid_algebra(fib_mon_ir).canonical_name})"
                )
        for fv in rhg.fold_vertices:
            if fib_mon_ir is not None and fv.monoid.combine_ir != fib_mon_ir:
                raise TileMorphismError(
                    f"Fold vertex at {fv.locus} for {key!r} declares monoid "
                    f"{classify_monoid_algebra(fv.monoid.combine_ir).canonical_name!r} "
                    f"mismatched with fiber monoid {classify_monoid_algebra(fib_mon_ir).canonical_name!r}"
                )
            if not fv.monoid.is_associative:
                raise TileMorphismError(f"Non-associative fold vertex at {fv.locus} for {key!r} is illegal")
            if not is_homomorphic_for_monoid(fv.state.codec, fv.monoid.combine_ir):
                raise TileMorphismError(
                    f"Interior fold vertex at {fv.locus} for {key!r} violates codec-monoid homomorphism "
                    f"({fv.state.codec.label()} vs {classify_monoid_algebra(fv.monoid.combine_ir).canonical_name})"
                )
            if fv.monoid.requires_contiguous_intervals or int(fv.monoid.combine_ir.alg_class) == ALG_C2_INTERVAL:
                if not fv.input_intervals:
                    raise TileMorphismError(f"C2 interval fold at {fv.locus} for {key!r} missing required input_intervals")
                for iv in fv.input_intervals:
                    if int(iv[0]) >= int(iv[1]):
                        raise TileMorphismError(
                            f"C2 interval fold at {fv.locus} for {key!r} has empty or reversed interval {iv}"
                        )
                for iv_a, iv_b in zip(fv.input_intervals, fv.input_intervals[1:]):
                    if iv_a[1] != iv_b[0]:
                        raise TileMorphismError(
                            f"C2 interval fold at {fv.locus} for {key!r} combines non-adjacent intervals {iv_a} and {iv_b}"
                        )

    # 6. Zero-copy swizzle-address compatibility for same-region producer -> consumer deps
    for a, b in sched.occ_deps:
        ra, rb = loc.allocation.get(a), loc.allocation.get(b)
        la_m, lb_m = loc.layout.get(a), loc.layout.get(b)
        if ra is not None and rb is not None and ra == rb and la_m is not None and lb_m is not None:
            rfn = sched.reindex.get((a, b))
            if rfn is None and lb_m.shape != la_m.shape:
                raise TileMorphismError(f"Zero-copy shape mismatch between {a!r} ({la_m.shape}) and {b!r} ({lb_m.shape})")
            coords: list[Coord] = [()]
            for dim in lb_m.shape:
                coords = [(*p, i) for p in coords for i in range(max(1, int(dim)))]
            if not verify_zero_copy_swizzle_compatibility(la_m, lb_m, coords, reindex=rfn):
                raise TileMorphismError(f"Zero-copy swizzle mismatch between {a!r} and {b!r} on shared region {ra!r}")

    # 5. Acyclicity of combined wait + quotient + allocation-reuse graph
    graph_edges: list[tuple[Any, Any]] = [(("G", ga), ("G", gb)) for ga, gb in sync.quotient_dag]
    for occ, grp in sync.group.items():
        graph_edges.append((("O", occ), ("G", grp)))
    for occ, wait_grp in sync.waits:
        graph_edges.append((("G", wait_grp), ("O", occ)))
    for occ_a, occ_b in sched.occ_deps:
        graph_edges.append((("O", occ_a), ("O", occ_b)))
    # Resource reuse: any occurrence allocated to region (id, ver + 1) waits on retire_after((id, ver))
    by_reg_ver: dict[tuple[str, int], list[Occ]] = {}
    for occ, reg in loc.allocation.items():
        by_reg_ver.setdefault((reg.region_id, reg.version), []).append(occ)
    for (rid, ver), ret_grp in sync.retire_after:
        for nxt_occ in by_reg_ver.get((rid, ver + 1), ()):
            graph_edges.append((("G", ret_grp), ("O", nxt_occ)))
    if not _is_acyclic(graph_edges):
        raise TileMorphismError(f"Synchronization/retirement cycle detected in ScheduledTileMorphism {m.name!r}")


# ---------------------------------------------------------------------------
# Joint Lexicographic Swizzle-Quotient Traversal & Exact Projections
# ---------------------------------------------------------------------------


def _hilbert_2d_index(x: int, y: int, order: int) -> int:
    """Exact 2D Hilbert curve index for coordinates in [0, 2^order)^2."""
    d, s = 0, 1 << max(0, order - 1)
    cx, cy = int(x), int(y)
    while s > 0:
        rx = 1 if (cx & s) else 0
        ry = 1 if (cy & s) else 0
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                cx = (s - 1) - cx
                cy = (s - 1) - cy
            cx, cy = cy, cx
        s >>= 1
    return d


def build_lex_swizzled_traversal(
    occs: Sequence[Occ],
    *,
    fission_epoch: Callable[[Occ], int],
    quotient: Mapping[Occ, SyncGroup],
    tile_xy: Callable[[Occ], tuple[int, int]],
    k_order: Callable[[Occ], int] | None = None,
    issue_of: Callable[[Occ], tuple[EngineKind, int]] | None = None,
) -> Traversal:
    """Build causal bijection sigma = rank(phi_cache, q, hilbert_2d_within_fiber, k_order).

    - When |G| == 1 (local GEMM), reduces to full-grid 2D Hilbert L2/SLC swizzle.
    - When |G| > 1 (distributed release), swizzles 2D tiles strictly INSIDE each release
      fiber q^{-1}(g) so epoch g=0 completes in O(|I|/|G|) without release starvation.
    - Leading fission_epoch phi_cache lowers cache-bounded outer fission directly into sigma.
    """
    k_fn = k_order or (lambda _o: 0)
    # Normalize per-fiber local coordinates for tight Hilbert order inside each q-fiber
    min_xy: dict[SyncGroup | None, tuple[int, int]] = {}
    max_xy: dict[SyncGroup | None, tuple[int, int]] = {}
    for o in occs:
        g = quotient.get(o)
        x, y = tile_xy(o)
        if g not in min_xy:
            min_xy[g] = (x, y)
            max_xy[g] = (x, y)
        else:
            min_xy[g] = (min(min_xy[g][0], x), min(min_xy[g][1], y))
            max_xy[g] = (max(max_xy[g][0], x), max(max_xy[g][1], y))
    fiber_ord: dict[SyncGroup | None, int] = {}
    for g, (x0, y0) in min_xy.items():
        span = max(1, max_xy[g][0] - x0 + 1, max_xy[g][1] - y0 + 1)
        fiber_ord[g] = max(1, int(math.ceil(math.log2(span))))

    def _sort_key(o: Occ) -> tuple[Any, ...]:
        g = quotient.get(o)
        x, y = tile_xy(o)
        x0, y0 = min_xy[g]
        g_key = (g[0].value, g[1], g[2], g[3]) if g is not None else ("", 0, 0, 0)
        return (int(fission_epoch(o)), g_key, _hilbert_2d_index(x - x0, y - y0, fiber_ord[g]), int(k_fn(o)), o)

    ordered = sorted(occs, key=_sort_key)
    rank = {o: idx for idx, o in enumerate(ordered)}
    issue = {o: issue_of(o) for o in ordered} if issue_of is not None else {}
    return Traversal(rank=rank, issue=issue)


def solve_quotient_blocks_2d(
    m_tiles: int,
    n_tiles: int,
    *,
    target_groups: int,
    prefer_axis: Literal["auto", "row", "col", "2d"] = "auto",
) -> tuple[int, int, Callable[[int, int], int]]:
    """General 2D tile-block quotient q: [0, m_tiles) x [0, n_tiles) ->> [0, G).

    Exact projections:
    - prefer_axis='row' -> 1D row strips (never collapses on n_tiles == 1).
    - prefer_axis='col' -> 1D col strips (works even when m_tiles == 1!).
    - prefer_axis='2d' / 'auto' -> balanced 2D blocks minimizing perimeter / L2 miss rate.
    """
    mt, nt = max(1, int(m_tiles)), max(1, int(n_tiles))
    g_req = max(1, min(int(target_groups), mt * nt))
    if prefer_axis == "row":
        gm, gn = min(g_req, mt), 1
    elif prefer_axis == "col":
        gm, gn = 1, min(g_req, nt)
    else:
        best: tuple[float, int, int] | None = None
        for cand_m in range(1, min(g_req, mt) + 1):
            cand_n = max(1, min(nt, g_req // cand_m))
            prod = cand_m * cand_n
            if prod <= 0:
                continue
            # Prefer hitting target group count while keeping block aspect ratio close to square
            bm, bn = mt / cand_m, nt / cand_n
            score = abs(prod - g_req) * 100.0 + (bm + bn)
            if best is None or score < best[0]:
                best = (score, cand_m, cand_n)
        _, gm, gn = best or (0.0, 1, 1)
    sm = max(1, (mt + gm - 1) // gm)
    sn = max(1, (nt + gn - 1) // gn)

    def _q(tm: int, tn: int) -> int:
        return min(gm - 1, max(0, tm) // sm) * gn + min(gn - 1, max(0, tn) // sn)

    return gm, gn, _q


def _swap_hop_link_id_unordered(link_id: str, sn: int, dn: int, sg: int, dg: int) -> str:
    """Symmetric single-step directional token swap depending ONLY on unordered ``{(sn,sg),(dn,dg)}``."""
    a_n, b_n = (sn, dn) if sn <= dn else (dn, sn)
    a_g, b_g = (sg, dg) if sg <= dg else (dg, sg)
    pats: list[tuple[str, str]] = []
    if a_n != b_n:
        pats.extend((
            (f"_n{a_n}_to_n{b_n}", f"_n{b_n}_to_n{a_n}"),
            (f"n{a_n}_to_n{b_n}", f"n{b_n}_to_n{a_n}"),
            (f"_r{a_n}_to_r{b_n}", f"_r{b_n}_to_r{a_n}"),
            (f"r{a_n}_to_r{b_n}", f"r{b_n}_to_r{a_n}"),
            (f"_{a_n}_{b_n}", f"_{b_n}_{a_n}"),
        ))
    if a_g != b_g:
        pats.append((f"_g{a_g}_to_g{b_g}", f"_g{b_g}_to_g{a_g}"))
    for lo, hi in pats:
        if link_id.count(lo) + link_id.count(hi) == 1:
            return link_id.replace(lo, hi, 1) if lo in link_id else link_id.replace(hi, lo, 1)
    return link_id


def _reverse_hop_link_id(link_id: str, src: Locus, dst: Locus) -> str:
    """Exact involution on ALL strings ``Sigma*`` for every ``(src, dst)`` pair.

    Because ``g = _swap_hop_link_id_unordered`` depends only on the unordered pair
    ``{src, dst}``, returning ``g(s)`` iff ``g(g(s)) == s`` (else ``s``) guarantees
    ``_reverse_hop_link_id(_reverse_hop_link_id(s, src, dst), dst, src) == s`` universally.
    """
    if not link_id or (src.node_id == dst.node_id and src.device_id == dst.device_id):
        return link_id
    sn, dn, sg, dg = int(src.node_id), int(dst.node_id), int(src.device_id), int(dst.device_id)
    cand = _swap_hop_link_id_unordered(link_id, sn, dn, sg, dg)
    if cand != link_id and _swap_hop_link_id_unordered(cand, sn, dn, sg, dg) == link_id:
        return cand
    return link_id


def adjoint_routing_hypergraph(
    rhg: RoutingHypergraph,
    *,
    wire_codec_adjoint: Callable[[CodecExpr], CodecExpr] | None = None,
) -> RoutingHypergraph:
    """Contravariant dagger functor on a distributed ``RoutingHypergraph``.

    Swaps sources <-> sinks, reverses every directed ``Hop`` (preserving link identity
    direction reversal via ``is_reversed`` and transforming ``wire_codec`` via
    ``adjoint_codec_expr``), and reverses interval order on non-commutative C2
    ``FoldVertex`` reductions.
    """
    adj_c = wire_codec_adjoint or adjoint_codec_expr
    adj_hops = tuple(
        Hop(
            src=h.dst,
            dst=h.src,
            link_id=_reverse_hop_link_id(h.link_id, h.src, h.dst),
            wire_codec=adj_c(h.wire_codec),
            wire_layout=h.wire_layout,
            vc_id=h.vc_id,
            completion_scope=h.completion_scope,
            is_reversed=not h.is_reversed,
        )
        for h in reversed(rhg.hops)
    )
    adj_folds = tuple(
        FoldVertex(
            locus=fv.locus,
            monoid=fv.monoid,
            state=replace(fv.state, codec=adj_c(fv.state.codec)),
            input_intervals=(
                tuple(reversed(fv.input_intervals))
                if fv.monoid.requires_contiguous_intervals
                else fv.input_intervals
            ),
        )
        for fv in reversed(rhg.fold_vertices)
    )
    return RoutingHypergraph(
        sources=rhg.sinks,
        sinks=rhg.sources,
        hops=adj_hops,
        fold_vertices=adj_folds,
    )


def build_collective_routing_hypergraph(
    collective_kind: str,
    participants: Sequence[Locus],
    *,
    wire_codec: CodecExpr = ATOM_WIRE_BF16,
    wire_layout: LayoutMorphism | None = None,
    monoid: MonoidSpecLaw[Any] | None = None,
    frame: AlgebraicFrame = IDENTITY_FRAME,
    root_rank: int | None = None,
    scan_direction: str = "forward",
    src_rank: int = 0,
    dst_rank: int = 1,
    port_name: str = "transfer",
) -> RoutingHypergraph:
    """Construct the full multi-rank ``RoutingHypergraph`` across all ``W`` participants."""
    loci = tuple(participants) if participants else (Locus(0, 0),)
    ws = len(loci)
    lay = wire_layout or LayoutMorphism((1,), (1,), 2)
    ck = str(collective_kind).strip().lower()
    rr = int(root_rank) % ws if (root_rank is not None and ws > 0) else 0
    sr = int(src_rank) % ws if ws > 0 else 0
    dr = int(dst_rank) % ws if ws > 0 else 0

    def _occ(r: int, phase: OccPhase) -> Occ:
        return ((0, port_name, (r,)), 0, phase)

    def _hop(u: int, v: int, vc: int = 0) -> Hop:
        return Hop(
            src=loci[u],
            dst=loci[v],
            link_id=f"{ck}_r{u}_to_r{v}",
            wire_codec=wire_codec,
            wire_layout=lay,
            vc_id=vc & 0xFF,
            completion_scope=VisibilityScope.FABRIC,
        )

    fstate = TileFiberState(frame=frame, codec=wire_codec, layout=lay)
    sources: tuple[tuple[Occ, Locus], ...] = ()
    sinks: tuple[tuple[Occ, Locus], ...] = ()
    hops: list[Hop] = []
    folds: list[FoldVertex] = []
    if ws <= 1:
        sources = ((_occ(0, "hop_tx"), loci[0]),)
        sinks = ((_occ(0, "hop_rx"), loci[0]),)
    elif ck == "p2p":
        sources = ((_occ(sr, "hop_tx"), loci[sr]),)
        sinks = ((_occ(dr, "hop_rx"), loci[dr]),)
        if sr != dr:
            hops.append(_hop(sr, dr, 0))
    elif ck == "broadcast":
        sources = ((_occ(rr, "hop_tx"), loci[rr]),)
        sinks = tuple((_occ(r, "hop_rx"), loci[r]) for r in range(ws))
        for r in range(ws):
            if r != rr:
                hops.append(_hop(rr, r, r))
    elif ck in ("all_reduce", "allreduce", "allreduce_sum") and root_rank is not None:
        sources = tuple((_occ(r, "hop_tx"), loci[r]) for r in range(ws))
        sinks = ((_occ(rr, "hop_rx"), loci[rr]),)
        for r in range(ws):
            if r != rr:
                hops.append(_hop(r, rr, r))
        if monoid is not None:
            folds.append(FoldVertex(loci[rr], monoid, fstate))
    elif ck in ("affine_scan", "c2_affine_scan", "affine_scan_fwd", "affine_scan_rev", "matrix_scan", "c2_matrix_scan", "matrix_scan_fwd", "matrix_scan_rev"):
        is_rev = ck.endswith("_rev") or (not ck.endswith("_fwd") and str(scan_direction).strip().lower() == "reverse")
        sources = tuple((_occ(r, "hop_tx"), loci[r]) for r in range(ws))
        sinks = tuple((_occ(r, "hop_rx"), loci[r]) for r in range(ws))
        stride = 1
        rnd = 0
        while stride < ws:
            for idx in range(ws - stride):
                u, v = (idx + stride, idx) if is_rev else (idx, idx + stride)
                hops.append(_hop(u, v, rnd))
            stride <<= 1
            rnd += 1
        if monoid is not None:
            for r in range(ws):
                ivs = ((r, r + 1), (r + 1, ws)) if is_rev else ((0, r), (r, r + 1))
                folds.append(FoldVertex(loci[r], monoid, fstate, input_intervals=ivs))
    else:
        # Symmetric all-to-all / all_reduce / reduce_scatter / all_gather / online_softmax across ALL W participants
        sources = tuple((_occ(r, "hop_tx"), loci[r]) for r in range(ws))
        sinks = tuple((_occ(r, "hop_rx"), loci[r]) for r in range(ws))
        if ws <= 4 or ck in ("all_to_all", "alltoall", "all_to_all_dispatch", "all_to_all_combine", "ep_dispatch", "ep_combine"):
            for u in range(ws):
                for v in range(ws):
                    if u != v:
                        hops.append(_hop(u, v, u))
        else:
            for u in range(ws):
                hops.append(_hop(u, (u + 1) % ws, u))
        if monoid is not None:
            for r in range(ws):
                folds.append(FoldVertex(loci[r], monoid, fstate))
    return RoutingHypergraph(sources=sources, sinks=sinks, hops=tuple(hops), fold_vertices=tuple(folds))


__all__ = [
    "Coord", "DistributedTileSet", "EngineKind", "Fiber", "FoldVertex", "Hop",
    "Key", "Locus", "MemSpace", "MonoidSpecLaw", "Occ", "OccPhase", "PhysicalRegion",
    "Placement", "RegionEffects", "RoutingHypergraph", "ScheduledTileMorphism",
    "SyncGroup", "Synchronization", "Term", "TileFiberState", "TileIndexSpace",
    "TileMorphism", "TileMorphismError", "Traversal", "VisibilityScope",
    "adjoint_routing_hypergraph", "build_collective_routing_hypergraph",
    "build_lex_swizzled_traversal", "compose_tile_morphisms", "solve_quotient_blocks_2d",
    "verify_scheduled_tile_morphism", "verify_zero_copy_swizzle_compatibility",
]
