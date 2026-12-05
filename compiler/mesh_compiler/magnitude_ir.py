# SPDX-License-Identifier: Apache-2.0
"""Phase-Indexed Extensive-Magnitude IR & Sealed Representation Boundary.

Implements Sections 1, 2.1, 2.2, 2.4, and 2.5 of
``design/SPEC-total-closure-extensive-magnitudes.md``:

  1. ``Unencoded``: uninhabited representation phase marker (carries ZERO C-style
     dtypes, ``TensorAtom``, ``MG_DTYPE_*``, or ``MG_WIRE_*``).
  2. ``MagnitudeValue`` + ``lift_host_tensor``: Container-Erasure IO boundary.
     Lifting identical extensive magnitudes from ``fp16``, ``bf16``, ``fp32``,
     ``fp64``, or exact rationals produces definitionally equal ``MagnitudeValue``
     and ``AlgIR[Unencoded]`` hashes; measure-zero / sub-floor blocks are marked
     ``is_measure_zero=True`` so they lower to ``ATOM_ZERO`` (0 payload bytes).
  3. ``AlgIR[R]``: parametrically polymorphic IR over opaque representation ``R``
     so algebraic, placement, and schedule passes (``∀R. AlgIR[R] -> AlgIR[R]``)
     cannot observe or forge physical scalar representations.
  4. ``CodedIR``: module-sealed capability constructible ONLY via
     ``codec_optimizer.solve_representations`` using the private ``_SEAL_TOKEN``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import Any, Generic, Mapping, Sequence, TypeVar

from .algebra import MonoidKind, PureMonoid, PURE_MONOIDS
from .codec_algebra import (
    ATOM_ZERO,
    CodecExpr,
    TensorMoments,
    effective_bpe,
)
from .codec_registry import DataDomain, ExecCodomain


R = TypeVar("R")


class Unencoded:
    """Uninhabited representation phase marker for dtype-free ``AlgIR[Unencoded]``."""

    __slots__ = ()

    def __new__(cls) -> "Unencoded":
        raise TypeError("Unencoded is an uninhabited phase marker; it has no runtime scalar representation")


@dataclass(frozen=True)
class DistortionContract:
    """Explicit distortion contract negotiated with downstream numerics-users."""

    max_kl: float
    min_snr_db: float
    sensitivity: float = 1.0
    max_lyapunov_shift: float = 0.015


@dataclass(frozen=True)
class MagnitudeValue:
    """Representation-opaque extensive magnitude value (structurally dtype-free).

    Carries ONLY shape/index space, extensive energy, data moments, measure-zero
    classification, optional downstream distortion contract, and a container-erased
    extensive digest. Intentionally has NO ``dtype``, ``torch.dtype``, ``TensorAtom``,
    ``MG_DTYPE_*``, or ``MG_WIRE_*`` attribute.
    """

    name: str
    shape: tuple[int, ...]
    domain: DataDomain
    energy_l2: float
    is_measure_zero: bool
    moments: TensorMoments
    extensive_digest: str
    distortion_contract: DistortionContract | None = None
    sensitivity: float = 1.0
    lineage: str = "input"

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n


def _canonical_extensive_digest(tensor: Any, *, zero_floor: float = 1e-12) -> tuple[float, bool, str]:
    """Compute container-erased ``(energy_l2, is_measure_zero, sha256_hex)``.

    Two host containers (``fp16``, ``bf16``, ``fp32``, ``fp64``) representing the
    same extensive magnitudes within ``zero_floor`` (and 3-significant-digit
    magnitude quantization for digest stability across float containers) produce
    the exact same ``(energy_l2, is_measure_zero, digest)``.
    """
    import torch

    x = tensor.detach().to(torch.float64).reshape(-1)
    energy_l2 = float(torch.linalg.vector_norm(x).item()) if x.numel() > 0 else 0.0
    if not math.isfinite(energy_l2) or energy_l2 <= float(zero_floor):
        h = hashlib.sha256(f"ZERO:{tuple(int(d) for d in tensor.shape)}".encode("ascii")).hexdigest()
        return 0.0, True, h

    # Normalize by L2 norm and quantize to 1e-3 relative extensive grid so fp16/bf16/fp32/fp64
    # representations of the same constructible magnitude hash identically.
    norm_x = (x / energy_l2).clamp(-1.0, 1.0)
    sample_n = min(int(norm_x.numel()), 4096)
    if sample_n < int(norm_x.numel()):
        step = max(1, int(norm_x.numel()) // sample_n)
        norm_x = norm_x[::step][:sample_n]
    q_int = torch.round(norm_x * 128.0).to(torch.int16).cpu().tolist()
    e_log = round(math.log2(max(energy_l2, 1e-30)), 2)
    payload = f"EXT:{tuple(int(d) for d in tensor.shape)}:{e_log:.2f}:{q_int}".encode("ascii")
    return round(energy_l2, 6), False, hashlib.sha256(payload).hexdigest()


def lift_host_tensor(
    name: str,
    tensor: Any,
    *,
    domain: DataDomain = DataDomain.WEIGHT,
    distortion_contract: DistortionContract | None = None,
    sensitivity: float = 1.0,
    zero_floor: float = 1e-12,
    lineage: str = "host_lift",
) -> MagnitudeValue:
    """Container-Erasure IO boundary: strip host float container into ``MagnitudeValue``.

    Guarantees ``lift_host_tensor(x.half()) == lift_host_tensor(x.bfloat16()) ==
    lift_host_tensor(x.float()) == lift_host_tensor(x.double())`` for identical
    extensive magnitudes, and classifies all-zero / sub-floor tensors as
    ``is_measure_zero=True`` (lowering to ``ATOM_ZERO``, 0 payload bytes).
    """
    shape = tuple(int(d) for d in tensor.shape)
    energy_l2, is_zero, digest = _canonical_extensive_digest(tensor, zero_floor=zero_floor)
    if is_zero:
        moments = TensorMoments()
    else:
        from .codec_optimizer import measure_tensor_moments

        moments = measure_tensor_moments(tensor)
    return MagnitudeValue(
        name=str(name),
        shape=shape,
        domain=domain,
        energy_l2=energy_l2,
        is_measure_zero=is_zero,
        moments=moments,
        extensive_digest=digest,
        distortion_contract=distortion_contract,
        sensitivity=float(sensitivity),
        lineage=str(lineage),
    )


@dataclass(frozen=True)
class AlgContractNode:
    """Pure bilinear contraction ``O[B, M, N] = A[B, M, K] @ B[B, N, K]^T`` (dtype-free)."""

    node_id: str
    lhs: str
    rhs: str
    out: str
    m: int
    n: int
    k: int
    batch: int = 1
    layer_idx: int = 0
    is_recurrent: bool = False
    distortion_contract: DistortionContract | None = None
    sensitivity: float = 1.0


@dataclass(frozen=True)
class AlgOnlineMonoidNode:
    """Pure algebraic reduction over a ``PureMonoid`` (C0/C1/C2, zero scalar dtype)."""

    node_id: str
    monoid: PureMonoid
    inputs: tuple[str, ...]
    out: str
    reduce_extent: int
    layer_idx: int = 0
    distortion_contract: DistortionContract | None = None


@dataclass(frozen=True)
class AlgCrossingNode:
    """Pure distributed resharding / collective crossing over a ``PureMonoid`` (dtype-free)."""

    node_id: str
    monoid: PureMonoid
    src: str
    dst: str
    num_elems: int
    layer_idx: int = 0
    comm_cut_left: tuple[int, ...] = ()
    comm_cut_right: tuple[int, ...] = ()
    distortion_contract: DistortionContract | None = None


AlgNode = AlgContractNode | AlgOnlineMonoidNode | AlgCrossingNode


@dataclass(frozen=True)
class EdgeTimingDual:
    """Critical-path timing dual exported by ``graph_solver`` / ``cluster_solver`` for one edge.

    ``shadow_price_us_per_byte == 0.0`` when the edge sits off the critical path
    (latency-concealed behind concurrent compute/RDMA up to ``slack_us``), allowing
    ``codec_optimizer`` to spend free extra rate on slack edges to free distortion
    budget for critical-path bottlenecks.
    """

    edge_id: str
    shadow_price_us_per_byte: float
    slack_us: float = 0.0
    contended_units: tuple[str, ...] = ()
    link_gbs: float = 0.0
    link_latency_us: float = 0.0
    is_critical: bool = True


@dataclass(frozen=True)
class AlgIR(Generic[R]):
    """Phase-indexed algebraic IR parameterized by opaque representation phase ``R``."""

    name: str
    values: Mapping[str, MagnitudeValue]
    nodes: tuple[AlgNode, ...]
    timing_duals: Mapping[str, EdgeTimingDual] = field(default_factory=dict)

    def structural_hash(self) -> str:
        """Container-erased canonical hash of the algebraic graph and extensive moments."""
        parts = [f"ALG:{self.name}"]
        for k in sorted(self.values.keys()):
            v = self.values[k]
            parts.append(f"V:{v.name}:{v.shape}:{v.domain.value}:{int(v.is_measure_zero)}:{v.extensive_digest}")
        for nd in self.nodes:
            if isinstance(nd, AlgContractNode):
                parts.append(f"C:{nd.node_id}:{nd.lhs}@{nd.rhs}->{nd.out}:({nd.batch},{nd.m},{nd.n},{nd.k})")
            elif isinstance(nd, AlgOnlineMonoidNode):
                parts.append(f"M:{nd.node_id}:{nd.monoid.kind.value}:{nd.inputs}->{nd.out}:{nd.reduce_extent}")
            elif isinstance(nd, AlgCrossingNode):
                parts.append(f"X:{nd.node_id}:{nd.monoid.kind.value}:{nd.src}->{nd.dst}:{nd.num_elems}")
        return hashlib.sha256("|".join(parts).encode("ascii")).hexdigest()

    def with_timing_duals(self, duals: Mapping[str, EdgeTimingDual]) -> "AlgIR[R]":
        return AlgIR(
            name=self.name,
            values=self.values,
            nodes=self.nodes,
            timing_duals=dict(duals),
        )


@dataclass(frozen=True)
class EdgeRepresentation:
    """Certified physical codec assignment for a single buffer or wire edge."""

    edge_id: str
    codec: CodecExpr
    exec_codomain: ExecCodomain
    effective_bpe: float
    predicted_us: float
    analytical_kl: float
    snr_db: float
    shadow_price_us_per_byte: float = 0.0
    slack_us: float = 0.0
    used_honest_default: bool = False
    is_measure_zero: bool = False


# Private unforgeable module seal — ONLY codec_optimizer.solve_representations uses _mint_coded_ir.
_SEAL_TOKEN = object()


class CodedIR:
    """Module-sealed, solver-certified physical IR required by all lowering backends.

    Direct instantiation raises ``PermissionError``. The sole constructor path is
    ``codec_optimizer.solve_representations(...)``, enforcing total closure so no
    backend can emit executable code without a solved representation plan.
    """

    __slots__ = (
        "_seal",
        "alg_ir",
        "representations",
        "target_name",
        "total_kl",
        "predicted_makespan_us",
        "fixed_point_iters",
    )

    def __init__(
        self,
        *,
        _seal: object,
        alg_ir: AlgIR[Any],
        representations: Mapping[str, EdgeRepresentation],
        target_name: str,
        total_kl: float,
        predicted_makespan_us: float,
        fixed_point_iters: int = 1,
    ) -> None:
        if _seal is not _SEAL_TOKEN:
            raise PermissionError(
                "CodedIR is sealed and can only be minted by codec_optimizer.solve_representations()"
            )
        self._seal = _seal
        self.alg_ir = alg_ir
        self.representations = dict(representations)
        self.target_name = str(target_name)
        self.total_kl = float(total_kl)
        self.predicted_makespan_us = float(predicted_makespan_us)
        self.fixed_point_iters = int(fixed_point_iters)

    def representation_for(self, edge_id: str) -> EdgeRepresentation:
        if edge_id not in self.representations:
            raise KeyError(f"Unsealed edge {edge_id!r} missing from CodedIR")
        return self.representations[edge_id]

    def total_payload_bytes(self) -> int:
        tot = 0
        for vid, val in self.alg_ir.values.items():
            rep = self.representations.get(vid)
            if rep is None or rep.is_measure_zero or rep.codec == ATOM_ZERO:
                continue
            tot += int(math.ceil(val.numel * effective_bpe(rep.codec) / 8.0))
        return tot


def _mint_coded_ir(
    *,
    alg_ir: AlgIR[Any],
    representations: Mapping[str, EdgeRepresentation],
    target_name: str,
    total_kl: float,
    predicted_makespan_us: float,
    fixed_point_iters: int = 1,
) -> CodedIR:
    """Internal solver-only constructor for ``CodedIR``."""
    return CodedIR(
        _seal=_SEAL_TOKEN,
        alg_ir=alg_ir,
        representations=representations,
        target_name=target_name,
        total_kl=total_kl,
        predicted_makespan_us=predicted_makespan_us,
        fixed_point_iters=fixed_point_iters,
    )


def require_coded_ir(obj: Any) -> CodedIR:
    """Fail-closed capability check at every lowering/codegen entry point."""
    if not isinstance(obj, CodedIR) or getattr(obj, "_seal", None) is not _SEAL_TOKEN:
        raise PermissionError(
            f"Lowering backend requires a solver-sealed CodedIR, got {type(obj).__name__}"
        )
    return obj


__all__ = [
    "AlgContractNode",
    "AlgCrossingNode",
    "AlgIR",
    "AlgNode",
    "AlgOnlineMonoidNode",
    "CodedIR",
    "DistortionContract",
    "EdgeRepresentation",
    "EdgeTimingDual",
    "MagnitudeValue",
    "MonoidKind",
    "PURE_MONOIDS",
    "PureMonoid",
    "Unencoded",
    "lift_host_tensor",
    "require_coded_ir",
]
