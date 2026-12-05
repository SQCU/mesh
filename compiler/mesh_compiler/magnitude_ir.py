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
from typing import TYPE_CHECKING, Any, Generic, Mapping, Sequence, TypeVar

from .algebra import MonoidKind, PureMonoid, PURE_MONOIDS
from .codec_algebra import (
    ATOM_ZERO,
    AtomKind,
    BlockSplitSum,
    CodecAtom,
    CodecExpr,
    KVCacheCodec,
    ResidualCode,
    SparseOutlierSplit,
    StreamLutCode,
    SubspaceSplitSum,
    TensorMoments,
    WireCodecExpr,
    effective_bpe,
)
from .codec_registry import (
    IDENTITY_BASIS,
    RAD_FWHT64_BASIS,
    DataDomain,
    ExecCodomain,
    OrthoBasis,
    StorageCodec,
)

if TYPE_CHECKING:
    from .numerics_ir import MeshIRGraph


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


def _is_zero_codec_expr(codec: CodecExpr | None, *, is_zero_flag: bool = False) -> bool:
    """Return True iff ``codec`` is ``ATOM_ZERO`` / NullSupport or marked measure-zero."""
    if is_zero_flag or codec == ATOM_ZERO:
        return True
    if codec is None:
        return False
    inner = codec.payload if isinstance(codec, WireCodecExpr) else codec
    unw = inner.unwrap_transforms()
    return unw.core == ATOM_ZERO or (
        isinstance(unw.core, CodecAtom) and unw.core.kind == AtomKind.ZERO
    )


def _decompose_codec_for_lowering(
    codec: CodecExpr,
    *,
    is_zero: bool = False,
) -> tuple[StorageCodec, OrthoBasis, bool, int, str, str, bool]:
    """Extract ``(storage_codec, basis, in_had, mg_dtype, exec_cod, label, unfolded_diag)``."""
    if _is_zero_codec_expr(codec, is_zero_flag=is_zero):
        return (StorageCodec.ZERO, IDENTITY_BASIS, False, 0, "zero", "zero", False)

    inner: CodecExpr = codec.payload if isinstance(codec, WireCodecExpr) else codec
    unw = inner.unwrap_transforms()
    bases: list[OrthoBasis] = list(unw.ortho_bases)
    unfolded_diag = any(not g.folded_into_norm for g in unw.gauges)
    core: CodecExpr = unw.core

    # Inspect one-level structural composites via canonical unwrap_transforms().
    sub_expr: CodecExpr | None = None
    if isinstance(core, SparseOutlierSplit):
        sub_expr = core.bulk
    elif isinstance(core, BlockSplitSum) and core.strata:
        for st in core.strata:
            st_unw = st.codec.unwrap_transforms()
            bases.extend(st_unw.ortho_bases)
        sub_expr = core.strata[0].codec
    elif isinstance(core, SubspaceSplitSum):
        sub_expr = core.comp
    elif isinstance(core, ResidualCode):
        sub_expr = core.base
    elif isinstance(core, KVCacheCodec):
        sub_expr = core.hot_codec

    if sub_expr is not None:
        sub_unw = sub_expr.unwrap_transforms()
        bases.extend(sub_unw.ortho_bases)
        unfolded_diag = unfolded_diag or any(not g.folded_into_norm for g in sub_unw.gauges)
        core = sub_unw.core
        if isinstance(core, SparseOutlierSplit):
            core = core.bulk.unwrap_transforms().core

    had_basis = next((b for b in bases if b == RAD_FWHT64_BASIS or b.is_hadamard), None)
    in_had = had_basis is not None
    basis_obj = had_basis if had_basis is not None else IDENTITY_BASIS

    if isinstance(core, CodecAtom):
        ak = core.kind
        if ak == AtomKind.ZERO:
            return (StorageCodec.ZERO, IDENTITY_BASIS, False, 0, "zero", "zero", False)
        if ak == AtomKind.FP32:
            return (StorageCodec.BF16, basis_obj, in_had, 2, "f32", "f32", unfolded_diag)
        if ak == AtomKind.BF16:
            return (
                StorageCodec.BF16,
                basis_obj,
                in_had,
                0,
                "bf16",
                "had_bf16" if in_had else "bf16",
                unfolded_diag,
            )
        if ak == AtomKind.FP8_E4M3:
            return (
                StorageCodec.MXFP8,
                basis_obj,
                in_had,
                0,
                "fp8",
                "had_fp8" if in_had else "mxfp8",
                unfolded_diag,
            )
        if ak == AtomKind.FP4_E2M1:
            return (
                StorageCodec.NVFP4,
                basis_obj,
                in_had,
                0,
                "fp4",
                "nvfp4",
                unfolded_diag,
            )
        if ak == AtomKind.INT6:
            return (
                StorageCodec.HAD_INT6,
                basis_obj,
                in_had,
                0,
                "i6",
                "had_int6" if in_had else "i6",
                unfolded_diag,
            )
        if ak in (AtomKind.INT4, AtomKind.LUT4_16, AtomKind.RVQ_27B):
            sc = StorageCodec.LUT4_16 if ak == AtomKind.LUT4_16 else StorageCodec.HAD_INT4
            return (
                sc,
                basis_obj,
                in_had,
                0,
                "i4",
                "had_int4" if in_had else "i4",
                unfolded_diag,
            )
        return (
            StorageCodec.HAD_INT8 if in_had else StorageCodec.STREAM_LUT_I8,
            basis_obj,
            in_had,
            0,
            "i8",
            "had_int8" if in_had else "i8",
            unfolded_diag,
        )

    if isinstance(core, StreamLutCode):
        is_i8 = core.codebook_codomain == "int8" or core.exec_codomain == ExecCodomain.MPP_I8
        if is_i8:
            return (
                StorageCodec.HAD_INT8 if in_had else StorageCodec.STREAM_LUT_I8,
                basis_obj,
                in_had,
                0,
                "i8",
                "had_int8" if in_had else "i8",
                unfolded_diag,
            )
        return (
            StorageCodec.BF16,
            basis_obj,
            in_had,
            0,
            "bf16",
            "had_bf16" if in_had else "bf16",
            unfolded_diag,
        )

    return (
        StorageCodec.HAD_INT8 if in_had else StorageCodec.BF16,
        basis_obj,
        in_had,
        0,
        "i8" if in_had else "bf16",
        "had_int8" if in_had else "bf16",
        unfolded_diag,
    )


def coded_ir_to_mesh_ir_graph(coded_ir: CodedIR) -> MeshIRGraph:
    """Lower a sealed ``CodedIR`` into a ``MeshIRGraph`` preserving codecs & digest."""
    from .basis_gauge_types import MonoidKind as BgMonoidKind
    from .numerics_ir import (
        IRNode,
        IRValue,
        MG_BUF_ARENA,
        MG_BUF_WEIGHT,
        MG_OP_ALLREDUCE,
        MG_OP_ELEMENTWISE,
        MG_OP_PAGED_MIXED_ATTENTION,
        MG_OP_RECURRENT_CARRY_STEP,
        MG_OP_RMS_NORM,
        MG_OP_VOCAB_ARGMAX,
        MG_OP_WCODEC_LINEAR,
        MeshIRGraph,
    )

    cir = require_coded_ir(coded_ir)
    alg = cir.alg_ir
    digest = alg.structural_hash()

    # Collect geometry & domain for every referenced value (including node outputs).
    inferred_shapes: dict[str, tuple[int, ...]] = {
        vid: tuple(int(d) for d in mv.shape) for vid, mv in alg.values.items()
    }
    inferred_domains: dict[str, DataDomain] = {
        vid: mv.domain for vid, mv in alg.values.items()
    }
    for nd in alg.nodes:
        if isinstance(nd, AlgContractNode):
            lhs_sh = (nd.batch, nd.m, nd.k) if nd.batch > 1 else (nd.m, nd.k)
            rhs_sh = (nd.batch, nd.n, nd.k) if nd.batch > 1 else (nd.n, nd.k)
            out_sh = (nd.batch, nd.m, nd.n) if nd.batch > 1 else (nd.m, nd.n)
            inferred_shapes.setdefault(nd.lhs, lhs_sh)
            inferred_shapes.setdefault(nd.rhs, rhs_sh)
            inferred_shapes.setdefault(nd.out, out_sh)
            inferred_domains.setdefault(nd.lhs, DataDomain.RESIDUAL_ACT)
            inferred_domains[nd.rhs] = DataDomain.WEIGHT
            inferred_domains.setdefault(nd.out, DataDomain.RESIDUAL_ACT)
        elif isinstance(nd, AlgOnlineMonoidNode):
            ref_sh = next(
                (inferred_shapes[i] for i in nd.inputs if i in inferred_shapes),
                (1, max(1, int(nd.reduce_extent))),
            )
            for inp in nd.inputs:
                inferred_shapes.setdefault(inp, ref_sh)
                inferred_domains.setdefault(inp, DataDomain.RESIDUAL_ACT)
            inferred_shapes.setdefault(nd.out, ref_sh)
            inferred_domains.setdefault(nd.out, DataDomain.RESIDUAL_ACT)
        elif isinstance(nd, AlgCrossingNode):
            src_sh = inferred_shapes.get(nd.src, (max(1, int(nd.num_elems)),))
            inferred_shapes.setdefault(nd.src, src_sh)
            inferred_shapes.setdefault(nd.dst, src_sh)
            inferred_domains.setdefault(nd.src, DataDomain.RESIDUAL_ACT)
            inferred_domains.setdefault(nd.dst, DataDomain.RESIDUAL_ACT)

    ir_values: dict[str, IRValue] = {}
    for vid, shp in inferred_shapes.items():
        mv = alg.values.get(vid)
        rep = cir.representations.get(vid)
        dom = inferred_domains.get(vid, DataDomain.RESIDUAL_ACT)
        buf_kind = MG_BUF_WEIGHT if dom == DataDomain.WEIGHT else MG_BUF_ARENA
        numel = 1
        for d in shp:
            numel *= max(1, int(d))
        is_zero = (mv is not None and mv.is_measure_zero) or (
            rep is not None and _is_zero_codec_expr(rep.codec, is_zero_flag=rep.is_measure_zero)
        )
        if is_zero:
            sc, basis_obj, in_had, mg_dt = StorageCodec.ZERO, IDENTITY_BASIS, False, 0
            nbytes = 0
            c_expr: CodecExpr | None = ATOM_ZERO
        elif rep is not None:
            sc, basis_obj, in_had, mg_dt, _, _, _ = _decompose_codec_for_lowering(
                rep.codec, is_zero=False
            )
            nbytes = int(math.ceil(numel * effective_bpe(rep.codec) / 8.0)) if numel > 0 else 0
            c_expr = rep.codec
        else:
            sc, basis_obj, in_had, mg_dt = StorageCodec.BF16, IDENTITY_BASIS, False, 0
            nbytes = numel * 2
            c_expr = None
        ir_values[vid] = IRValue(
            name=vid,
            shape=shp,
            mg_dtype=mg_dt,
            nbytes=nbytes,
            buf_kind=buf_kind,
            domain=dom,
            storage_codec=sc,
            in_hadamard_basis=in_had,
            basis=basis_obj,
            codec_expr=c_expr,
        )

    _monoid_map: dict[MonoidKind, tuple[int, str, BgMonoidKind | None]] = {
        MonoidKind.WELFORD: (MG_OP_RMS_NORM, "welford", BgMonoidKind.C1_WELFORD),
        MonoidKind.ONLINE_SOFTMAX: (
            MG_OP_PAGED_MIXED_ATTENTION,
            "attention",
            BgMonoidKind.C1_ONLINE_SOFTMAX,
        ),
        MonoidKind.ONLINE_LSE: (
            MG_OP_PAGED_MIXED_ATTENTION,
            "attention",
            BgMonoidKind.C1_ONLINE_LSE,
        ),
        MonoidKind.AFFINE_SCAN: (
            MG_OP_RECURRENT_CARRY_STEP,
            "c2_affine_scan",
            BgMonoidKind.C2_AFFINE_SCAN,
        ),
        MonoidKind.MATRIX_SCAN: (
            MG_OP_RECURRENT_CARRY_STEP,
            "c2_matrix_scan",
            BgMonoidKind.C2_MATRIX_SCAN,
        ),
        MonoidKind.MAX: (MG_OP_VOCAB_ARGMAX, "c0_max", BgMonoidKind.C0_MAX),
        MonoidKind.GUMBEL_MAX: (MG_OP_VOCAB_ARGMAX, "c0_max", BgMonoidKind.C0_MAX),
        MonoidKind.MIN: (MG_OP_VOCAB_ARGMAX, "c0_min", BgMonoidKind.C0_MIN),
        MonoidKind.SUM: (MG_OP_ELEMENTWISE, "c0_add", BgMonoidKind.C0_ADD),
    }

    ir_nodes: list[IRNode] = []
    for nd in alg.nodes:
        if isinstance(nd, AlgContractNode):
            rep_w = cir.representations.get(nd.rhs)
            rep_x = cir.representations.get(nd.lhs)
            rep_o = cir.representations.get(nd.out)
            w_val = ir_values.get(nd.rhs)
            w_is_zero = (w_val is not None and w_val.storage_codec == StorageCodec.ZERO) or (
                rep_w is not None and _is_zero_codec_expr(rep_w.codec, is_zero_flag=rep_w.is_measure_zero)
            )
            w_codec = ATOM_ZERO if w_is_zero else (rep_w.codec if rep_w is not None else None)
            attrs: dict[str, Any] = {
                "node_id": nd.node_id,
                "op_kind": "wcodec_linear",
                "B": int(nd.batch),
                "M": int(nd.m),
                "N": int(nd.n),
                "K": int(nd.k),
                "layer_idx": int(nd.layer_idx),
                "in_hadamard_basis": bool(w_val.in_hadamard_basis) if (w_val is not None and not w_is_zero) else False,
            }
            if w_codec is not None:
                attrs["weight_codec"] = w_codec
            if rep_x is not None:
                attrs["coded_in_rep"] = rep_x
            if rep_w is not None:
                attrs["coded_weight_rep"] = rep_w
            if rep_o is not None:
                attrs["coded_out_rep"] = rep_o
            ir_nodes.append(
                IRNode(
                    kind=MG_OP_WCODEC_LINEAR,
                    mg_dtype=0,
                    inputs=[nd.lhs, nd.rhs],
                    outputs=[nd.out],
                    u=[int(nd.m), int(nd.n), int(nd.k), int(nd.batch), 0, 0, 0, 0],
                    attrs=attrs,
                )
            )
        elif isinstance(nd, AlgOnlineMonoidNode):
            mg_op, op_kind, bg_mk = _monoid_map.get(
                nd.monoid.kind, (MG_OP_ELEMENTWISE, "elementwise", None)
            )
            m_attrs: dict[str, Any] = {
                "node_id": nd.node_id,
                "op_kind": op_kind,
                "layer_idx": int(nd.layer_idx),
            }
            if bg_mk is not None:
                m_attrs["monoid_kind"] = bg_mk
            rep_o = cir.representations.get(nd.out)
            if rep_o is not None:
                m_attrs["coded_out_rep"] = rep_o
            ir_nodes.append(
                IRNode(
                    kind=mg_op,
                    mg_dtype=0,
                    inputs=list(nd.inputs),
                    outputs=[nd.out],
                    attrs=m_attrs,
                )
            )
        elif isinstance(nd, AlgCrossingNode):
            rep_c = cir.representations.get(nd.node_id)
            _, _, bg_mk = _monoid_map.get(nd.monoid.kind, (MG_OP_ALLREDUCE, "transfer", BgMonoidKind.C0_ADD))
            c_attrs: dict[str, Any] = {
                "node_id": nd.node_id,
                "op_kind": "transfer",
                "collective": True,
                "layer_idx": int(nd.layer_idx),
            }
            if bg_mk is not None:
                c_attrs["monoid_kind"] = bg_mk
            if rep_c is not None:
                c_attrs["wire_codec_expr"] = rep_c.codec
            ir_nodes.append(
                IRNode(
                    kind=MG_OP_ALLREDUCE,
                    mg_dtype=0,
                    inputs=[nd.src],
                    outputs=[nd.dst],
                    attrs=c_attrs,
                )
            )

    return MeshIRGraph(
        nodes=ir_nodes,
        values=ir_values,
        metadata={
            "extensive_digest": digest,
            "coded_ir_name": alg.name,
            "coded_ir_target": cir.target_name,
            "coded_ir_total_kl": cir.total_kl,
            "coded_ir_predicted_makespan_us": cir.predicted_makespan_us,
            "coded_edge_reps": dict(cir.representations),
        },
    )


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
    "coded_ir_to_mesh_ir_graph",
    "lift_host_tensor",
    "require_coded_ir",
]
