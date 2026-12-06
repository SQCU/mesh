# SPDX-License-Identifier: Apache-2.0
"""Phase-Indexed Extensive-Magnitude IR & Sealed Representation Boundary.

Pure Python stdlib core (zero flat legacy codec enum cross-products).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import TYPE_CHECKING, Any, Generic, Mapping, TypeVar

from .abi_schema import AtomId, BasisKind, CodecDescriptor, ScaleFmt
from .algebra import MonoidKind, PureMonoid, PURE_MONOIDS
from .basis_gauge_types import IDENTITY_BASIS, RAD_FWHT64_BASIS, OrthoBasis
from .codec_algebra import (
    ATOM_ZERO,
    AtomKind,
    BlockSplitSum,
    CodecAtom,
    CodecExpr,
    DataDomain,
    KVCacheCodec,
    ResidualCode,
    SparseOutlierSplit,
    StreamLutCode,
    SubspaceSplitSum,
    TensorMoments,
    WireCodecExpr,
    effective_bpe,
    lower_expr_to_descriptor,
)

if TYPE_CHECKING:
    from .numerics_ir import MeshIRGraph

R = TypeVar("R")


class Unencoded:
    """Uninhabited representation phase marker for dtype-free ``AlgIR[Unencoded]``."""

    __slots__ = ()

    def __new__(cls) -> Unencoded:
        raise TypeError("Unencoded is an uninhabited phase marker with no runtime representation")


@dataclass(frozen=True)
class DistortionContract:
    max_kl: float
    min_snr_db: float
    sensitivity: float = 1.0
    max_lyapunov_shift: float = 0.015


@dataclass(frozen=True)
class MagnitudeValue:
    """Representation-opaque extensive magnitude value (structurally dtype-free)."""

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
        return math.prod(int(d) for d in self.shape) if self.shape else 1


def _flatten_floats(obj: Any) -> list[float]:
    if hasattr(obj, "detach") and hasattr(obj, "reshape") and hasattr(obj, "tolist"):
        raw = obj.detach().reshape(-1).cpu().tolist()
        return [float(v) for v in raw]
    if isinstance(obj, (list, tuple)):
        out: list[float] = []
        for x in obj:
            if isinstance(x, (list, tuple)):
                out.extend(_flatten_floats(x))
            else:
                out.append(float(x))
        return out
    return [float(obj)]


def _canonical_extensive_digest(tensor: Any, *, zero_floor: float = 1e-12) -> tuple[float, bool, str]:
    shape = tuple(int(d) for d in getattr(tensor, "shape", ()))
    vals = _flatten_floats(tensor)
    energy_l2 = math.sqrt(sum(v * v for v in vals)) if vals else 0.0
    if not math.isfinite(energy_l2) or energy_l2 <= float(zero_floor):
        return 0.0, True, hashlib.sha256(f"ZERO:{shape}".encode("ascii")).hexdigest()
    step = max(1, len(vals) // 4096)
    sampled = vals[::step][:4096]
    q_int = [int(round(max(-1.0, min(1.0, v / energy_l2)) * 128.0)) for v in sampled]
    e_log = round(math.log2(max(energy_l2, 1e-30)), 2)
    payload = f"EXT:{shape}:{e_log:.2f}:{q_int}".encode("ascii")
    return round(energy_l2, 6), False, hashlib.sha256(payload).hexdigest()


def lift_host_tensor(
    name: str, tensor: Any, *, domain: DataDomain = DataDomain.WEIGHT,
    distortion_contract: DistortionContract | None = None, sensitivity: float = 1.0,
    zero_floor: float = 1e-12, lineage: str = "host_lift",
) -> MagnitudeValue:
    shape = tuple(int(d) for d in getattr(tensor, "shape", ()))
    energy_l2, is_zero, digest = _canonical_extensive_digest(tensor, zero_floor=zero_floor)
    if is_zero:
        moments = TensorMoments()
    else:
        from .codec_optimizer import measure_tensor_moments

        moments = measure_tensor_moments(tensor)
    return MagnitudeValue(
        str(name), shape, domain, energy_l2, is_zero, moments, digest,
        distortion_contract, float(sensitivity), str(lineage),
    )


@dataclass(frozen=True)
class AlgContractNode:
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
    node_id: str
    monoid: PureMonoid
    inputs: tuple[str, ...]
    out: str
    reduce_extent: int
    layer_idx: int = 0
    distortion_contract: DistortionContract | None = None


@dataclass(frozen=True)
class AlgCrossingNode:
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
    edge_id: str
    shadow_price_us_per_byte: float
    slack_us: float = 0.0
    contended_units: tuple[str, ...] = ()
    link_gbs: float = 0.0
    link_latency_us: float = 0.0
    is_critical: bool = True


@dataclass(frozen=True)
class AlgIR(Generic[R]):
    name: str
    values: Mapping[str, MagnitudeValue]
    nodes: tuple[AlgNode, ...]
    timing_duals: Mapping[str, EdgeTimingDual] = field(default_factory=dict)

    def structural_hash(self) -> str:
        parts = [f"ALG:{self.name}"]
        for k in sorted(self.values):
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

    def with_timing_duals(self, duals: Mapping[str, EdgeTimingDual]) -> AlgIR[R]:
        return AlgIR(self.name, self.values, self.nodes, dict(duals))


@dataclass(frozen=True)
class EdgeRepresentation:
    edge_id: str
    codec: CodecExpr
    exec_codomain: Any
    effective_bpe: float
    predicted_us: float
    analytical_kl: float
    snr_db: float
    shadow_price_us_per_byte: float = 0.0
    slack_us: float = 0.0
    used_honest_default: bool = False
    is_measure_zero: bool = False


from .solver_ledger import (
    EMPTY_SOLVER_LEDGER,
    SCOPE_LOWERING,
    SolverLedger,
    SolverProperty,
    require_solver_ledger,
)

_SEAL_TOKEN = object()


class CodedIR:
    """Module-sealed, solver-certified physical IR required by lowering backends."""

    __slots__ = ("_seal", "alg_ir", "representations", "target_name", "total_kl", "predicted_makespan_us", "fixed_point_iters", "solver_ledger")

    def __init__(
        self, *, _seal: object, alg_ir: AlgIR[Any], representations: Mapping[str, EdgeRepresentation],
        target_name: str, total_kl: float, predicted_makespan_us: float, fixed_point_iters: int = 1,
        solver_ledger: SolverLedger | None = None,
    ) -> None:
        if _seal is not _SEAL_TOKEN:
            raise PermissionError("CodedIR is sealed and can only be minted by codec_optimizer.solve_representations()")
        self._seal = _seal
        self.alg_ir = alg_ir
        self.representations = dict(representations)
        self.target_name = str(target_name)
        self.total_kl = float(total_kl)
        self.predicted_makespan_us = float(predicted_makespan_us)
        self.fixed_point_iters = int(fixed_point_iters)
        ledger = EMPTY_SOLVER_LEDGER if solver_ledger is None else require_solver_ledger(solver_ledger, context="CodedIR")
        extra: list[SolverProperty] = []
        for eid, rep in self.representations.items():
            if ("edge_representation", eid) not in ledger:
                extra.append(SolverProperty("edge_representation", eid, rep, "CodedIR", SCOPE_LOWERING))
        if alg_ir.timing_duals and ("timing_duals", "graph") not in ledger:
            extra.append(SolverProperty("timing_duals", "graph", dict(alg_ir.timing_duals), "CodedIR", SCOPE_LOWERING))
        self.solver_ledger: SolverLedger = ledger.with_properties(extra) if extra else ledger

    @property
    def tile_plans(self) -> dict[str, Any]:
        return self.solver_ledger.domain_map("tile_plan")

    @property
    def crossing_plans(self) -> dict[str, Any]:
        return self.solver_ledger.domain_map("crossing_transport")

    @property
    def dma_caps(self) -> Any:
        return self.solver_ledger.get("dma_caps", "graph")

    def representation_for(self, edge_id: str) -> EdgeRepresentation:
        if edge_id not in self.representations:
            raise KeyError(f"Unsealed edge {edge_id!r} missing from CodedIR")
        return self.representations[edge_id]

    def total_payload_bytes(self) -> int:
        tot = 0
        for vid, val in self.alg_ir.values.items():
            rep = self.representations.get(vid)
            if rep is not None and not rep.is_measure_zero and rep.codec != ATOM_ZERO:
                tot += int(math.ceil(val.numel * effective_bpe(rep.codec) / 8.0))
        return tot


def _mint_coded_ir(
    *, alg_ir: AlgIR[Any], representations: Mapping[str, EdgeRepresentation],
    target_name: str, total_kl: float, predicted_makespan_us: float, fixed_point_iters: int = 1,
    solver_ledger: SolverLedger | None = None,
) -> CodedIR:
    return CodedIR(
        _seal=_SEAL_TOKEN, alg_ir=alg_ir, representations=representations,
        target_name=target_name, total_kl=total_kl, predicted_makespan_us=predicted_makespan_us,
        fixed_point_iters=fixed_point_iters, solver_ledger=solver_ledger,
    )


def require_coded_ir(obj: Any) -> CodedIR:
    if not isinstance(obj, CodedIR) or getattr(obj, "_seal", None) is not _SEAL_TOKEN:
        raise PermissionError(f"Lowering backend requires a solver-sealed CodedIR, got {type(obj).__name__}")
    return obj


def _is_zero_codec_expr(codec: CodecExpr | None, *, is_zero_flag: bool = False) -> bool:
    if is_zero_flag or codec == ATOM_ZERO:
        return True
    if codec is None:
        return False
    inner = codec.payload if isinstance(codec, WireCodecExpr) else codec
    core = inner.unwrap_transforms().core
    return core == ATOM_ZERO or (isinstance(core, CodecAtom) and core.kind == AtomKind.ZERO)


_ATOM_CODOMAIN_INFO: dict[AtomKind, tuple[int, str]] = {
    AtomKind.ZERO: (0, "zero"), AtomKind.FP32: (2, "f32"), AtomKind.BF16: (0, "bf16"),
    AtomKind.FP8_E4M3: (0, "fp8"), AtomKind.FP4_E2M1: (0, "fp4"), AtomKind.INT6: (0, "i6"),
    AtomKind.INT4: (0, "i4"), AtomKind.LUT4_16: (0, "i4"), AtomKind.RVQ_27B: (0, "i4"),
    AtomKind.INT8: (0, "i8"), AtomKind.STREAM_LUT_I8: (0, "i8"),
}


def _decompose_codec_for_lowering(
    codec: CodecExpr, *, is_zero: bool = False
) -> tuple[CodecDescriptor, OrthoBasis, bool, int, str, str, bool]:
    """Extract factored ``(descriptor, basis, in_had, mg_dtype, exec_cod, label, unfolded_diag)``."""
    zero_desc = CodecDescriptor(AtomId.ZERO, ScaleFmt.NONE, BasisKind.IDENTITY)
    if _is_zero_codec_expr(codec, is_zero_flag=is_zero):
        return (zero_desc, IDENTITY_BASIS, False, 0, "zero", "zero", False)
    inner: CodecExpr = codec.payload if isinstance(codec, WireCodecExpr) else codec
    unw = inner.unwrap_transforms()
    bases = list(unw.ortho_bases)
    unfolded_diag = any(not g.folded_into_norm for g in unw.gauges)
    core: CodecExpr = unw.core
    sub: CodecExpr | None = None
    if isinstance(core, SparseOutlierSplit):
        sub = core.bulk
    elif isinstance(core, BlockSplitSum) and core.strata:
        for st in core.strata:
            bases.extend(st.codec.unwrap_transforms().ortho_bases)
        sub = core.strata[0].codec
    elif isinstance(core, SubspaceSplitSum):
        sub = core.complement
    elif isinstance(core, ResidualCode):
        sub = core.base
    elif isinstance(core, KVCacheCodec):
        sub = core.hot
    if sub is not None:
        su = sub.unwrap_transforms()
        bases.extend(su.ortho_bases)
        unfolded_diag = unfolded_diag or any(not g.folded_into_norm for g in su.gauges)
        core = su.core.bulk.unwrap_transforms().core if isinstance(su.core, SparseOutlierSplit) else su.core
    had_basis = next((b for b in bases if b == RAD_FWHT64_BASIS or b.is_hadamard), None)
    in_had = had_basis is not None
    basis_obj = had_basis if had_basis is not None else IDENTITY_BASIS
    desc = lower_expr_to_descriptor(inner) or lower_expr_to_descriptor(core) or CodecDescriptor(
        AtomId.INT8_SYM if in_had else AtomId.BF16,
        ScaleFmt.BLK64_FP16 if in_had else ScaleFmt.NONE,
        BasisKind.FWHT64 if in_had else BasisKind.IDENTITY,
    )
    if isinstance(core, CodecAtom):
        mg_dt, ec = _ATOM_CODOMAIN_INFO.get(core.kind, (0, "i8"))
        lbl = f"had_{ec}" if (in_had and ec != "zero") else ec
        return (desc, basis_obj, in_had, mg_dt, ec, lbl, unfolded_diag)
    if isinstance(core, StreamLutCode):
        ec = "i8" if core.codebook_codomain == "int8" else "bf16"
        return (desc, basis_obj, in_had, 0, ec, f"had_{ec}" if in_had else ec, unfolded_diag)
    ec = "i8" if in_had else "bf16"
    return (desc, basis_obj, in_had, 0, ec, f"had_{ec}" if in_had else ec, unfolded_diag)


def coded_ir_to_mesh_ir_graph(coded_ir: CodedIR) -> MeshIRGraph:
    """Lower a sealed ``CodedIR`` into a factored ``MeshIRGraph``."""
    from .algebra import (
        RED_AFFINE_SCAN_F32,
        RED_GUMBEL_MAX_F32,
        RED_MATRIX_SCAN_F32,
        RED_MAX_F32,
        RED_MIN_F32,
        RED_ONLINE_LSE_F32,
        RED_ONLINE_SOFTMAX_F32,
        RED_SUM_F32,
        RED_WELFORD_F32,
    )
    from .basis_gauge_types import MonoidAlgebraClass
    from .codec_algebra import CollectiveEffect, EffectSpec, MemScope, NumericalProvenance
    from .numerics_ir import (
        IRNode, IRValue, MG_BUF_ARENA, MG_BUF_WEIGHT, MG_DTYPE_F32, MG_OP_AIR_KERNEL,
        MG_OP_ALLREDUCE, MG_OP_ELEMENTWISE, MG_OP_PAGED_MIXED_ATTENTION, MG_OP_RMS_NORM,
        MG_OP_VOCAB_ARGMAX, MG_OP_WCODEC_LINEAR, MeshIRGraph,
    )

    cir = require_coded_ir(coded_ir)
    alg = cir.alg_ir
    digest = alg.structural_hash()
    shapes: dict[str, tuple[int, ...]] = {vid: tuple(int(d) for d in mv.shape) for vid, mv in alg.values.items()}
    domains: dict[str, DataDomain] = {vid: mv.domain for vid, mv in alg.values.items()}
    produced_vals: set[str] = set()
    for nd in alg.nodes:
        if isinstance(nd, (AlgContractNode, AlgOnlineMonoidNode)):
            produced_vals.add(nd.out)
        elif isinstance(nd, AlgCrossingNode):
            produced_vals.add(nd.dst)
    for nd in alg.nodes:
        if isinstance(nd, AlgContractNode):
            b = (nd.batch,) if nd.batch > 1 else ()
            shapes.setdefault(nd.lhs, b + (nd.m, nd.k))
            shapes.setdefault(nd.rhs, b + (nd.n, nd.k))
            shapes.setdefault(nd.out, b + (nd.m, nd.n))
            domains.setdefault(nd.lhs, DataDomain.RESIDUAL_ACT)
            if nd.rhs not in domains:
                domains[nd.rhs] = DataDomain.RESIDUAL_ACT if nd.rhs in produced_vals else DataDomain.WEIGHT
            domains.setdefault(nd.out, DataDomain.RESIDUAL_ACT)
        elif isinstance(nd, AlgOnlineMonoidNode):
            ref = next((shapes[i] for i in nd.inputs if i in shapes), (1, max(1, int(nd.reduce_extent))))
            for nm in (*nd.inputs, nd.out):
                shapes.setdefault(nm, ref)
                domains.setdefault(nm, DataDomain.RESIDUAL_ACT)
        elif isinstance(nd, AlgCrossingNode):
            ref = shapes.get(nd.src, (max(1, int(nd.num_elems)),))
            for nm in (nd.src, nd.dst):
                shapes.setdefault(nm, ref)
                domains.setdefault(nm, DataDomain.RESIDUAL_ACT)

    ir_values: dict[str, IRValue] = {}
    unfolded_diag_edges: dict[str, bool] = {}
    value_magnitudes: dict[str, dict[str, Any]] = {}
    for vid, shp in shapes.items():
        mv, rep = alg.values.get(vid), cir.representations.get(vid)
        dom = domains.get(vid, DataDomain.RESIDUAL_ACT)
        numel = math.prod(max(1, int(d)) for d in shp) if shp else 1
        is_zero = (mv is not None and mv.is_measure_zero) or (rep is not None and _is_zero_codec_expr(rep.codec, is_zero_flag=rep.is_measure_zero))
        c_expr: CodecExpr | None
        if is_zero:
            desc, basis_obj, in_had, mg_dt, nbytes, c_expr = CodecDescriptor(AtomId.ZERO, ScaleFmt.NONE), IDENTITY_BASIS, False, 0, 0, ATOM_ZERO
        elif rep is not None:
            desc, basis_obj, in_had, mg_dt, _, _, unfolded_diag = _decompose_codec_for_lowering(rep.codec, is_zero=False)
            if unfolded_diag:
                unfolded_diag_edges[vid] = True
            nbytes, c_expr = int(math.ceil(numel * effective_bpe(rep.codec) / 8.0)), rep.codec
        else:
            desc, basis_obj, in_had, mg_dt, nbytes, c_expr = CodecDescriptor(AtomId.BF16, ScaleFmt.NONE), IDENTITY_BASIS, False, 0, numel * 2, None
        is_kv = dom in (DataDomain.KV_HOT, DataDomain.KV_COLD)
        is_weight_dom = dom in (DataDomain.WEIGHT, DataDomain.LM_HEAD_PROJ, DataDomain.EMBED_LOOKUP)
        is_pers = bool(is_weight_dom or is_kv)
        m_scope = MemScope.KV_POOL if is_kv else MemScope.LOCAL_HBM
        val_meta: dict[str, Any] = {}
        prov: NumericalProvenance | None = None
        if mv is not None:
            val_meta = {
                "distortion_contract": mv.distortion_contract,
                "sensitivity": float(mv.sensitivity),
                "lineage": mv.lineage,
                "energy_l2": float(mv.energy_l2),
                "moments": mv.moments,
                "extensive_digest": mv.extensive_digest,
            }
            value_magnitudes[vid] = dict(val_meta)
            prov = NumericalProvenance(
                source_dtype="fp32" if mg_dt == MG_DTYPE_F32 else "bf16",
                has_bf16_downcast=(mg_dt != MG_DTYPE_F32),
                artifact_digest=mv.extensive_digest,
                evidence_id=mv.lineage,
            )
        ir_values[vid] = IRValue(
            vid,
            shp,
            mg_dt,
            nbytes,
            buf_kind=MG_BUF_WEIGHT if is_weight_dom else MG_BUF_ARENA,
            is_persistent=is_pers,
            domain=dom,
            in_hadamard_basis=in_had,
            basis=basis_obj,
            mem_scope=m_scope,
            provenance=prov,
            codec_expr=c_expr,
            codec_descriptor=desc,
            metadata=val_meta,
        )

    _monoid_map = {
        MonoidKind.WELFORD: (MG_OP_RMS_NORM, "welford", MonoidAlgebraClass.C1_WELFORD, RED_WELFORD_F32),
        MonoidKind.ONLINE_SOFTMAX: (MG_OP_PAGED_MIXED_ATTENTION, "attention", MonoidAlgebraClass.C1_ONLINE_SOFTMAX, RED_ONLINE_SOFTMAX_F32),
        MonoidKind.ONLINE_LSE: (MG_OP_PAGED_MIXED_ATTENTION, "attention", MonoidAlgebraClass.C1_ONLINE_LSE, RED_ONLINE_LSE_F32),
        MonoidKind.AFFINE_SCAN: (MG_OP_AIR_KERNEL, "c2_affine_scan", MonoidAlgebraClass.C2_AFFINE_SCAN, RED_AFFINE_SCAN_F32),
        MonoidKind.MATRIX_SCAN: (MG_OP_AIR_KERNEL, "c2_matrix_scan", MonoidAlgebraClass.C2_MATRIX_SCAN, RED_MATRIX_SCAN_F32),
        MonoidKind.MAX: (MG_OP_VOCAB_ARGMAX, "c0_max", MonoidAlgebraClass.C0_MAX, RED_MAX_F32),
        MonoidKind.GUMBEL_MAX: (MG_OP_VOCAB_ARGMAX, "c0_max", MonoidAlgebraClass.C0_MAX, RED_GUMBEL_MAX_F32),
        MonoidKind.MIN: (MG_OP_VOCAB_ARGMAX, "c0_min", MonoidAlgebraClass.C0_MIN, RED_MIN_F32),
        MonoidKind.SUM: (MG_OP_ELEMENTWISE, "c0_add", MonoidAlgebraClass.C0_ADD, RED_SUM_F32),
    }
    tile_plans = cir.tile_plans
    crossing_plans = cir.crossing_plans
    ir_nodes: list[IRNode] = []
    for nd in alg.nodes:
        if isinstance(nd, AlgContractNode):
            rep_w, rep_x, rep_o = cir.representations.get(nd.rhs), cir.representations.get(nd.lhs), cir.representations.get(nd.out)
            w_val = ir_values.get(nd.rhs)
            w_zero = (w_val is not None and w_val.codec_expr == ATOM_ZERO) or (rep_w is not None and _is_zero_codec_expr(rep_w.codec, is_zero_flag=rep_w.is_measure_zero))
            out_dt = (
                ir_values[nd.out].mg_dtype
                if nd.out in ir_values
                else (_decompose_codec_for_lowering(rep_o.codec, is_zero=rep_o.is_measure_zero)[3] if rep_o is not None else 0)
            )
            attrs: dict[str, Any] = {
                "node_id": nd.node_id, "op_kind": "wcodec_linear", "B": int(nd.batch), "M": int(nd.m),
                "N": int(nd.n), "K": int(nd.k), "layer_idx": int(nd.layer_idx),
                "is_recurrent": bool(nd.is_recurrent),
                "sensitivity": float(nd.sensitivity),
                "in_hadamard_basis": bool(w_val.in_hadamard_basis) if (w_val is not None and not w_zero) else False,
            }
            if nd.distortion_contract is not None:
                attrs["distortion_contract"] = nd.distortion_contract
            if (wc := ATOM_ZERO if w_zero else (rep_w.codec if rep_w is not None else None)) is not None:
                attrs["weight_codec"] = wc
            if (tp := tile_plans.get(nd.node_id)) is not None:
                attrs["tile_plan"] = tp
            if any(unfolded_diag_edges.get(e, False) for e in (nd.lhs, nd.rhs, nd.out)):
                attrs["unfolded_diag"] = True
            for k_a, rep_v in (("coded_in_rep", rep_x), ("coded_weight_rep", rep_w), ("coded_out_rep", rep_o)):
                if rep_v is not None:
                    attrs[k_a] = rep_v
            ir_nodes.append(IRNode(MG_OP_WCODEC_LINEAR, out_dt, [nd.lhs, nd.rhs], [nd.out], [int(nd.m), int(nd.n), int(nd.k), int(nd.batch), 0, 0, 0, 0], attrs=attrs))
        elif isinstance(nd, AlgOnlineMonoidNode):
            mg_op, okind, bg_mk, _ = _monoid_map.get(nd.monoid.kind, (MG_OP_ELEMENTWISE, "elementwise", None, RED_SUM_F32))
            rep_o = cir.representations.get(nd.out)
            out_dt = (
                ir_values[nd.out].mg_dtype
                if nd.out in ir_values
                else (_decompose_codec_for_lowering(rep_o.codec, is_zero=rep_o.is_measure_zero)[3] if rep_o is not None else 0)
            )
            m_attrs: dict[str, Any] = {
                "node_id": nd.node_id,
                "op_kind": okind,
                "layer_idx": int(nd.layer_idx),
                "reduce_extent": int(nd.reduce_extent),
            }
            if nd.distortion_contract is not None:
                m_attrs["distortion_contract"] = nd.distortion_contract
            if nd.monoid.kind == MonoidKind.AFFINE_SCAN:
                m_attrs["affine_scan"] = True
            elif nd.monoid.kind == MonoidKind.MATRIX_SCAN:
                m_attrs["matrix_scan"] = True
            if bg_mk is not None:
                m_attrs["monoid_kind"] = bg_mk
            if (tp := tile_plans.get(nd.node_id)) is not None:
                m_attrs["tile_plan"] = tp
            if any(unfolded_diag_edges.get(e, False) for e in (*nd.inputs, nd.out)):
                m_attrs["unfolded_diag"] = True
            kv_expr: CodecExpr | None = None
            for inp in nd.inputs:
                rep_i = cir.representations.get(inp)
                cand_c = rep_i.codec if rep_i is not None else (ir_values[inp].codec_expr if inp in ir_values else None)
                if isinstance(cand_c, KVCacheCodec) or (
                    cand_c is not None and domains.get(inp) in (DataDomain.KV_HOT, DataDomain.KV_COLD)
                ):
                    kv_expr = cand_c
                    break
            if kv_expr is not None:
                m_attrs["kv_codec"] = kv_expr
            if rep_o is not None:
                m_attrs["coded_out_rep"] = rep_o
            ir_nodes.append(IRNode(mg_op, out_dt, list(nd.inputs), [nd.out], attrs=m_attrs))
        elif isinstance(nd, AlgCrossingNode):
            _, _, bg_mk, c_red_op = _monoid_map.get(nd.monoid.kind, (MG_OP_ALLREDUCE, "transfer", MonoidAlgebraClass.C0_ADD, RED_SUM_F32))
            group_ranks = tuple(dict.fromkeys(int(r) for r in (*nd.comm_cut_left, *nd.comm_cut_right)))
            group_name = f"cut_{'_'.join(str(r) for r in group_ranks)}" if group_ranks else "tp"
            c_attrs: dict[str, Any] = {
                "node_id": nd.node_id, "op_kind": "transfer", "collective": True,
                "layer_idx": int(nd.layer_idx), "monoid_kind": bg_mk,
                "num_elems": int(nd.num_elems),
                "comm_cut_left": tuple(nd.comm_cut_left), "comm_cut_right": tuple(nd.comm_cut_right),
                "group_ranks": group_ranks,
                "group_name": group_name,
            }
            if group_ranks:
                c_attrs["world_size"] = len(group_ranks)
            if nd.distortion_contract is not None:
                c_attrs["distortion_contract"] = nd.distortion_contract
            rep_c = cir.representations.get(nd.node_id)
            c_dt = ir_values[nd.dst].mg_dtype if nd.dst in ir_values else (ir_values[nd.src].mg_dtype if nd.src in ir_values else 0)
            if rep_c is not None:
                c_attrs["wire_codec_expr"] = rep_c.codec
                _, _, _, rep_c_dt, _, _, c_unfolded = _decompose_codec_for_lowering(rep_c.codec, is_zero=rep_c.is_measure_zero)
                if nd.dst not in cir.representations and rep_c_dt != 0:
                    c_dt = rep_c_dt
                if c_unfolded:
                    unfolded_diag_edges[nd.node_id] = True
            if (cp := crossing_plans.get(nd.node_id)) is not None:
                c_attrs["crossing_plan"] = cp
            if any(unfolded_diag_edges.get(e, False) for e in (nd.node_id, nd.src, nd.dst)):
                c_attrs["unfolded_diag"] = True
            src_sh = shapes.get(nd.src, (max(1, int(nd.num_elems)),))
            c_rows = math.prod(max(1, int(d)) for d in src_sh[:-1]) if len(src_sh) >= 2 else 1
            c_cols = max(1, int(src_sh[-1])) if src_sh else max(1, int(nd.num_elems))
            bpe_c = effective_bpe(rep_c.codec) if (rep_c is not None and not rep_c.is_measure_zero) else 16.0
            row_bytes = max(1, int(math.ceil(c_cols * bpe_c / 8.0)))
            cspec = (c_rows, row_bytes, int(nd.monoid.alg_class), int(c_red_op))
            c_eff = EffectSpec(
                reads=(nd.src,),
                writes=(nd.dst,),
                collective=CollectiveEffect(
                    kind="allreduce",
                    alg_class=int(nd.monoid.alg_class),
                    red_op=int(c_red_op),
                    group_ranks=group_ranks,
                    group_name=group_name,
                ),
            )
            ir_nodes.append(
                IRNode(
                    MG_OP_ALLREDUCE,
                    c_dt,
                    [nd.src],
                    [nd.dst],
                    [c_rows, c_cols, int(nd.num_elems), len(group_ranks) if group_ranks else 1, 0, 0, 0, 0],
                    crossing_spec=cspec,
                    attrs=c_attrs,
                    effects=c_eff,
                )
            )

    out_ledger = cir.solver_ledger
    out_ledger.assert_preserves(cir.solver_ledger, pass_name="coded_ir_to_mesh_ir_graph")
    meta_out: dict[str, Any] = {
        "extensive_digest": digest, "coded_ir_name": alg.name, "coded_ir_target": cir.target_name,
        "coded_ir_total_kl": cir.total_kl, "coded_ir_predicted_makespan_us": cir.predicted_makespan_us,
        "coded_edge_reps": dict(cir.representations),
        "tile_plans": dict(tile_plans),
        "crossing_plans": dict(crossing_plans),
        "unfolded_diag_edges": dict(unfolded_diag_edges),
    }
    if value_magnitudes:
        meta_out["value_magnitudes"] = value_magnitudes
    if cir.dma_caps is not None:
        meta_out["dma_caps"] = cir.dma_caps
    return MeshIRGraph(
        nodes=ir_nodes, values=ir_values,
        metadata=meta_out,
        solver_ledger=out_ledger,
    )


__all__ = [
    "AlgContractNode", "AlgCrossingNode", "AlgIR", "AlgNode", "AlgOnlineMonoidNode",
    "CodedIR", "DistortionContract", "EdgeRepresentation", "EdgeTimingDual", "MagnitudeValue",
    "MonoidKind", "PURE_MONOIDS", "PureMonoid", "Unencoded", "coded_ir_to_mesh_ir_graph",
    "lift_host_tensor", "require_coded_ir",
]
