# SPDX-License-Identifier: Apache-2.0
"""Switch-side algebraic reduction monoids and wire-op bindings.

Pure Python stdlib only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
import math
from typing import Literal

from .abi_schema import AtomId

ALG_NONE = 0
ALG_C0_COMM = 1
ALG_C1_LIFTED = 2
ALG_C2_INTERVAL = 3


class MonoidKind(str, Enum):
    """Dtype-free algebraic reduction monoid."""

    NONE = "none"
    SUM = "sum"
    MAX = "max"
    MIN = "min"
    ONLINE_SOFTMAX = "online_softmax"
    WELFORD = "welford"
    ONLINE_LSE = "online_lse"
    GUMBEL_MAX = "gumbel_max"
    AFFINE_SCAN = "affine_scan"
    MATRIX_SCAN = "matrix_scan"


@dataclass(frozen=True)
class PureMonoid:
    """Representation-opaque algebraic monoid."""

    kind: MonoidKind
    alg_class: int
    identity: tuple[float, ...]
    wire_amp_ideal: float = 1.0


PURE_MONOIDS: dict[MonoidKind, PureMonoid] = {
    MonoidKind.SUM: PureMonoid(MonoidKind.SUM, ALG_C0_COMM, (0.0,), 1.0),
    MonoidKind.MAX: PureMonoid(MonoidKind.MAX, ALG_C0_COMM, (-math.inf,), 1.0),
    MonoidKind.MIN: PureMonoid(MonoidKind.MIN, ALG_C0_COMM, (math.inf,), 1.0),
    MonoidKind.ONLINE_SOFTMAX: PureMonoid(MonoidKind.ONLINE_SOFTMAX, ALG_C1_LIFTED, (-math.inf, 0.0, 0.0), 1.0),
    MonoidKind.WELFORD: PureMonoid(MonoidKind.WELFORD, ALG_C1_LIFTED, (0.0, 0.0, 0.0), 1.0),
    MonoidKind.ONLINE_LSE: PureMonoid(MonoidKind.ONLINE_LSE, ALG_C1_LIFTED, (-math.inf, 0.0), 1.0),
    MonoidKind.GUMBEL_MAX: PureMonoid(MonoidKind.GUMBEL_MAX, ALG_C1_LIFTED, (-math.inf, -1.0, -math.inf), 1.0),
    MonoidKind.AFFINE_SCAN: PureMonoid(MonoidKind.AFFINE_SCAN, ALG_C2_INTERVAL, (1.0, 0.0), 1.0),
    MonoidKind.MATRIX_SCAN: PureMonoid(MonoidKind.MATRIX_SCAN, ALG_C2_INTERVAL, (1.0, 0.0), 1.0),
}


def red_op(alg: int, op_id: int) -> int:
    return ((alg & 0x3) << 6) | (op_id & 0x3F)


def red_alg(op: int) -> int:
    return (op >> 6) & 0x3


def tag_weight(w: int) -> int:
    return int(w) & 0xFFFF


def tag_interval(lo: int, hi: int) -> int:
    return (int(lo) & 0xFF) | ((int(hi) & 0xFF) << 8)


RED_NONE = 0
RED_SUM_F32 = red_op(ALG_C0_COMM, 1)
RED_MAX_F32 = red_op(ALG_C0_COMM, 2)
RED_MIN_F32 = red_op(ALG_C0_COMM, 3)
RED_SUM_I32 = red_op(ALG_C0_COMM, 4)
RED_SUM_I64 = red_op(ALG_C0_COMM, 5)
RED_SUM_F16 = red_op(ALG_C0_COMM, 6)
RED_MAX_F16 = red_op(ALG_C0_COMM, 7)
RED_MIN_F16 = red_op(ALG_C0_COMM, 8)
RED_SUM_BF16 = red_op(ALG_C0_COMM, 9)
RED_MAX_BF16 = red_op(ALG_C0_COMM, 10)
RED_MIN_BF16 = red_op(ALG_C0_COMM, 11)
RED_SUM_HAD_I8 = red_op(ALG_C0_COMM, 12)
RED_SUM_HAD_I6 = red_op(ALG_C0_COMM, 13)
RED_ONLINE_SOFTMAX_F32 = red_op(ALG_C1_LIFTED, 1)
RED_WELFORD_F32 = red_op(ALG_C1_LIFTED, 2)
RED_ONLINE_LSE_F32 = red_op(ALG_C1_LIFTED, 3)
RED_GUMBEL_MAX_F32 = red_op(ALG_C1_LIFTED, 4)
RED_AFFINE_SCAN_F32 = red_op(ALG_C2_INTERVAL, 1)
RED_MATRIX_SCAN_F32 = red_op(ALG_C2_INTERVAL, 2)

LINEAR_SUM_OPS = frozenset({
    RED_SUM_F32, RED_SUM_F16, RED_SUM_BF16, RED_SUM_I32, RED_SUM_I64, RED_SUM_HAD_I8, RED_SUM_HAD_I6,
})


def is_linear_coalescable_sum(op: int) -> bool:
    return red_alg(op) == ALG_C0_COMM and op in LINEAR_SUM_OPS


_OP_TO_MONOID_KIND: dict[int, MonoidKind] = {
    RED_NONE: MonoidKind.NONE,
    RED_SUM_F32: MonoidKind.SUM, RED_SUM_F16: MonoidKind.SUM, RED_SUM_BF16: MonoidKind.SUM,
    RED_SUM_I32: MonoidKind.SUM, RED_SUM_I64: MonoidKind.SUM,
    RED_SUM_HAD_I8: MonoidKind.SUM, RED_SUM_HAD_I6: MonoidKind.SUM,
    RED_MAX_F32: MonoidKind.MAX, RED_MAX_F16: MonoidKind.MAX, RED_MAX_BF16: MonoidKind.MAX,
    RED_MIN_F32: MonoidKind.MIN, RED_MIN_F16: MonoidKind.MIN, RED_MIN_BF16: MonoidKind.MIN,
    RED_ONLINE_SOFTMAX_F32: MonoidKind.ONLINE_SOFTMAX, RED_WELFORD_F32: MonoidKind.WELFORD,
    RED_ONLINE_LSE_F32: MonoidKind.ONLINE_LSE, RED_GUMBEL_MAX_F32: MonoidKind.GUMBEL_MAX,
    RED_AFFINE_SCAN_F32: MonoidKind.AFFINE_SCAN, RED_MATRIX_SCAN_F32: MonoidKind.MATRIX_SCAN,
}

_FIXED_MONOID_WIRE_OP: dict[MonoidKind, int] = {
    MonoidKind.ONLINE_SOFTMAX: RED_ONLINE_SOFTMAX_F32,
    MonoidKind.WELFORD: RED_WELFORD_F32,
    MonoidKind.ONLINE_LSE: RED_ONLINE_LSE_F32,
    MonoidKind.GUMBEL_MAX: RED_GUMBEL_MAX_F32,
    MonoidKind.AFFINE_SCAN: RED_AFFINE_SCAN_F32,
    MonoidKind.MATRIX_SCAN: RED_MATRIX_SCAN_F32,
}


def monoid_of_op(op: int) -> PureMonoid:
    return PURE_MONOIDS.get(_OP_TO_MONOID_KIND.get(int(op), MonoidKind.SUM), PURE_MONOIDS[MonoidKind.SUM])


def resolve_wire_op(monoid: PureMonoid | MonoidKind, codec_expr: object) -> int:
    from .codec_algebra import lower_expr_to_descriptor

    kind = monoid.kind if isinstance(monoid, PureMonoid) else monoid
    if kind in _FIXED_MONOID_WIRE_OP:
        return _FIXED_MONOID_WIRE_OP[kind]
    desc = lower_expr_to_descriptor(codec_expr)  # type: ignore[arg-type]
    atom = desc.atom if desc is not None else AtomId.STREAM_LUT_I8
    if kind == MonoidKind.SUM:
        return {
            AtomId.INT6_SYM: RED_SUM_HAD_I6,
            AtomId.INT8_SYM: RED_SUM_HAD_I8,
            AtomId.INT4_SYM: RED_SUM_HAD_I8,
            AtomId.STREAM_LUT_I8: RED_SUM_HAD_I8,
            AtomId.ZERO: RED_SUM_HAD_I8,
            AtomId.BF16: RED_SUM_BF16,
        }.get(atom, RED_SUM_F32)
    if kind == MonoidKind.MAX:
        return RED_MAX_BF16 if atom == AtomId.BF16 else RED_MAX_F32
    if kind == MonoidKind.MIN:
        return RED_MIN_BF16 if atom == AtomId.BF16 else RED_MIN_F32
    return RED_NONE


@dataclass(frozen=True)
class AlgebraicOp:
    name: str
    op: int
    alg_class: int
    identity: tuple[float | int, ...]
    wire_amp_ideal: float

    @property
    def pure_monoid(self) -> PureMonoid:
        return monoid_of_op(self.op)


_INT_IDENT_OPS = frozenset({RED_SUM_I32, RED_SUM_I64, RED_SUM_HAD_I8, RED_SUM_HAD_I6})

REGISTRY: dict[int, AlgebraicOp] = {
    op: AlgebraicOp(
        name,
        op,
        PURE_MONOIDS[_OP_TO_MONOID_KIND[op]].alg_class,
        (0,) if op in _INT_IDENT_OPS else PURE_MONOIDS[_OP_TO_MONOID_KIND[op]].identity,
        amp,
    )
    for name, op, amp in (
        ("sum_f32", RED_SUM_F32, 1.0), ("max_f32", RED_MAX_F32, 1.0), ("min_f32", RED_MIN_F32, 1.0),
        ("sum_i32", RED_SUM_I32, 1.0), ("sum_i64", RED_SUM_I64, 1.0),
        ("sum_f16", RED_SUM_F16, 1.0), ("max_f16", RED_MAX_F16, 1.0), ("min_f16", RED_MIN_F16, 1.0),
        ("sum_bf16", RED_SUM_BF16, 1.0), ("max_bf16", RED_MAX_BF16, 1.0), ("min_bf16", RED_MIN_BF16, 1.0),
        ("sum_had_i8", RED_SUM_HAD_I8, 8.5 / 16.0), ("sum_had_i6", RED_SUM_HAD_I6, 6.5 / 16.0),
        ("online_softmax_f32", RED_ONLINE_SOFTMAX_F32, 1.0), ("welford_f32", RED_WELFORD_F32, 1.0),
        ("online_lse_f32", RED_ONLINE_LSE_F32, 1.0), ("gumbel_max_f32", RED_GUMBEL_MAX_F32, 1.0),
        ("affine_scan_f32", RED_AFFINE_SCAN_F32, 1.0), ("matrix_scan_f32", RED_MATRIX_SCAN_F32, 1.0),
    )
}


def leaf_tag(op: int, rank_index: int) -> int:
    return tag_interval(rank_index, rank_index + 1) if red_alg(op) == ALG_C2_INTERVAL else tag_weight(1)


def complete_tag(op: int, count: int) -> int:
    return tag_interval(0, count) if red_alg(op) == ALG_C2_INTERVAL else tag_weight(count)


# ---------------------------------------------------------------------------
# Executable Scalar Expression & Composable Monoid Combine IR
# ---------------------------------------------------------------------------

ScalarUnaryOp = Literal[
    "exp", "exp2", "log", "log2", "sqrt", "rsqrt", "abs", "neg",
    "tanh", "silu", "gelu", "relu", "sigmoid", "recip",
]
ScalarBinaryOp = Literal["add", "sub", "mul", "div", "max", "min", "pow"]
ScalarCmpOp = Literal["gt", "ge", "lt", "le", "eq", "ne"]

SCALAR_BINARY_OPS: frozenset[str] = frozenset({"add", "sub", "mul", "div", "max", "min", "pow"})
POINTWISE_ACTIVATION_OPS: frozenset[str] = frozenset({"silu", "gelu", "relu", "tanh"})
POINTWISE_EPILOGUE_FUSIBLE_OPS: frozenset[str] = POINTWISE_ACTIVATION_OPS | frozenset({"softcap", "scale"})
POINTWISE_BINARY_OPS: frozenset[str] = SCALAR_BINARY_OPS | frozenset({
    "swiglu", "geglu", "add_scale", "res_scale", "residual_add", "mul_slice", "bias_add",
    "silu_bwd", "gelu_bwd", "relu_bwd", "tanh_bwd", "sigmoid_bwd", "softcap_bwd", "swiglu_bwd", "geglu_bwd",
})
POINTWISE_NONLINEAR_OPS: frozenset[str] = frozenset({
    "silu", "gelu", "relu", "tanh", "sigmoid", "softcap", "swiglu", "geglu",
    "exp", "exp2", "log", "log2", "sqrt", "rsqrt", "abs", "recip", "pow",
    "mul", "div", "max", "min", "elementwise_nonlin", "bias_add", "add_const", "rsub_const",
})
POINTWISE_ADDITIVE_OPS: frozenset[str] = frozenset({
    "add", "c0_add", "residual_add", "elemwise_add", "elementwise", "copy",
})


class AlgebraicRole(str, Enum):
    """Closed 7-role structural classification of any linear-algebraic operator."""

    CONTRACTION = "contraction"
    STREAM_2C = "stream_2c"
    ROW_FOLD = "row_fold"
    INTERVAL_SCAN = "interval_scan"
    ELEMENTWISE = "elementwise"
    INDEX_MAP = "index_map"
    TRANSFER = "transfer"


@dataclass(frozen=True)
class OpAlgebraicTraits:
    """Single structural algebraic-trait descriptor consumed by DP, E-graph, AD, and backends."""

    role: AlgebraicRole
    sub_op: str = ""
    is_linear_in_basis: bool = True
    is_epilogue_fusible: bool = False
    supports_stream_ext: bool = False
    is_fusible_unary_epilogue: bool = False
    is_activation: bool = False
    is_norm: bool = False
    is_welford: bool = False
    is_norm_bwd: bool = False
    is_order_monoid: bool = False
    is_order_min: bool = False
    is_matrix_scan: bool = False
    is_recurrent_carry: bool = False
    scan_gain_hint: str = ""
    is_publish: bool = False
    is_repr_convert: bool = False
    is_rope: bool = False
    is_custom_monoid_fold: bool = False
    is_rematerializable: bool = False
    is_binary: bool = False
    is_additive: bool = False
    is_gated_act: bool = False
    is_bias_add: bool = False
    is_trans_a: bool = False
    is_trans_b: bool = True
    is_batched_contraction: bool = False
    is_dual_contract: bool = False
    is_wcodec: bool = False
    is_gathered_stream: bool = False
    is_ortho_invariant: bool = False
    collective_kind: str = ""

    @property
    def is_rms_norm(self) -> bool:
        return self.is_norm and not self.is_welford


@dataclass(frozen=True)
class MonoidAlgebraProps:
    """Structural algebraic properties of any monoid derived from ``MonoidCombineIR``."""

    canonical_name: str
    alg_class: int
    is_known: bool = True
    is_overwrite: bool = False
    is_sum_like: bool = False
    is_linear_scalar: bool = False
    is_nonlinear_coord: bool = False
    is_affine_scan: bool = False
    is_matrix_scan: bool = False
    is_welford: bool = False
    is_product: bool = False
    is_online_softmax: bool = False


def _expr_uses_binop(expr: ScalarExpr, ops: frozenset[str]) -> bool:
    if isinstance(expr, ScalarBinary):
        return expr.op in ops or _expr_uses_binop(expr.a, ops) or _expr_uses_binop(expr.b, ops)
    if isinstance(expr, ScalarUnary):
        return _expr_uses_binop(expr.x, ops)
    if isinstance(expr, ScalarSelect):
        return (
            _expr_uses_binop(expr.lhs, ops) or _expr_uses_binop(expr.rhs, ops)
            or _expr_uses_binop(expr.t_val, ops) or _expr_uses_binop(expr.f_val, ops)
        )
    return False


def classify_monoid_algebra(monoid: str | MonoidCombineIR) -> MonoidAlgebraProps:
    """Derive homomorphism/scan properties structurally from ``MonoidCombineIR`` or canonical name."""
    if isinstance(monoid, MonoidCombineIR):
        if monoid.alg_class == ALG_C2_INTERVAL:
            is_mat = monoid == MATRIX_SCAN_COMBINE_IR or (bool(monoid.scalar_carriers) and monoid.scalar_carriers[0] == "transition")
            return MonoidAlgebraProps(
                "c2_matrix_scan" if is_mat else "c2_affine_scan", ALG_C2_INTERVAL,
                is_affine_scan=not is_mat, is_matrix_scan=is_mat,
            )
        if monoid.alg_class == ALG_C0_COMM:
            is_ord = any(_expr_uses_binop(e, frozenset({"max", "min"})) for e in monoid.combine_exprs)
            is_prod = (not is_ord) and any(_expr_uses_binop(e, frozenset({"mul"})) for e in monoid.combine_exprs)
            if is_ord or is_prod:
                return MonoidAlgebraProps(
                    "c0_prod" if is_prod else "c0_order", ALG_C0_COMM,
                    is_nonlinear_coord=True, is_product=is_prod,
                )
            return MonoidAlgebraProps("c0_sum", ALG_C0_COMM, is_sum_like=True, is_linear_scalar=True)
        is_sm = monoid.is_standard_online_softmax()
        is_welf = monoid == WELFORD_COMBINE_IR
        return MonoidAlgebraProps(
            "c1_online_softmax" if is_sm else ("c1_welford" if is_welf else "c1_lifted"),
            ALG_C1_LIFTED, is_linear_scalar=True, is_welford=is_welf, is_online_softmax=is_sm,
        )
    key = str(monoid).strip().lower()
    if key == "overwrite":
        return MonoidAlgebraProps("overwrite", ALG_C0_COMM, is_overwrite=True, is_linear_scalar=True)
    if key in ("c0_prod", "prod", "mul"):
        return MonoidAlgebraProps("c0_prod", ALG_C0_COMM, is_nonlinear_coord=True, is_product=True)
    norm_key = key[3:] if key.startswith(("c0_", "c1_", "c2_")) else key
    if (cir := BUILTIN_COMBINE_IRS.get(norm_key)) is not None:
        return classify_monoid_algebra(cir)
    return MonoidAlgebraProps(key, ALG_NONE, is_known=False)



@dataclass(frozen=True)
class ScalarConst:
    value: float


@dataclass(frozen=True)
class ScalarVar:
    name: str


@dataclass(frozen=True)
class ScalarUnary:
    op: ScalarUnaryOp
    x: ScalarExpr


@dataclass(frozen=True)
class ScalarBinary:
    op: ScalarBinaryOp
    a: ScalarExpr
    b: ScalarExpr


@dataclass(frozen=True)
class ScalarSelect:
    cmp_op: ScalarCmpOp
    lhs: ScalarExpr
    rhs: ScalarExpr
    t_val: ScalarExpr
    f_val: ScalarExpr


ScalarExpr = ScalarConst | ScalarVar | ScalarUnary | ScalarBinary | ScalarSelect


def eval_scalar_expr(expr: ScalarExpr, env: Mapping[str, float]) -> float:
    if isinstance(expr, ScalarConst):
        return float(expr.value)
    if isinstance(expr, ScalarVar):
        return float(env[expr.name])
    if isinstance(expr, ScalarUnary):
        v = eval_scalar_expr(expr.x, env)
        uop = expr.op
        if uop == "exp": return math.exp(min(88.0, max(-88.0, v)))
        if uop == "exp2": return math.pow(2.0, min(126.0, max(-126.0, v)))
        if uop == "log": return math.log(max(1e-38, v))
        if uop == "log2": return math.log2(max(1e-38, v))
        if uop == "sqrt": return math.sqrt(max(0.0, v))
        if uop == "rsqrt": return 1.0 / math.sqrt(max(1e-38, v))
        if uop == "abs": return abs(v)
        if uop == "neg": return -v
        if uop == "tanh": return math.tanh(v)
        if uop == "relu": return v if v > 0.0 else 0.0
        if uop == "sigmoid": return 1.0 / (1.0 + math.exp(-min(88.0, max(-88.0, v))))
        if uop == "silu": return v / (1.0 + math.exp(-min(88.0, max(-88.0, v))))
        if uop == "gelu": return 0.5 * v * (1.0 + math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))
        if uop == "recip": return 1.0 / v if v != 0.0 else 0.0
        raise ValueError(f"Unsupported ScalarUnary op={uop!r}")
    if isinstance(expr, ScalarBinary):
        a, b = eval_scalar_expr(expr.a, env), eval_scalar_expr(expr.b, env)
        bop = expr.op
        if bop == "add": return a + b
        if bop == "sub": return a - b
        if bop == "mul": return a * b
        if bop == "div": return a / b if b != 0.0 else 0.0
        if bop == "max": return a if a >= b else b
        if bop == "min": return a if a <= b else b
        if bop == "pow": return math.pow(max(0.0, a), b)
        raise ValueError(f"Unsupported ScalarBinary op={bop!r}")
    if isinstance(expr, ScalarSelect):
        l, r = eval_scalar_expr(expr.lhs, env), eval_scalar_expr(expr.rhs, env)
        cmp_ok = {
            "gt": l > r, "ge": l >= r, "lt": l < r, "le": l <= r, "eq": l == r, "ne": l != r,
        }[expr.cmp_op]
        return eval_scalar_expr(expr.t_val if cmp_ok else expr.f_val, env)
    raise TypeError(f"Unsupported ScalarExpr: {type(expr)!r}")


@dataclass(frozen=True)
class MonoidCombineIR:
    """Executable algebraic combine semantics for any C0 / C1 / C2 streaming reduction or scan.

    Scalar carriers live in ``scalar_carriers`` (``len == K_s``).
    An optional rank-1 vector accumulator (for 2-contract streaming folds such as online softmax,
    Boltzmann/polynomial kernel attention, or custom streaming weighted averages) is governed by
    ``vector_update = (alpha_prev_scale, beta_new_weight)`` evaluated over
    ``{a_<c>, b_<c>, new_<c>, x}`` and finalized by ``vector_finalize`` over
    ``{<c>, acc_o}``.
    """

    alg_class: int
    scalar_carriers: tuple[str, ...]
    identities: tuple[float, ...]
    lift_exprs: tuple[ScalarExpr, ...]
    combine_exprs: tuple[ScalarExpr, ...]
    finalize_exprs: tuple[ScalarExpr, ...]
    vector_carrier_name: str = ""
    vector_update: tuple[ScalarExpr, ScalarExpr] | None = None
    vector_finalize: ScalarExpr | None = None
    is_associative: bool = True
    is_commutative: bool = True

    def __post_init__(self) -> None:
        k = len(self.scalar_carriers)
        if len(self.identities) != k or len(self.lift_exprs) != k or len(self.combine_exprs) != k:
            raise ValueError(
                f"MonoidCombineIR arity mismatch: carriers={k}, id={len(self.identities)}, "
                f"lift={len(self.lift_exprs)}, combine={len(self.combine_exprs)}"
            )
        if (self.vector_update is None) != (not self.vector_carrier_name):
            raise ValueError("MonoidCombineIR vector_carrier_name and vector_update must be set together")

    @property
    def has_vector_carrier(self) -> bool:
        return self.vector_update is not None

    @property
    def requires_rescaling(self) -> bool:
        if self.vector_update is None:
            return self.alg_class == ALG_C1_LIFTED and len(self.scalar_carriers) >= 2 and self.scalar_carriers[0] == "m"
        alpha = self.vector_update[0]
        return not (isinstance(alpha, ScalarConst) and alpha.value == 1.0)

    @property
    def scalar_carrier_bytes(self) -> int:
        return len(self.scalar_carriers) * 4

    def is_standard_online_softmax(self) -> bool:
        return self == ONLINE_SOFTMAX_COMBINE_IR

    def eval_stream(self, xs: tuple[float, ...], vs: tuple[tuple[float, ...], ...] | None = None) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
        state = list(self.identities)
        vec_acc: list[float] | None = [0.0] * len(vs[0]) if (self.has_vector_carrier and vs) else None
        for idx, xv in enumerate(xs):
            lifted = [eval_scalar_expr(e, {"x": float(xv)}) for e in self.lift_exprs]
            env: dict[str, float] = {"x": float(xv)}
            for ci, cn in enumerate(self.scalar_carriers):
                env[f"a_{cn}"] = state[ci]
                env[f"b_{cn}"] = lifted[ci]
            new_state = [eval_scalar_expr(e, env) for e in self.combine_exprs]
            for ci, cn in enumerate(self.scalar_carriers):
                env[f"new_{cn}"] = new_state[ci]
            if self.vector_update is not None and vec_acc is not None and vs is not None:
                alpha = eval_scalar_expr(self.vector_update[0], env)
                beta = eval_scalar_expr(self.vector_update[1], env)
                vrow = vs[idx]
                vec_acc = [alpha * vec_acc[d] + beta * float(vrow[d]) for d in range(len(vec_acc))]
            state = new_state
        fenv = {cn: state[ci] for ci, cn in enumerate(self.scalar_carriers)}
        fenv["count_n"] = float(len(xs))
        scal_out = tuple(eval_scalar_expr(e, fenv) for e in self.finalize_exprs)
        vec_out: tuple[float, ...] | None = None
        if vec_acc is not None and self.vector_finalize is not None:
            vec_out = tuple(eval_scalar_expr(self.vector_finalize, {**fenv, self.vector_carrier_name: val}) for val in vec_acc)
        return scal_out, vec_out


_C = ScalarConst
_V = ScalarVar
_U = ScalarUnary
_B = ScalarBinary
_S = ScalarSelect

SUM_COMBINE_IR = MonoidCombineIR(
    ALG_C0_COMM, ("acc",), (0.0,), (_V("x"),), (_B("add", _V("a_acc"), _V("b_acc")),), (_V("acc"),),
)
MAX_COMBINE_IR = MonoidCombineIR(
    ALG_C0_COMM, ("acc",), (-1e30,), (_V("x"),), (_B("max", _V("a_acc"), _V("b_acc")),), (_V("acc"),),
)
MIN_COMBINE_IR = MonoidCombineIR(
    ALG_C0_COMM, ("acc",), (1e30,), (_V("x"),), (_B("min", _V("a_acc"), _V("b_acc")),), (_V("acc"),),
)
_M_NEW = _B("max", _V("a_m"), _V("b_m"))
_L_COMB = _B(
    "add",
    _B("mul", _V("a_l"), _U("exp", _B("sub", _V("a_m"), _M_NEW))),
    _B("mul", _V("b_l"), _U("exp", _B("sub", _V("b_m"), _M_NEW))),
)
ONLINE_LSE_COMBINE_IR = MonoidCombineIR(
    ALG_C1_LIFTED,
    ("m", "l"),
    (-1e30, 0.0),
    (_V("x"), _C(1.0)),
    (_M_NEW, _L_COMB),
    (_B("add", _V("m"), _U("log", _B("max", _V("l"), _C(1e-38)))),),
)
ONLINE_SOFTMAX_COMBINE_IR = MonoidCombineIR(
    ALG_C1_LIFTED,
    ("m", "l"),
    (-1e30, 0.0),
    (_V("x"), _C(1.0)),
    (_M_NEW, _L_COMB),
    (_B("add", _V("m"), _U("log", _B("max", _V("l"), _C(1e-38)))),),
    vector_carrier_name="acc_o",
    vector_update=(
        _U("exp", _B("sub", _V("a_m"), _V("new_m"))),
        _B("mul", _V("b_l"), _U("exp", _B("sub", _V("b_m"), _V("new_m")))),
    ),
    vector_finalize=_B("div", _V("acc_o"), _B("max", _V("l"), _C(1e-38))),
)
_WN_NEW = _B("add", _V("a_n"), _V("b_n"))
_WN_SAFE = _B("max", _WN_NEW, _C(1.0))
_WDELTA = _B("sub", _V("b_mean"), _V("a_mean"))
WELFORD_COMBINE_IR = MonoidCombineIR(
    ALG_C1_LIFTED,
    ("n", "mean", "m2"),
    (0.0, 0.0, 0.0),
    (_C(1.0), _V("x"), _C(0.0)),
    (
        _WN_NEW,
        _B("div", _B("add", _B("mul", _V("a_n"), _V("a_mean")), _B("mul", _V("b_n"), _V("b_mean"))), _WN_SAFE),
        _B(
            "add",
            _B("add", _V("a_m2"), _V("b_m2")),
            _B("div", _B("mul", _B("mul", _WDELTA, _WDELTA), _B("mul", _V("a_n"), _V("b_n"))), _WN_SAFE),
        ),
    ),
    (_V("mean"), _B("div", _V("m2"), _B("max", _V("n"), _C(1.0)))),
)
GUMBEL_MAX_COMBINE_IR = MonoidCombineIR(
    ALG_C1_LIFTED,
    ("key_max", "win_id", "lse"),
    (-1e30, -1.0, -1e30),
    (_V("x"), _C(0.0), _V("x")),
    (
        _B("max", _V("a_key_max"), _V("b_key_max")),
        _S("ge", _V("a_key_max"), _V("b_key_max"), _V("a_win_id"), _V("b_win_id")),
        _B(
            "add",
            _B("max", _V("a_lse"), _V("b_lse")),
            _U("log", _B("add", _C(1.0), _U("exp", _U("neg", _U("abs", _B("sub", _V("a_lse"), _V("b_lse"))))))),
        ),
    ),
    (_V("key_max"), _V("win_id"), _V("lse")),
)
AFFINE_SCAN_COMBINE_IR = MonoidCombineIR(
    ALG_C2_INTERVAL,
    ("decay", "state"),
    (1.0, 0.0),
    (_V("a"), _V("x")),
    (_B("mul", _V("a_decay"), _V("b_decay")), _B("add", _B("mul", _V("b_decay"), _V("a_state")), _V("b_state"))),
    (_V("state"),),
    is_associative=True,
    is_commutative=False,
)
MATRIX_SCAN_COMBINE_IR = MonoidCombineIR(
    ALG_C2_INTERVAL,
    ("transition", "state"),
    (1.0, 0.0),
    (_V("a"), _V("x")),
    (_B("mul", _V("a_transition"), _V("b_transition")), _B("add", _B("mul", _V("b_transition"), _V("a_state")), _V("b_state"))),
    (_V("state"),),
    is_associative=True,
    is_commutative=False,
)

BUILTIN_COMBINE_IRS: dict[str, MonoidCombineIR] = {
    "sum": SUM_COMBINE_IR,
    "add": SUM_COMBINE_IR,
    "c0_add": SUM_COMBINE_IR,
    "max": MAX_COMBINE_IR,
    "min": MIN_COMBINE_IR,
    "online_softmax": ONLINE_SOFTMAX_COMBINE_IR,
    "online_lse": ONLINE_LSE_COMBINE_IR,
    "welford": WELFORD_COMBINE_IR,
    "gumbel_max": GUMBEL_MAX_COMBINE_IR,
    "affine_scan": AFFINE_SCAN_COMBINE_IR,
    "matrix_scan": MATRIX_SCAN_COMBINE_IR,
}


def builtin_combine_ir(kind: str) -> MonoidCombineIR:
    key = str(kind).strip().lower()
    if key in BUILTIN_COMBINE_IRS:
        return BUILTIN_COMBINE_IRS[key]
    return SUM_COMBINE_IR


__all__ = [
    "AFFINE_SCAN_COMBINE_IR", "ALG_C0_COMM", "ALG_C1_LIFTED", "ALG_C2_INTERVAL", "ALG_NONE",
    "AlgebraicOp", "AlgebraicRole", "BUILTIN_COMBINE_IRS", "GUMBEL_MAX_COMBINE_IR", "LINEAR_SUM_OPS",
    "MATRIX_SCAN_COMBINE_IR", "MAX_COMBINE_IR", "MIN_COMBINE_IR", "MonoidAlgebraProps", "MonoidCombineIR",
    "MonoidKind", "ONLINE_LSE_COMBINE_IR", "ONLINE_SOFTMAX_COMBINE_IR", "OpAlgebraicTraits",
    "POINTWISE_ACTIVATION_OPS", "POINTWISE_ADDITIVE_OPS", "POINTWISE_BINARY_OPS",
    "POINTWISE_EPILOGUE_FUSIBLE_OPS", "POINTWISE_NONLINEAR_OPS", "PURE_MONOIDS",
    "PureMonoid", "REGISTRY", "RED_AFFINE_SCAN_F32", "RED_GUMBEL_MAX_F32", "RED_MATRIX_SCAN_F32",
    "RED_MAX_BF16", "RED_MAX_F16", "RED_MAX_F32", "RED_MIN_BF16", "RED_MIN_F16", "RED_MIN_F32",
    "RED_NONE", "RED_ONLINE_LSE_F32", "RED_ONLINE_SOFTMAX_F32", "RED_SUM_BF16", "RED_SUM_F16",
    "RED_SUM_F32", "RED_SUM_HAD_I6", "RED_SUM_HAD_I8", "RED_SUM_I32", "RED_SUM_I64",
    "RED_WELFORD_F32", "SCALAR_BINARY_OPS", "SUM_COMBINE_IR", "ScalarBinary", "ScalarBinaryOp", "ScalarCmpOp",
    "ScalarConst", "ScalarExpr", "ScalarSelect", "ScalarUnary", "ScalarUnaryOp", "ScalarVar",
    "WELFORD_COMBINE_IR", "builtin_combine_ir", "classify_monoid_algebra", "complete_tag", "eval_scalar_expr",
    "is_linear_coalescable_sum", "leaf_tag", "monoid_of_op", "red_alg", "red_op",
    "resolve_wire_op", "tag_interval", "tag_weight",
]
