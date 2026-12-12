# SPDX-License-Identifier: Apache-2.0
"""Switch-side algebraic reduction monoids and wire-op bindings.

Pure Python stdlib only.
"""

from __future__ import annotations

from .codec_types import ExecCodomain

from collections.abc import Mapping, Sequence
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
_HW_UNARY_ACTIVATIONS: frozenset[str] = frozenset({"silu", "gelu", "relu", "tanh"})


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


def _expr_has_nonzero_const(expr: ScalarExpr) -> bool:
    if isinstance(expr, ScalarConst):
        return float(expr.value) != 0.0
    if isinstance(expr, ScalarBinary):
        return _expr_has_nonzero_const(expr.a) or _expr_has_nonzero_const(expr.b)
    if isinstance(expr, ScalarUnary):
        return _expr_has_nonzero_const(expr.x)
    if isinstance(expr, ScalarSelect):
        return (
            _expr_has_nonzero_const(expr.lhs) or _expr_has_nonzero_const(expr.rhs)
            or _expr_has_nonzero_const(expr.t_val) or _expr_has_nonzero_const(expr.f_val)
        )
    return False


def _is_pure_linear_add(expr: ScalarExpr) -> bool:
    """True iff expr is a homogeneous linear combination using only add/sub of variables (or 0)."""
    if isinstance(expr, ScalarVar):
        return True
    if isinstance(expr, ScalarConst):
        return float(expr.value) == 0.0
    if isinstance(expr, ScalarBinary):
        return expr.op in ("add", "sub") and _is_pure_linear_add(expr.a) and _is_pure_linear_add(expr.b)
    return False


def _is_pure_order_expr(expr: ScalarExpr) -> bool:
    """True iff expr uses only max/min of variables (positive-scale equivariant, zero shifts/selects)."""
    if isinstance(expr, ScalarVar):
        return True
    if isinstance(expr, ScalarBinary):
        return expr.op in ("max", "min") and _is_pure_order_expr(expr.a) and _is_pure_order_expr(expr.b)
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
            if len(monoid.combine_exprs) == 1 and isinstance(monoid.combine_exprs[0], ScalarVar) and monoid.scalar_carriers and monoid.combine_exprs[0].name == f"b_{monoid.scalar_carriers[0]}":
                return MonoidAlgebraProps("overwrite", ALG_C0_COMM, is_overwrite=True, is_linear_scalar=True)
            if all(_is_pure_linear_add(e) for e in monoid.combine_exprs) and all(float(v) == 0.0 for v in monoid.identities):
                return MonoidAlgebraProps("c0_sum", ALG_C0_COMM, is_sum_like=True, is_linear_scalar=True)
            if all(_is_pure_order_expr(e) for e in monoid.combine_exprs) and any(_expr_uses_binop(e, frozenset({"max", "min"})) for e in monoid.combine_exprs):
                return MonoidAlgebraProps("c0_order", ALG_C0_COMM, is_nonlinear_coord=True, is_product=False)
            is_prod = any(_expr_uses_binop(e, frozenset({"mul"})) for e in monoid.combine_exprs)
            return MonoidAlgebraProps(
                "c0_prod" if is_prod else "c0_nonlinear", ALG_C0_COMM,
                is_nonlinear_coord=True, is_product=True,
            )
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


import struct as _struct

# Exact IEEE-754 float32 value of 1e-30f (1.0000000031710769e-30) so Python scalar eval/AD,
# Apple AIR float32, and SM120 CUDA float32 share the bit-identical clamping boundary.
SCALAR_POS_EPS: float = float(_struct.unpack("<f", _struct.pack("<f", 1.0e-30))[0])
SCALAR_EXP_CLAMP: float = 88.0
SCALAR_EXP2_CLAMP: float = 126.0


def eval_scalar_expr(expr: ScalarExpr, env: Mapping[str, float]) -> float:
    if isinstance(expr, ScalarConst):
        return float(expr.value)
    if isinstance(expr, ScalarVar):
        return float(env[expr.name])
    if isinstance(expr, ScalarUnary):
        v = eval_scalar_expr(expr.x, env)
        uop = expr.op
        if uop == "exp": return math.exp(min(SCALAR_EXP_CLAMP, max(-SCALAR_EXP_CLAMP, v)))
        if uop == "exp2": return math.pow(2.0, min(SCALAR_EXP2_CLAMP, max(-SCALAR_EXP2_CLAMP, v)))
        if uop == "log": return math.log(max(SCALAR_POS_EPS, v))
        if uop == "log2": return math.log2(max(SCALAR_POS_EPS, v))
        if uop == "sqrt": return math.sqrt(max(0.0, v))
        if uop == "rsqrt": return 1.0 / math.sqrt(max(SCALAR_POS_EPS, v))
        if uop == "abs": return abs(v)
        if uop == "neg": return -v
        if uop == "tanh": return math.tanh(v)
        if uop == "relu": return v if v > 0.0 else 0.0
        if uop == "sigmoid": return 1.0 / (1.0 + math.exp(-min(SCALAR_EXP_CLAMP, max(-SCALAR_EXP_CLAMP, v))))
        if uop == "silu": return v / (1.0 + math.exp(-min(SCALAR_EXP_CLAMP, max(-SCALAR_EXP_CLAMP, v))))
        if uop == "gelu": return 0.5 * v * (1.0 + math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))
        if uop == "recip": return 1.0 / v if abs(v) >= SCALAR_POS_EPS else 0.0
        raise ValueError(f"Unsupported ScalarUnary op={uop!r}")
    if isinstance(expr, ScalarBinary):
        a, b = eval_scalar_expr(expr.a, env), eval_scalar_expr(expr.b, env)
        bop = expr.op
        if bop == "add": return a + b
        if bop == "sub": return a - b
        if bop == "mul": return a * b
        if bop == "div": return a / b if abs(b) >= SCALAR_POS_EPS else 0.0
        if bop == "max": return a if a >= b else b
        if bop == "min": return a if a <= b else b
        if bop == "pow":
            if b == 0.0:
                return 1.0
            if a <= SCALAR_POS_EPS:
                return 0.0
            return math.exp(min(SCALAR_EXP_CLAMP, max(-SCALAR_EXP_CLAMP, b * math.log(a))))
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

    def combine_partials(
        self,
        a_state: Sequence[float],
        b_state: Sequence[float],
        a_vec: Sequence[float] | None = None,
        b_vec: Sequence[float] | None = None,
    ) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
        """Combine two partial monoid carriers ``(a_state, a_vec) (+) (b_state, b_vec)``."""
        env: dict[str, float] = {}
        for ci, cn in enumerate(self.scalar_carriers):
            env[f"a_{cn}"] = float(a_state[ci])
            env[f"b_{cn}"] = float(b_state[ci])
        new_state = tuple(eval_scalar_expr(e, env) for e in self.combine_exprs)
        for ci, cn in enumerate(self.scalar_carriers):
            env[f"new_{cn}"] = new_state[ci]
        new_vec: tuple[float, ...] | None = None
        if self.vector_update is not None and a_vec is not None and b_vec is not None:
            alpha = eval_scalar_expr(self.vector_update[0], env)
            if self.is_commutative:
                swapped: dict[str, float] = {}
                for ci, cn in enumerate(self.scalar_carriers):
                    swapped[f"a_{cn}"] = float(b_state[ci])
                    swapped[f"b_{cn}"] = float(a_state[ci])
                    swapped[f"new_{cn}"] = new_state[ci]
                beta = eval_scalar_expr(self.vector_update[0], swapped)
            else:
                beta = eval_scalar_expr(self.vector_update[1], env)
            new_vec = tuple(alpha * float(a_vec[d]) + beta * float(b_vec[d]) for d in range(len(a_vec)))
        return new_state, new_vec

    def eval_partial(
        self,
        xs: Sequence[float],
        vs: Sequence[Sequence[float]] | None = None,
        *,
        aux_as: Sequence[float] | None = None,
    ) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
        """Fold a sequence into an unfinalized monoid carrier ``(scalar_state, vec_acc)``."""
        state = list(self.identities)
        vec_acc: list[float] | None = [0.0] * len(vs[0]) if (self.has_vector_carrier and vs) else None
        for idx, xv in enumerate(xs):
            lift_env: dict[str, float] = {"x": float(xv)}
            if aux_as is not None:
                lift_env["a"] = float(aux_as[idx])
            lifted = [eval_scalar_expr(e, lift_env) for e in self.lift_exprs]
            env: dict[str, float] = dict(lift_env)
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
        return tuple(state), (tuple(vec_acc) if vec_acc is not None else None)

    def finalize_state(
        self,
        state: Sequence[float],
        vec_acc: Sequence[float] | None = None,
        *,
        count_n: float = 0.0,
    ) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
        """Finalize a monoid carrier into observable scalar and vector outputs."""
        fenv = {cn: float(state[ci]) for ci, cn in enumerate(self.scalar_carriers)}
        fenv["count_n"] = float(count_n)
        scal_out = tuple(eval_scalar_expr(e, fenv) for e in self.finalize_exprs)
        vec_out: tuple[float, ...] | None = None
        if vec_acc is not None and self.vector_finalize is not None:
            vec_out = tuple(eval_scalar_expr(self.vector_finalize, {**fenv, self.vector_carrier_name: float(val)}) for val in vec_acc)
        return scal_out, vec_out

    def eval_stream(self, xs: tuple[float, ...], vs: tuple[tuple[float, ...], ...] | None = None, *, aux_as: tuple[float, ...] | None = None) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
        state, vec_acc = self.eval_partial(xs, vs, aux_as=aux_as)
        return self.finalize_state(state, vec_acc, count_n=float(len(xs)))


_C = ScalarConst
_V = ScalarVar
_U = ScalarUnary
_B = ScalarBinary
_S = ScalarSelect

SUM_COMBINE_IR = MonoidCombineIR(
    ALG_C0_COMM, ("acc",), (0.0,), (_V("x"),), (_B("add", _V("a_acc"), _V("b_acc")),), (_V("acc"),),
)
OVERWRITE_COMBINE_IR = MonoidCombineIR(
    ALG_C0_COMM, ("out",), (0.0,), (_V("x"),), (_V("b_out"),), (_V("out"),),
    is_associative=True, is_commutative=False,
)
MAX_COMBINE_IR = MonoidCombineIR(
    ALG_C0_COMM, ("acc",), (-1e30,), (_V("x"),), (_B("max", _V("a_acc"), _V("b_acc")),), (_V("acc"),),
)
MIN_COMBINE_IR = MonoidCombineIR(
    ALG_C0_COMM, ("acc",), (1e30,), (_V("x"),), (_B("min", _V("a_acc"), _V("b_acc")),), (_V("acc"),),
)
PROD_COMBINE_IR = MonoidCombineIR(
    ALG_C0_COMM, ("acc",), (1.0,), (_V("x"),), (_B("mul", _V("a_acc"), _V("b_acc")),), (_V("acc"),),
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
    (_B("add", _V("m"), _U("log", _B("max", _V("l"), _C(1e-30)))),),
)
ONLINE_SOFTMAX_COMBINE_IR = MonoidCombineIR(
    ALG_C1_LIFTED,
    ("m", "l"),
    (-1e30, 0.0),
    (_V("x"), _C(1.0)),
    (_M_NEW, _L_COMB),
    (_B("add", _V("m"), _U("log", _B("max", _V("l"), _C(1e-30)))),),
    vector_carrier_name="acc_o",
    vector_update=(
        _U("exp", _B("sub", _V("a_m"), _V("new_m"))),
        _B("mul", _V("b_l"), _U("exp", _B("sub", _V("b_m"), _V("new_m")))),
    ),
    vector_finalize=_B("div", _V("acc_o"), _B("max", _V("l"), _C(1e-30))),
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
    (_B("mul", _V("b_transition"), _V("a_transition")), _B("add", _B("mul", _V("b_transition"), _V("a_state")), _V("b_state"))),
    (_V("state"),),
    is_associative=True,
    is_commutative=False,
)


def combine_matrix_scan_partials(
    left_a: Sequence[float],
    left_h: Sequence[float],
    right_a: Sequence[float],
    right_h: Sequence[float],
    dk: int,
    dv: int,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compose left interval ``(A_L, H_L)`` followed by right interval ``(A_R, H_R)``: ``(A_R @ A_L, A_R @ H_L + H_R)``."""
    k, v = max(1, int(dk)), max(1, int(dv))
    new_a = [0.0] * (k * k)
    for i in range(k):
        for j in range(k):
            acc = 0.0
            for m in range(k):
                acc += float(right_a[i * k + m]) * float(left_a[m * k + j])
            new_a[i * k + j] = acc
    new_h = [0.0] * (k * v)
    for i in range(k):
        for j in range(v):
            acc = float(right_h[i * v + j])
            for m in range(k):
                acc += float(right_a[i * k + m]) * float(left_h[m * v + j])
            new_h[i * v + j] = acc
    return tuple(new_a), tuple(new_h)


def eval_matrix_scan_partial(
    transitions: Sequence[Sequence[float]],
    inputs: Sequence[Sequence[float]],
    dk: int,
    dv: int,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Evaluate exact sequential non-commuting matrix scan over a slice ``(A_t, B_t)`` -> ``(A_total, H_total)``."""
    k, v = max(1, int(dk)), max(1, int(dv))
    cur_a: tuple[float, ...] = tuple(1.0 if i == j else 0.0 for i in range(k) for j in range(k))
    cur_h: tuple[float, ...] = tuple(0.0 for _ in range(k * v))
    for a_t, b_t in zip(transitions, inputs):
        cur_a, cur_h = combine_matrix_scan_partials(cur_a, cur_h, a_t, b_t, k, v)
    return cur_a, cur_h

BUILTIN_COMBINE_IRS: dict[str, MonoidCombineIR] = {
    "overwrite": OVERWRITE_COMBINE_IR,
    "sum": SUM_COMBINE_IR,
    "add": SUM_COMBINE_IR,
    "c0_add": SUM_COMBINE_IR,
    "c0_sum": SUM_COMBINE_IR,
    "prod": PROD_COMBINE_IR,
    "c0_prod": PROD_COMBINE_IR,
    "mul": PROD_COMBINE_IR,
    "c0_mul": PROD_COMBINE_IR,
    "max": MAX_COMBINE_IR,
    "c0_max": MAX_COMBINE_IR,
    "min": MIN_COMBINE_IR,
    "c0_min": MIN_COMBINE_IR,
    "online_softmax": ONLINE_SOFTMAX_COMBINE_IR,
    "c1_online_softmax": ONLINE_SOFTMAX_COMBINE_IR,
    "online_softmax_cp": ONLINE_SOFTMAX_COMBINE_IR,
    "online_lse": ONLINE_LSE_COMBINE_IR,
    "c1_online_lse": ONLINE_LSE_COMBINE_IR,
    "welford": WELFORD_COMBINE_IR,
    "c1_welford": WELFORD_COMBINE_IR,
    "gumbel_max": GUMBEL_MAX_COMBINE_IR,
    "c1_gumbel_max": GUMBEL_MAX_COMBINE_IR,
    "affine_scan": AFFINE_SCAN_COMBINE_IR,
    "c2_affine_scan": AFFINE_SCAN_COMBINE_IR,
    "affine_scan_fwd": AFFINE_SCAN_COMBINE_IR,
    "affine_scan_rev": AFFINE_SCAN_COMBINE_IR,
    "prefix_scan": AFFINE_SCAN_COMBINE_IR,
    "suffix_scan": AFFINE_SCAN_COMBINE_IR,
    "c2_scan": AFFINE_SCAN_COMBINE_IR,
    "c2_prefix_scan": AFFINE_SCAN_COMBINE_IR,
    "matrix_scan": MATRIX_SCAN_COMBINE_IR,
    "c2_matrix_scan": MATRIX_SCAN_COMBINE_IR,
}

RMS_SQ_SUM_COMBINE_IR: MonoidCombineIR = MonoidCombineIR(
    ALG_C0_COMM, ("ss",), (0.0,),
    (_B("mul", _V("x"), _V("x")),),
    (_B("add", _V("a_ss"), _V("b_ss")),),
    (_V("ss"),),
    is_associative=True, is_commutative=True,
)
BUILTIN_COMBINE_IRS["rms_sq_sum"] = RMS_SQ_SUM_COMBINE_IR


def builtin_combine_ir(kind: str) -> MonoidCombineIR:
    key = str(kind).strip().lower()
    if key in BUILTIN_COMBINE_IRS:
        return BUILTIN_COMBINE_IRS[key]
    return SUM_COMBINE_IR


# ---------------------------------------------------------------------------
# ScalarExpr Structural Calculus & Closed TileOp Sum Type
# ---------------------------------------------------------------------------

def scalar_expr_vars(expr: ScalarExpr) -> frozenset[str]:
    if isinstance(expr, ScalarConst): return frozenset()
    if isinstance(expr, ScalarVar): return frozenset({expr.name})
    if isinstance(expr, ScalarUnary): return scalar_expr_vars(expr.x)
    if isinstance(expr, ScalarBinary): return scalar_expr_vars(expr.a) | scalar_expr_vars(expr.b)
    return scalar_expr_vars(expr.lhs) | scalar_expr_vars(expr.rhs) | scalar_expr_vars(expr.t_val) | scalar_expr_vars(expr.f_val)


def scalar_expr_is_linear(expr: ScalarExpr, wrt: frozenset[str] | None = None) -> bool:
    if isinstance(expr, ScalarConst): return expr.value == 0.0
    if isinstance(expr, ScalarVar): return True
    if isinstance(expr, ScalarUnary): return expr.op == "neg" and scalar_expr_is_linear(expr.x, wrt)
    if isinstance(expr, ScalarBinary):
        if expr.op in ("add", "sub"): return scalar_expr_is_linear(expr.a, wrt) and scalar_expr_is_linear(expr.b, wrt)
        va, vb = scalar_expr_vars(expr.a), scalar_expr_vars(expr.b)
        if wrt is not None: va, vb = va & wrt, vb & wrt
        if expr.op == "mul":
            return (not va and scalar_expr_is_linear(expr.b, wrt)) or (not vb and scalar_expr_is_linear(expr.a, wrt))
        if expr.op == "div":
            return (not vb) and scalar_expr_is_linear(expr.a, wrt)
    return False


def scalar_expr_is_additive(expr: ScalarExpr) -> bool:
    if isinstance(expr, ScalarConst): return expr.value == 0.0
    if isinstance(expr, ScalarVar): return True
    if isinstance(expr, ScalarUnary): return expr.op == "neg" and scalar_expr_is_additive(expr.x)
    if isinstance(expr, ScalarBinary): return expr.op in ("add", "sub") and scalar_expr_is_additive(expr.a) and scalar_expr_is_additive(expr.b)
    return False


def scalar_expr_unary_activation(expr: ScalarExpr) -> str | None:
    if isinstance(expr, ScalarUnary) and expr.x == ScalarVar("x") and expr.op in _HW_UNARY_ACTIVATIONS:
        return expr.op
    return None


def scalar_expr_subst(expr: ScalarExpr, var: str, repl: ScalarExpr) -> ScalarExpr:
    if isinstance(expr, ScalarConst): return expr
    if isinstance(expr, ScalarVar): return repl if expr.name == var else expr
    if isinstance(expr, ScalarUnary): return ScalarUnary(expr.op, scalar_expr_subst(expr.x, var, repl))
    if isinstance(expr, ScalarBinary): return ScalarBinary(expr.op, scalar_expr_subst(expr.a, var, repl), scalar_expr_subst(expr.b, var, repl))
    if isinstance(expr, ScalarSelect):
        return ScalarSelect(
            expr.cmp_op,
            scalar_expr_subst(expr.lhs, var, repl),
            scalar_expr_subst(expr.rhs, var, repl),
            scalar_expr_subst(expr.t_val, var, repl),
            scalar_expr_subst(expr.f_val, var, repl),
        )
    raise TypeError(f"Unsupported ScalarExpr: {type(expr)!r}")


def scalar_expr_is_fusible_unary(expr: ScalarExpr) -> bool:
    return len(scalar_expr_vars(expr)) <= 1


def _s_add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr:
    if isinstance(a, ScalarConst) and a.value == 0.0: return b
    if isinstance(b, ScalarConst) and b.value == 0.0: return a
    if isinstance(a, ScalarConst) and isinstance(b, ScalarConst): return ScalarConst(a.value + b.value)
    return ScalarBinary("add", a, b)


def _s_sub(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr:
    if isinstance(b, ScalarConst) and b.value == 0.0: return a
    if isinstance(a, ScalarConst) and a.value == 0.0: return _s_neg(b)
    if isinstance(a, ScalarConst) and isinstance(b, ScalarConst): return ScalarConst(a.value - b.value)
    return ScalarBinary("sub", a, b)


def _s_neg(a: ScalarExpr) -> ScalarExpr:
    if isinstance(a, ScalarConst): return ScalarConst(-a.value)
    if isinstance(a, ScalarUnary) and a.op == "neg": return a.x
    return ScalarUnary("neg", a)


def _s_mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr:
    if (isinstance(a, ScalarConst) and a.value == 0.0) or (isinstance(b, ScalarConst) and b.value == 0.0): return ScalarConst(0.0)
    if isinstance(a, ScalarConst) and a.value == 1.0: return b
    if isinstance(b, ScalarConst) and b.value == 1.0: return a
    if isinstance(a, ScalarConst) and a.value == -1.0: return _s_neg(b)
    if isinstance(b, ScalarConst) and b.value == -1.0: return _s_neg(a)
    if isinstance(a, ScalarConst) and isinstance(b, ScalarConst): return ScalarConst(a.value * b.value)
    return ScalarBinary("mul", a, b)


def _s_div(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr:
    if isinstance(a, ScalarConst) and a.value == 0.0: return ScalarConst(0.0)
    if isinstance(b, ScalarConst) and b.value == 1.0: return a
    if isinstance(a, ScalarConst) and isinstance(b, ScalarConst) and b.value != 0.0: return ScalarConst(a.value / b.value)
    return ScalarBinary("div", a, b)


def scalar_expr_diff(expr: ScalarExpr, var: str) -> ScalarExpr:
    """Symbolic partial derivative ``d(expr)/d(var)`` over ``ScalarExpr``."""
    if isinstance(expr, ScalarConst): return ScalarConst(0.0)
    if isinstance(expr, ScalarVar): return ScalarConst(1.0 if expr.name == var else 0.0)
    if isinstance(expr, ScalarSelect):
        return ScalarSelect(expr.cmp_op, expr.lhs, expr.rhs, scalar_expr_diff(expr.t_val, var), scalar_expr_diff(expr.f_val, var))
    if isinstance(expr, ScalarBinary):
        da, db = scalar_expr_diff(expr.a, var), scalar_expr_diff(expr.b, var)
        op = expr.op
        if op == "add": return _s_add(da, db)
        if op == "sub": return _s_sub(da, db)
        if op == "mul": return _s_add(_s_mul(da, expr.b), _s_mul(expr.a, db))
        if op == "div":
            return ScalarSelect(
                "ge", ScalarUnary("abs", expr.b), ScalarConst(SCALAR_POS_EPS),
                _s_sub(_s_div(da, expr.b), _s_mul(_s_div(expr.a, expr.b), _s_div(db, expr.b))),
                ScalarConst(0.0),
            )
        if op == "max": return ScalarSelect("ge", expr.a, expr.b, da, db)
        if op == "min": return ScalarSelect("le", expr.a, expr.b, da, db)
        if op == "pow":
            if isinstance(expr.b, ScalarConst) and expr.b.value == 0.0:
                return ScalarConst(0.0)
            u_pow = _s_mul(expr.b, ScalarUnary("log", expr.a))
            # Base derivative term b * a^(b-1) * da is 0 when b == 0; exponent term a^b * ln(a) * db is smooth at b == 0 for a > 0.
            da_zero = isinstance(da, ScalarConst) and da.value == 0.0
            db_zero = isinstance(db, ScalarConst) and db.value == 0.0
            if da_zero:
                term_a: ScalarExpr = ScalarConst(0.0)
            else:
                bm1 = ScalarConst(expr.b.value - 1.0) if isinstance(expr.b, ScalarConst) else _s_sub(expr.b, ScalarConst(1.0))
                raw_a = _s_mul(_s_mul(expr.b, ScalarBinary("pow", expr.a, bm1)), da)
                term_a = raw_a if isinstance(expr.b, ScalarConst) else ScalarSelect("ne", expr.b, ScalarConst(0.0), raw_a, ScalarConst(0.0))
            if db_zero:
                term_b: ScalarExpr = ScalarConst(0.0)
            else:
                term_b = _s_mul(_s_mul(ScalarBinary("pow", expr.a, expr.b), ScalarUnary("log", expr.a)), db)
            raw_dp = _s_add(term_a, term_b)
            clamped_dp = ScalarSelect(
                "gt", u_pow, ScalarConst(-SCALAR_EXP_CLAMP),
                ScalarSelect("lt", u_pow, ScalarConst(SCALAR_EXP_CLAMP), raw_dp, ScalarConst(0.0)),
                ScalarConst(0.0),
            )
            return ScalarSelect("gt", expr.a, ScalarConst(SCALAR_POS_EPS), clamped_dp, ScalarConst(0.0))
        raise ValueError(f"Unsupported symbolic derivative for binary op={op!r}")
    dx = scalar_expr_diff(expr.x, var)
    if isinstance(dx, ScalarConst) and dx.value == 0.0: return ScalarConst(0.0)
    uop, x = expr.op, expr.x
    if uop == "neg": return _s_neg(dx)
    if uop == "exp":
        return ScalarSelect(
            "gt", x, ScalarConst(-SCALAR_EXP_CLAMP),
            ScalarSelect("lt", x, ScalarConst(SCALAR_EXP_CLAMP), _s_mul(ScalarUnary("exp", x), dx), ScalarConst(0.0)),
            ScalarConst(0.0),
        )
    if uop == "exp2":
        return ScalarSelect(
            "gt", x, ScalarConst(-SCALAR_EXP2_CLAMP),
            ScalarSelect("lt", x, ScalarConst(SCALAR_EXP2_CLAMP), _s_mul(_s_mul(ScalarConst(math.log(2.0)), ScalarUnary("exp2", x)), dx), ScalarConst(0.0)),
            ScalarConst(0.0),
        )
    if uop == "log": return ScalarSelect("gt", x, ScalarConst(SCALAR_POS_EPS), _s_div(dx, x), ScalarConst(0.0))
    if uop == "log2": return ScalarSelect("gt", x, ScalarConst(SCALAR_POS_EPS), _s_div(dx, _s_mul(ScalarConst(math.log(2.0)), x)), ScalarConst(0.0))
    if uop == "sqrt": return ScalarSelect("gt", x, ScalarConst(0.0), _s_div(_s_mul(ScalarConst(0.5), dx), ScalarUnary("sqrt", x)), ScalarConst(0.0))
    if uop == "rsqrt":
        r = ScalarUnary("rsqrt", x)
        return ScalarSelect("gt", x, ScalarConst(SCALAR_POS_EPS), _s_mul(_s_mul(ScalarConst(-0.5), _s_mul(r, _s_mul(r, r))), dx), ScalarConst(0.0))
    if uop == "recip": return ScalarSelect("ge", ScalarUnary("abs", x), ScalarConst(SCALAR_POS_EPS), _s_div(_s_neg(_s_div(dx, x)), x), ScalarConst(0.0))
    if uop == "abs": return ScalarSelect("ge", x, ScalarConst(0.0), dx, _s_neg(dx))
    if uop == "relu": return ScalarSelect("gt", x, ScalarConst(0.0), dx, ScalarConst(0.0))
    if uop == "tanh":
        t = ScalarUnary("tanh", x)
        return _s_mul(_s_sub(ScalarConst(1.0), _s_mul(t, t)), dx)
    if uop == "sigmoid":
        s = ScalarUnary("sigmoid", x)
        return ScalarSelect(
            "gt", x, ScalarConst(-SCALAR_EXP_CLAMP),
            ScalarSelect("lt", x, ScalarConst(SCALAR_EXP_CLAMP), _s_mul(_s_mul(s, _s_sub(ScalarConst(1.0), s)), dx), ScalarConst(0.0)),
            ScalarConst(0.0),
        )
    if uop == "silu":
        s = ScalarUnary("sigmoid", x)
        ds_term = ScalarSelect(
            "gt", x, ScalarConst(-SCALAR_EXP_CLAMP),
            ScalarSelect("lt", x, ScalarConst(SCALAR_EXP_CLAMP), _s_mul(_s_mul(x, _s_mul(s, _s_sub(ScalarConst(1.0), s))), dx), ScalarConst(0.0)),
            ScalarConst(0.0),
        )
        return _s_add(_s_mul(s, dx), ds_term)
    if uop == "gelu":
        k0, k1 = ScalarConst(0.7978845608028654), ScalarConst(0.044715)
        x2 = _s_mul(x, x)
        inner = _s_mul(k0, _s_add(x, _s_mul(k1, _s_mul(x2, x))))
        th = ScalarUnary("tanh", inner)
        sech2 = _s_sub(ScalarConst(1.0), _s_mul(th, th))
        d_inner = _s_mul(k0, _s_add(ScalarConst(1.0), _s_mul(ScalarConst(3.0 * 0.044715), x2)))
        return _s_mul(_s_mul(ScalarConst(0.5), _s_add(_s_add(ScalarConst(1.0), th), _s_mul(x, _s_mul(sech2, d_inner)))), dx)
    raise ValueError(f"Unsupported symbolic derivative for unary op={uop!r}")


def scalar_expr_from_op(op_name: str, *, alpha: float = 1.0, beta: float = 0.0) -> ScalarExpr:
    """Construct the literal ``ScalarExpr`` AST for a standard pointwise operator."""
    k = str(op_name).strip().lower()
    x, y = ScalarVar("x"), ScalarVar("y")
    if k in ("add", "c0_add", "residual_add", "elemwise_add", "bias_add"):
        return ScalarBinary("add", x, y)
    if k in ("sub", "mul", "div", "max", "min", "pow"):
        return ScalarBinary(k, x, y)  # type: ignore[arg-type]
    if k == "mul_slice":
        return ScalarBinary("mul", x, y)
    if k in ("copy", "cast", "elementwise", "pointwise", "bias_bwd"): return x
    if k in ("zero", "zero_f32"): return ScalarConst(0.0)
    if k == "scale":
        sc = ScalarBinary("mul", ScalarConst(float(alpha)), x)
        return ScalarBinary("add", sc, ScalarConst(float(beta))) if float(beta) != 0.0 else sc
    if k == "add_scale":
        b = float(beta) if float(beta) != 0.0 else 1.0
        return ScalarBinary("add", ScalarBinary("mul", ScalarConst(float(alpha)), x), ScalarBinary("mul", ScalarConst(b), y))
    if k == "res_scale": return ScalarBinary("add", x, ScalarBinary("mul", ScalarConst(float(alpha)), y))
    if k == "add_const": return ScalarBinary("add", x, ScalarConst(float(alpha)))
    if k == "rsub_const": return ScalarBinary("sub", ScalarConst(float(alpha)), x)
    if k == "softcap":
        c = float(alpha) if float(alpha) > 0.0 else 30.0
        return ScalarBinary("mul", ScalarConst(c), ScalarUnary("tanh", ScalarBinary("div", x, ScalarConst(c))))
    if k == "swiglu": return ScalarBinary("mul", ScalarUnary("silu", x), y)
    if k == "geglu": return ScalarBinary("mul", ScalarUnary("gelu", x), y)
    if k in ("exp", "exp2", "log", "log2", "sqrt", "rsqrt", "abs", "neg", "tanh", "silu", "gelu", "relu", "sigmoid", "recip"):
        return ScalarUnary(k, x)  # type: ignore[arg-type]
    if k == "elementwise_nonlin":
        return ScalarUnary("relu", x)
    if k.endswith("_bwd") and len(k) > 4:
        return ScalarBinary("mul", ScalarVar("dy"), scalar_expr_diff(scalar_expr_from_op(k[:-4], alpha=alpha, beta=beta), "x"))
    return x


def scalar_expr_op_counts(expr: ScalarExpr) -> tuple[float, float]:
    """Return exact ``(alu_ops, sfu_ops)`` counted structurally from a ``ScalarExpr`` AST."""
    if isinstance(expr, (ScalarConst, ScalarVar)):
        return (0.0, 0.0)
    if isinstance(expr, ScalarUnary):
        a, s = scalar_expr_op_counts(expr.x)
        if expr.op in ("abs", "neg", "relu"):
            return (a + 1.0, s)
        if expr.op == "silu":
            return (a + 3.0, s + 1.0)
        if expr.op == "gelu":
            return (a + 6.0, s + 1.0)
        return (a, s + 1.0)
    if isinstance(expr, ScalarBinary):
        a1, s1 = scalar_expr_op_counts(expr.a)
        a2, s2 = scalar_expr_op_counts(expr.b)
        if expr.op == "div":
            return (a1 + a2 + 1.0, s1 + s2 + 1.0)
        if expr.op == "pow":
            return (a1 + a2 + 1.0, s1 + s2 + 2.0)
        return (a1 + a2 + 1.0, s1 + s2)
    if isinstance(expr, ScalarSelect):
        al, sl = scalar_expr_op_counts(expr.lhs)
        ar, sr = scalar_expr_op_counts(expr.rhs)
        at, st = scalar_expr_op_counts(expr.t_val)
        af, sf = scalar_expr_op_counts(expr.f_val)
        return (al + ar + max(at, af) + 2.0, sl + sr + max(st, sf))
    return (0.0, 0.0)  # type: ignore[unreachable]


def monoid_is_euclidean_norm(combine: MonoidCombineIR) -> bool:
    if combine.alg_class != ALG_C0_COMM or len(combine.scalar_carriers) != 1: return False
    cname = combine.scalar_carriers[0]
    l0, c0 = combine.lift_exprs[0], combine.combine_exprs[0]
    sq = (isinstance(l0, ScalarBinary) and l0.op == "mul" and l0.a == ScalarVar("x") and l0.b == ScalarVar("x")) or (
        isinstance(l0, ScalarBinary) and l0.op == "pow" and l0.a == ScalarVar("x") and isinstance(l0.b, ScalarConst) and l0.b.value == 2.0
    )
    if not (
        sq
        and isinstance(c0, ScalarBinary)
        and c0.op == "add"
        and {c0.a, c0.b} == {ScalarVar(f"a_{cname}"), ScalarVar(f"b_{cname}")}
    ):
        return False
    if not combine.finalize_exprs:
        return True
    if len(combine.finalize_exprs) != 1:
        return False
    return combine.finalize_exprs[0] == ScalarVar(cname)


def monoid_order_kind(combine: MonoidCombineIR) -> str:
    if combine.alg_class != ALG_C0_COMM: return ""
    if any(_expr_uses_binop(e, frozenset({"min"})) for e in combine.combine_exprs): return "min"
    if any(_expr_uses_binop(e, frozenset({"max"})) for e in combine.combine_exprs): return "max"
    return ""


@dataclass(frozen=True)
class ContractOp:
    trans_a: bool = False
    trans_b: bool = True
    is_dual: bool = False
    is_grouped: bool = False
    is_publish: bool = False
    collective_kind: str = ""


@dataclass(frozen=True)
class Stream2COp:
    combine: MonoidCombineIR = ONLINE_SOFTMAX_COMBINE_IR
    has_index_gather: bool = False

    @property
    def is_standard_softmax(self) -> bool:
        return self.combine.is_standard_online_softmax()


@dataclass(frozen=True)
class RowFoldOp:
    combine: MonoidCombineIR = SUM_COMBINE_IR
    post_expr: ScalarExpr | None = None
    has_affine_weight: bool = False
    is_bwd: bool = False

    @property
    def is_euclidean_norm(self) -> bool:
        return monoid_is_euclidean_norm(self.combine)

    @property
    def is_welford(self) -> bool:
        return self.combine == WELFORD_COMBINE_IR

    @property
    def is_norm(self) -> bool:
        return (not self.is_bwd) and (self.is_welford or self.is_euclidean_norm)

    @property
    def order_kind(self) -> str:
        return monoid_order_kind(self.combine)

    @property
    def is_custom_fold(self) -> bool:
        return (not self.is_norm) and (not self.is_bwd)


@dataclass(frozen=True)
class ScanOp:
    combine: MonoidCombineIR = AFFINE_SCAN_COMBINE_IR
    gain_rank: int = 0
    direction: str = "forward"
    is_single_step: bool = False

    @property
    def is_matrix_scan(self) -> bool:
        return self.gain_rank >= 2 or self.combine == MATRIX_SCAN_COMBINE_IR

    @property
    def is_linear_in_basis(self) -> bool:
        return self.is_single_step or (not self.is_matrix_scan and self.gain_rank == 0)


@dataclass(frozen=True)
class PointwiseOp:
    expr: ScalarExpr = ScalarVar("x")
    broadcast_mod: int = 0
    is_bwd: bool = False
    bwd_of: str = ""

    @property
    def free_vars(self) -> frozenset[str]:
        return scalar_expr_vars(self.expr)

    @property
    def input_vars(self) -> tuple[str, ...]:
        vs = self.free_vars
        order = ("dy", "x", "y", "z")
        res = tuple(v for v in order if v in vs) + tuple(sorted(vs - set(order)))
        if res:
            return res
        return ("x", "y") if self.broadcast_mod > 0 else ()

    @property
    def is_binary(self) -> bool:
        return len(self.input_vars) >= 2

    @property
    def is_linear_in_basis(self) -> bool:
        return (not self.is_bwd) and self.broadcast_mod == 0 and scalar_expr_is_linear(self.expr)

    @property
    def is_additive(self) -> bool:
        return (not self.is_bwd) and self.broadcast_mod == 0 and scalar_expr_is_additive(self.expr)

    @property
    def is_pure_add(self) -> bool:
        return (
            (not self.is_bwd) and self.broadcast_mod == 0
            and isinstance(self.expr, ScalarBinary) and self.expr.op == "add"
            and isinstance(self.expr.a, ScalarVar) and isinstance(self.expr.b, ScalarVar)
        )

    @property
    def unary_activation(self) -> str | None:
        return None if self.is_bwd else scalar_expr_unary_activation(self.expr)

    @property
    def is_fusible_unary_epilogue(self) -> bool:
        return (not self.is_bwd) and self.broadcast_mod == 0 and scalar_expr_is_fusible_unary(self.expr)

    @property
    def is_epilogue_fusible(self) -> bool:
        return (not self.is_bwd) and not (isinstance(self.expr, ScalarConst) and self.expr.value == 0.0)


@dataclass(frozen=True)
class FrameCastOp:
    src_basis: str = "identity"
    dst_basis: str = "identity"
    src_codomain: ExecCodomain = ExecCodomain.BF16
    dst_codomain: ExecCodomain = ExecCodomain.BF16
    src_gauge: str = "unit"
    dst_gauge: str = "unit"
    is_rope: bool = False
    rope_inverse: bool = False

    def adjoint(self) -> FrameCastOp:
        return FrameCastOp(
            src_basis=self.dst_basis, dst_basis=self.src_basis,
            src_codomain=self.dst_codomain, dst_codomain=self.src_codomain,
            src_gauge=self.dst_gauge, dst_gauge=self.src_gauge,
            is_rope=self.is_rope, rope_inverse=(not self.rope_inverse) if self.is_rope else False,
        )


@dataclass(frozen=True)
class IndexMapOp:
    kind: str = "transpose"
    perm: tuple[int, ...] = ()
    concat_dim: int = -1

    @property
    def is_rematerializable(self) -> bool:
        return self.kind in ("transpose", "concat", "slice")


@dataclass(frozen=True)
class TransferOp:
    collective_kind: str = "p2p"
    is_fused_norm: bool = False
    combine: MonoidCombineIR | None = None


TileOp = ContractOp | Stream2COp | RowFoldOp | ScanOp | PointwiseOp | FrameCastOp | IndexMapOp | TransferOp


def tile_op_is_rematerializable(op: TileOp) -> bool:
    if isinstance(op, (PointwiseOp, FrameCastOp)): return True
    if isinstance(op, RowFoldOp): return op.is_euclidean_norm and not op.is_bwd
    if isinstance(op, IndexMapOp): return op.is_rematerializable
    if isinstance(op, ContractOp): return (not op.is_grouped) and (not op.collective_kind)
    return False


def tile_op_label(op: TileOp) -> str:
    """Human-readable label for node IDs/summaries only (never for control flow)."""
    if isinstance(op, ContractOp):
        if op.is_dual: return "gate_up_act"
        if op.is_grouped: return "moe"
        if op.trans_a and not op.trans_b: return "linear_dw"
        if not op.trans_a and not op.trans_b: return "linear_dx"
        return "linear"
    if isinstance(op, Stream2COp): return "attention" if op.is_standard_softmax else "streaming_fold"
    if isinstance(op, RowFoldOp):
        if op.is_bwd: return "rms_norm_bwd"
        if op.is_welford: return "welford"
        if op.is_euclidean_norm: return "rms_norm"
        if ok := op.order_kind: return f"c0_{ok}"
        return "streaming_row_fold"
    if isinstance(op, ScanOp):
        if op.is_single_step: return "recurrent_carry"
        return "c2_matrix_scan" if op.is_matrix_scan else ("c2_scalar" if op.gain_rank == 0 else "c2_diag")
    if isinstance(op, FrameCastOp): return "rope" if op.is_rope else "repr_convert"
    if isinstance(op, IndexMapOp): return op.kind
    if isinstance(op, TransferOp): return "transfer"
    if op.is_bwd: return f"{op.bwd_of}_bwd" if op.bwd_of else "pointwise_bwd"
    if op.broadcast_mod > 0: return "bias_add"
    if (act := op.unary_activation) is not None: return act
    e = op.expr
    if isinstance(e, ScalarUnary): return e.op
    if isinstance(e, ScalarBinary):
        if e.op == "mul" and isinstance(e.a, ScalarUnary) and e.a.op in ("silu", "gelu"):
            return "swiglu" if e.a.op == "silu" else "geglu"
        if e.op == "mul" and isinstance(e.a, ScalarConst):
            return "softcap" if (isinstance(e.b, ScalarUnary) and e.b.op == "tanh") else "scale"
        if e.op == "add" and isinstance(e.b, ScalarConst): return "add_const"
        if e.op == "sub" and isinstance(e.a, ScalarConst): return "rsub_const"
        return e.op
    return "copy" if isinstance(e, ScalarVar) else "zero_f32"


__all__ = [
    "AFFINE_SCAN_COMBINE_IR", "ALG_C0_COMM", "ALG_C1_LIFTED", "ALG_C2_INTERVAL", "ALG_NONE",
    "AlgebraicOp", "BUILTIN_COMBINE_IRS", "ContractOp", "FrameCastOp", "GUMBEL_MAX_COMBINE_IR",
    "IndexMapOp", "LINEAR_SUM_OPS", "MATRIX_SCAN_COMBINE_IR", "MAX_COMBINE_IR", "MIN_COMBINE_IR",
    "MonoidAlgebraProps", "MonoidCombineIR", "MonoidKind", "ONLINE_LSE_COMBINE_IR",
    "ONLINE_SOFTMAX_COMBINE_IR", "OVERWRITE_COMBINE_IR", "PURE_MONOIDS", "PointwiseOp", "PureMonoid", "REGISTRY",
    "RED_AFFINE_SCAN_F32", "RED_GUMBEL_MAX_F32", "RED_MATRIX_SCAN_F32", "RED_MAX_BF16",
    "RED_MAX_F16", "RED_MAX_F32", "RED_MIN_BF16", "RED_MIN_F16", "RED_MIN_F32", "RED_NONE",
    "RED_ONLINE_LSE_F32", "RED_ONLINE_SOFTMAX_F32", "RED_SUM_BF16", "RED_SUM_F16", "RED_SUM_F32",
    "RED_SUM_HAD_I6", "RED_SUM_HAD_I8", "RED_SUM_I32", "RED_SUM_I64", "RED_WELFORD_F32",
    "RMS_SQ_SUM_COMBINE_IR", "RowFoldOp", "SCALAR_BINARY_OPS", "SUM_COMBINE_IR", "ScalarBinary",
    "ScalarBinaryOp", "ScalarCmpOp", "ScalarConst", "ScalarExpr", "ScalarSelect", "ScalarUnary",
    "ScalarUnaryOp", "ScalarVar", "ScanOp", "Stream2COp", "TileOp", "TransferOp",
    "WELFORD_COMBINE_IR", "builtin_combine_ir", "classify_monoid_algebra", "complete_tag",
    "eval_scalar_expr", "is_linear_coalescable_sum", "leaf_tag", "monoid_is_euclidean_norm",
    "monoid_of_op", "monoid_order_kind", "red_alg", "red_op", "resolve_wire_op",
    "scalar_expr_diff", "scalar_expr_from_op", "scalar_expr_is_additive",
    "scalar_expr_is_fusible_unary", "scalar_expr_is_linear", "scalar_expr_subst", "scalar_expr_unary_activation",
    "scalar_expr_vars", "tag_interval", "tag_weight", "tile_op_is_rematerializable", "tile_op_label",
]
