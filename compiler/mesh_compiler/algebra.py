# SPDX-License-Identifier: Apache-2.0
"""Switch-side algebraic reduction monoids and wire-op bindings.

Pure Python stdlib only.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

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
    MonoidKind.GUMBEL_MAX: PureMonoid(MonoidKind.GUMBEL_MAX, ALG_C1_LIFTED, (-math.inf, 0.0), 1.0),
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


REGISTRY: dict[int, AlgebraicOp] = {
    op: AlgebraicOp(name, op, alg, ident, amp)
    for name, op, alg, ident, amp in (
        ("sum_f32", RED_SUM_F32, ALG_C0_COMM, (0.0,), 1.0),
        ("max_f32", RED_MAX_F32, ALG_C0_COMM, (-math.inf,), 1.0),
        ("min_f32", RED_MIN_F32, ALG_C0_COMM, (math.inf,), 1.0),
        ("sum_i32", RED_SUM_I32, ALG_C0_COMM, (0,), 1.0),
        ("sum_i64", RED_SUM_I64, ALG_C0_COMM, (0,), 1.0),
        ("sum_f16", RED_SUM_F16, ALG_C0_COMM, (0.0,), 1.0),
        ("max_f16", RED_MAX_F16, ALG_C0_COMM, (-math.inf,), 1.0),
        ("min_f16", RED_MIN_F16, ALG_C0_COMM, (math.inf,), 1.0),
        ("sum_bf16", RED_SUM_BF16, ALG_C0_COMM, (0.0,), 1.0),
        ("max_bf16", RED_MAX_BF16, ALG_C0_COMM, (-math.inf,), 1.0),
        ("min_bf16", RED_MIN_BF16, ALG_C0_COMM, (math.inf,), 1.0),
        ("sum_had_i8", RED_SUM_HAD_I8, ALG_C0_COMM, (0,), 8.5 / 16.0),
        ("sum_had_i6", RED_SUM_HAD_I6, ALG_C0_COMM, (0,), 6.5 / 16.0),
        ("online_softmax_f32", RED_ONLINE_SOFTMAX_F32, ALG_C1_LIFTED, (-math.inf, 0.0, 0.0), 1.0),
        ("welford_f32", RED_WELFORD_F32, ALG_C1_LIFTED, (0.0, 0.0, 0.0), 1.0),
        ("online_lse_f32", RED_ONLINE_LSE_F32, ALG_C1_LIFTED, (-math.inf, 0.0), 1.0),
        ("gumbel_max_f32", RED_GUMBEL_MAX_F32, ALG_C1_LIFTED, (-math.inf, -1.0, -math.inf), 1.0),
        ("affine_scan_f32", RED_AFFINE_SCAN_F32, ALG_C2_INTERVAL, (1.0, 0.0), 1.0),
        ("matrix_scan_f32", RED_MATRIX_SCAN_F32, ALG_C2_INTERVAL, (1.0, 0.0), 1.0),
    )
}


def leaf_tag(op: int, rank_index: int) -> int:
    return tag_interval(rank_index, rank_index + 1) if red_alg(op) == ALG_C2_INTERVAL else tag_weight(1)


def complete_tag(op: int, count: int) -> int:
    return tag_interval(0, count) if red_alg(op) == ALG_C2_INTERVAL else tag_weight(count)


__all__ = [
    "ALG_C0_COMM", "ALG_C1_LIFTED", "ALG_C2_INTERVAL", "ALG_NONE", "AlgebraicOp",
    "LINEAR_SUM_OPS", "MonoidKind", "PURE_MONOIDS", "PureMonoid", "REGISTRY",
    "RED_AFFINE_SCAN_F32", "RED_GUMBEL_MAX_F32", "RED_MATRIX_SCAN_F32",
    "RED_MAX_BF16", "RED_MAX_F16", "RED_MAX_F32", "RED_MIN_BF16", "RED_MIN_F16", "RED_MIN_F32",
    "RED_NONE", "RED_ONLINE_LSE_F32", "RED_ONLINE_SOFTMAX_F32", "RED_SUM_BF16", "RED_SUM_F16",
    "RED_SUM_F32", "RED_SUM_HAD_I6", "RED_SUM_HAD_I8", "RED_SUM_I32", "RED_SUM_I64",
    "RED_WELFORD_F32", "complete_tag", "is_linear_coalescable_sum", "leaf_tag", "monoid_of_op",
    "red_alg", "red_op", "resolve_wire_op", "tag_interval", "tag_weight",
]
