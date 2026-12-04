# Switch-side algebraic page morphisms (Pages^k -> Pages^m) mirroring rdma/mesh-call.h & rdma/mesh-reduce.h.
# Ticket T1: explicit algebraic reduction IR and effectful custom ops for AOT placement & schedule lowering.
from dataclasses import dataclass
from enum import Enum
import math
import threading
from typing import Any

import torch
from torch import Tensor
from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

# Algebraic classes (bits 7..6 of wire op byte, identical to rdma/mesh-call.h)
ALG_NONE = 0
ALG_C0_COMM = 1      # Commutative monoid: any order, any Steiner merge tree; tag = leaf weight
ALG_C1_LIFTED = 2    # Lifted commutative monoid (e.g. online softmax (m,l,o)); tag = leaf weight
ALG_C2_INTERVAL = 3  # Associative non-commutative monoid; tag = lo | (hi << 8) contiguous interval


class MonoidKind(str, Enum):
    """Dtype-free algebraic reduction monoid (separated from physical bit serialization)."""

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
    """Representation-opaque algebraic monoid (structurally carries NO C-style dtype)."""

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

LINEAR_SUM_OPS = frozenset(
    {
        RED_SUM_F32,
        RED_SUM_F16,
        RED_SUM_BF16,
        RED_SUM_I32,
        RED_SUM_I64,
        RED_SUM_HAD_I8,
        RED_SUM_HAD_I6,
    }
)


def is_linear_coalescable_sum(op: int) -> bool:
    """Return True iff ``op`` is an ALG_C0_COMM linear-coalescable sum op."""
    return red_alg(op) == ALG_C0_COMM and op in LINEAR_SUM_OPS


_OP_TO_MONOID_KIND: dict[int, MonoidKind] = {
    RED_NONE: MonoidKind.NONE,
    RED_SUM_F32: MonoidKind.SUM,
    RED_SUM_F16: MonoidKind.SUM,
    RED_SUM_BF16: MonoidKind.SUM,
    RED_SUM_I32: MonoidKind.SUM,
    RED_SUM_I64: MonoidKind.SUM,
    RED_SUM_HAD_I8: MonoidKind.SUM,
    RED_SUM_HAD_I6: MonoidKind.SUM,
    RED_MAX_F32: MonoidKind.MAX,
    RED_MAX_F16: MonoidKind.MAX,
    RED_MAX_BF16: MonoidKind.MAX,
    RED_MIN_F32: MonoidKind.MIN,
    RED_MIN_F16: MonoidKind.MIN,
    RED_MIN_BF16: MonoidKind.MIN,
    RED_ONLINE_SOFTMAX_F32: MonoidKind.ONLINE_SOFTMAX,
    RED_WELFORD_F32: MonoidKind.WELFORD,
    RED_ONLINE_LSE_F32: MonoidKind.ONLINE_LSE,
    RED_GUMBEL_MAX_F32: MonoidKind.GUMBEL_MAX,
    RED_AFFINE_SCAN_F32: MonoidKind.AFFINE_SCAN,
    RED_MATRIX_SCAN_F32: MonoidKind.MATRIX_SCAN,
}


def monoid_of_op(op: int) -> PureMonoid:
    """Strip physical wire-dtype bits from a legacy wire op ID into a pure ``PureMonoid``."""
    kind = _OP_TO_MONOID_KIND.get(int(op), MonoidKind.SUM)
    return PURE_MONOIDS.get(kind, PURE_MONOIDS[MonoidKind.SUM])


def resolve_wire_op(monoid: PureMonoid | MonoidKind, codec_expr: object) -> int:
    """Sealed lowering helper: bind a dtype-free ``PureMonoid`` + solved ``CodecExpr`` to wire op."""
    from .codec_algebra import AtomId, lower_expr_to_descriptor

    kind = monoid.kind if isinstance(monoid, PureMonoid) else monoid
    if kind == MonoidKind.ONLINE_SOFTMAX:
        return RED_ONLINE_SOFTMAX_F32
    if kind == MonoidKind.WELFORD:
        return RED_WELFORD_F32
    if kind == MonoidKind.ONLINE_LSE:
        return RED_ONLINE_LSE_F32
    if kind == MonoidKind.GUMBEL_MAX:
        return RED_GUMBEL_MAX_F32
    if kind == MonoidKind.AFFINE_SCAN:
        return RED_AFFINE_SCAN_F32
    if kind == MonoidKind.MATRIX_SCAN:
        return RED_MATRIX_SCAN_F32
    desc = lower_expr_to_descriptor(codec_expr)  # type: ignore[arg-type]
    atom = desc.atom if desc is not None else AtomId.STREAM_LUT_I8
    if kind == MonoidKind.SUM:
        if atom == AtomId.INT6_SYM:
            return RED_SUM_HAD_I6
        if atom in (AtomId.INT8_SYM, AtomId.INT4_SYM, AtomId.STREAM_LUT_I8, AtomId.ZERO):
            return RED_SUM_HAD_I8
        if atom == AtomId.BF16:
            return RED_SUM_BF16
        return RED_SUM_F32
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
    dtype: torch.dtype
    identity: tuple        # R14 padding identity values per structural lane
    wire_amp_ideal: float  # ideal wire/logical amplification under in-switch coalescing (1.0 for C0/C1/C2)


REGISTRY = {
    RED_SUM_F32: AlgebraicOp("sum_f32", RED_SUM_F32, ALG_C0_COMM, torch.float32, (0.0,), 1.0),
    RED_MAX_F32: AlgebraicOp("max_f32", RED_MAX_F32, ALG_C0_COMM, torch.float32, (-math.inf,), 1.0),
    RED_MIN_F32: AlgebraicOp("min_f32", RED_MIN_F32, ALG_C0_COMM, torch.float32, (math.inf,), 1.0),
    RED_SUM_I32: AlgebraicOp("sum_i32", RED_SUM_I32, ALG_C0_COMM, torch.int32, (0,), 1.0),
    RED_SUM_I64: AlgebraicOp("sum_i64", RED_SUM_I64, ALG_C0_COMM, torch.int64, (0,), 1.0),
    RED_SUM_F16: AlgebraicOp("sum_f16", RED_SUM_F16, ALG_C0_COMM, torch.float16, (0.0,), 1.0),
    RED_MAX_F16: AlgebraicOp("max_f16", RED_MAX_F16, ALG_C0_COMM, torch.float16, (-math.inf,), 1.0),
    RED_MIN_F16: AlgebraicOp("min_f16", RED_MIN_F16, ALG_C0_COMM, torch.float16, (math.inf,), 1.0),
    RED_SUM_BF16: AlgebraicOp("sum_bf16", RED_SUM_BF16, ALG_C0_COMM, torch.bfloat16, (0.0,), 1.0),
    RED_MAX_BF16: AlgebraicOp("max_bf16", RED_MAX_BF16, ALG_C0_COMM, torch.bfloat16, (-math.inf,), 1.0),
    RED_MIN_BF16: AlgebraicOp("min_bf16", RED_MIN_BF16, ALG_C0_COMM, torch.bfloat16, (math.inf,), 1.0),
    RED_SUM_HAD_I8: AlgebraicOp("sum_had_i8", RED_SUM_HAD_I8, ALG_C0_COMM, torch.int8, (0,), 8.5 / 16.0),
    RED_SUM_HAD_I6: AlgebraicOp("sum_had_i6", RED_SUM_HAD_I6, ALG_C0_COMM, torch.uint8, (0,), 6.5 / 16.0),
    RED_ONLINE_SOFTMAX_F32: AlgebraicOp(
        "online_softmax_f32", RED_ONLINE_SOFTMAX_F32, ALG_C1_LIFTED, torch.float32, (-math.inf, 0.0, 0.0), 1.0
    ),
    RED_WELFORD_F32: AlgebraicOp(
        "welford_f32", RED_WELFORD_F32, ALG_C1_LIFTED, torch.float32, (0.0, 0.0, 0.0), 1.0
    ),
    RED_ONLINE_LSE_F32: AlgebraicOp(
        "online_lse_f32", RED_ONLINE_LSE_F32, ALG_C1_LIFTED, torch.float32, (-math.inf, 0.0), 1.0
    ),
    RED_GUMBEL_MAX_F32: AlgebraicOp(
        "gumbel_max_f32", RED_GUMBEL_MAX_F32, ALG_C1_LIFTED, torch.float32, (-math.inf, -1.0, -math.inf), 1.0
    ),
    RED_AFFINE_SCAN_F32: AlgebraicOp(
        "affine_scan_f32", RED_AFFINE_SCAN_F32, ALG_C2_INTERVAL, torch.float32, (1.0, 0.0), 1.0
    ),
    RED_MATRIX_SCAN_F32: AlgebraicOp(
        "matrix_scan_f32", RED_MATRIX_SCAN_F32, ALG_C2_INTERVAL, torch.float32, (1.0, 0.0), 1.0
    ),
}

ALGEBRAIC_OPS = REGISTRY


def op_for_aten(target: Any, dtype: torch.dtype) -> int | None:
    aten = torch.ops.aten
    if target in (aten.add.Tensor, aten.sum.dim_IntList, aten.mm.default, aten.bmm.default, aten.addmm.default):
        if dtype == torch.float32:
            return RED_SUM_F32
        if dtype == torch.float16:
            return RED_SUM_F16
        if dtype == torch.bfloat16:
            return RED_SUM_BF16
        if dtype == torch.int32:
            return RED_SUM_I32
        if dtype == torch.int64:
            return RED_SUM_I64
    if target in (aten.maximum.default, aten.amax.default):
        if dtype == torch.float32:
            return RED_MAX_F32
        if dtype == torch.float16:
            return RED_MAX_F16
        if dtype == torch.bfloat16:
            return RED_MAX_BF16
    if target in (aten.minimum.default, aten.amin.default):
        if dtype == torch.float32:
            return RED_MIN_F32
        if dtype == torch.float16:
            return RED_MIN_F16
        if dtype == torch.bfloat16:
            return RED_MIN_BF16
    return None


def leaf_tag(op: int, rank_index: int) -> int:
    return tag_interval(rank_index, rank_index + 1) if red_alg(op) == ALG_C2_INTERVAL else tag_weight(1)


def complete_tag(op: int, count: int) -> int:
    return tag_interval(0, count) if red_alg(op) == ALG_C2_INTERVAL else tag_weight(count)


def _as_affine_pair(item: Tensor | tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor, bool]:
    """Normalize an affine scan element into ``(a, b, is_tuple)``."""
    if isinstance(item, tuple):
        if len(item) != 2:
            raise ValueError(f"affine scan tuple must have length 2, got {len(item)}")
        return item[0], item[1], True
    flat = item.reshape(-1, 2)
    return flat[:, 0], flat[:, 1], False


def affine_compose(
    left: Tensor | tuple[Tensor, Tensor],
    right: Tensor | tuple[Tensor, Tensor],
    *,
    direction: str = "forward",
) -> Tensor | tuple[Tensor, Tensor]:
    """Exact associative affine monoid product for scalar-gain or diagonal-gain ``(a, b)``.

    Args:
        left: Earlier-time element ``(a_L, b_L)`` or stacked ``(..., 2)`` tensor.
        right: Later-time element ``(a_R, b_R)`` or stacked ``(..., 2)`` tensor.
        direction: ``"forward"`` computes ``right o left = (a_R * a_L, a_R * b_L + b_R)``;
            ``"reverse"`` computes ``left o right = (a_L * a_R, a_L * b_R + b_L)``.
    """
    if direction not in ("forward", "reverse"):
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    a_l, b_l, is_tup_l = _as_affine_pair(left)
    a_r, b_r, is_tup_r = _as_affine_pair(right)
    if direction == "forward":
        a_out = a_r * a_l
        b_out = a_r * b_l + b_r
    else:
        a_out = a_l * a_r
        b_out = a_l * b_r + b_l
    if is_tup_l or is_tup_r:
        return (a_out, b_out)
    assert isinstance(left, Tensor)
    return torch.stack((a_out, b_out), dim=-1).reshape_as(left)


def apply_affine_scan_reference(
    parts: list[Tensor | tuple[Tensor, Tensor]] | tuple[Tensor | tuple[Tensor, Tensor], ...],
    *,
    direction: str = "forward",
    inclusive: bool = True,
    return_all: bool = False,
) -> Any:
    """Exact reference for ``RED_AFFINE_SCAN_F32`` over scalar-gain or diagonal-gain ``(a, b)``.

    Supports both ``"forward"`` (left-to-right ``f_{N-1} o ... o f_0``) and ``"reverse"``
    (right-to-left adjoint ``f_0 o ... o f_{N-1}``) scan directions, and optionally returns
    the full inclusive or exclusive prefix/suffix scan sequence when ``return_all=True``.
    """
    if direction not in ("forward", "reverse"):
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    n = len(parts)
    if n == 0:
        raise ValueError("apply_affine_scan_reference requires at least one part")

    def _identity_like(sample: Tensor | tuple[Tensor, Tensor]) -> Tensor | tuple[Tensor, Tensor]:
        a0, b0, is_tup = _as_affine_pair(sample)
        id_a = torch.ones_like(a0)
        id_b = torch.zeros_like(b0)
        if is_tup:
            return (id_a, id_b)
        assert isinstance(sample, Tensor)
        return torch.stack((id_a, id_b), dim=-1).reshape_as(sample)

    if not return_all:
        if n == 1:
            p0 = parts[0]
            return (p0[0].clone(), p0[1].clone()) if isinstance(p0, tuple) else p0.clone()
        if direction == "forward":
            acc = parts[0]
            for p in parts[1:]:
                acc = affine_compose(acc, p, direction="forward")
            return acc
        acc = parts[-1]
        for p in reversed(parts[:-1]):
            acc = affine_compose(p, acc, direction="reverse")
        return acc

    out: list = [None] * n
    if direction == "forward":
        if inclusive:
            acc = parts[0]
            out[0] = (acc[0].clone(), acc[1].clone()) if isinstance(acc, tuple) else acc.clone()
            for i in range(1, n):
                acc = affine_compose(acc, parts[i], direction="forward")
                out[i] = acc
        else:
            acc = _identity_like(parts[0])
            out[0] = acc
            for i in range(1, n):
                acc = affine_compose(acc, parts[i - 1], direction="forward")
                out[i] = acc
    else:
        if inclusive:
            acc = parts[-1]
            out[-1] = (acc[0].clone(), acc[1].clone()) if isinstance(acc, tuple) else acc.clone()
            for i in range(n - 2, -1, -1):
                acc = affine_compose(parts[i], acc, direction="reverse")
                out[i] = acc
        else:
            acc = _identity_like(parts[-1])
            out[-1] = acc
            for i in range(n - 2, -1, -1):
                acc = affine_compose(parts[i + 1], acc, direction="reverse")
                out[i] = acc
    return out


def _wy_chunk_core(
    alpha: Tensor,
    beta: Tensor,
    k: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Shared exact UT/Compact-WY core for Gated DeltaNet / DeltaNet / KDA / RWKV-7 / TTT-Linear.

    Convention (left-acting matrix recurrence over state ``S_t`` of shape ``(..., d_k, d_v)``):
        ``S_t = A_t @ S_{t-1} + B_t``
    where:
        ``A_t = alpha_t * (I_{d_k} - beta_t * k_t @ k_t^T)`` in ``(..., d_k, d_k)``,
        ``B_t = beta_t * k_t @ v_t^T`` in ``(..., d_k, d_v)``.

    Over a chunk of length ``C``, the exact lower-triangular UT factor ``T`` solves
        ``(I_C + tril(diag(beta) @ K @ K^T, -1)) @ T = diag(beta)``
    unconditionally (unit diagonal, safe even when ``beta_t == 0`` or ``alpha_t == 0``),
    yielding:
        - ``alpha_prod = prod_{t=0}^{C-1} alpha_t`` of shape ``(...,)``
        - ``KT_T = K^T @ T`` of shape ``(..., d_k, C)``
        - ``Y = K^T`` of shape ``(..., d_k, C)``
    """
    if k.ndim < 2:
        raise ValueError(f"k must have shape (..., C, d_k), got {tuple(k.shape)}")
    a = alpha.squeeze(-1) if (alpha.ndim == k.ndim and alpha.shape[-1] == 1) else alpha
    b = beta.squeeze(-1) if (beta.ndim == k.ndim and beta.shape[-1] == 1) else beta
    batch_shape = k.shape[:-2]
    c_len, d_k = k.shape[-2], k.shape[-1]
    if a.shape != batch_shape + (c_len,) or b.shape != batch_shape + (c_len,):
        raise ValueError(
            f"alpha/beta shape mismatch for k={tuple(k.shape)}: "
            f"alpha={tuple(alpha.shape)}, beta={tuple(beta.shape)}"
        )
    if c_len == 0:
        alpha_prod = torch.ones(batch_shape, dtype=k.dtype, device=k.device)
        empty = torch.zeros(batch_shape + (d_k, 0), dtype=k.dtype, device=k.device)
        return alpha_prod, empty, empty

    k_t = k.transpose(-1, -2)
    gram = torch.matmul(k, k_t)
    eye_c = torch.eye(c_len, dtype=k.dtype, device=k.device)
    m_mat = eye_c + torch.tril(b.unsqueeze(-1) * gram, diagonal=-1)
    rhs = torch.diag_embed(b.to(dtype=k.dtype))
    t_mat = torch.linalg.solve_triangular(m_mat, rhs, upper=False, unitriangular=True)
    kt_t = torch.matmul(k_t, t_mat)
    alpha_prod = torch.prod(a.to(dtype=k.dtype), dim=-1)
    return alpha_prod, kt_t, k_t


def wy_compact_factors(
    alpha: Tensor,
    beta: Tensor,
    k: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact Compact-WY factors ``(alpha_prod, W, Y)`` for a GDN/DeltaNet chunk.

    Satisfies the exact algebraic identity:
        ``A_chunk = prod_{t=C-1}^{0} alpha_t (I - beta_t k_t k_t^T) = alpha_prod * I - W @ Y^T``
    where ``W = alpha_prod * K^T @ T`` and ``Y = K^T`` have shape ``(..., d_k, C)``.
    """
    alpha_prod, kt_t, k_t = _wy_chunk_core(alpha, beta, k)
    w_mat = kt_t * alpha_prod.unsqueeze(-1).unsqueeze(-1)
    return alpha_prod, w_mat, k_t


def wy_chunk_transition(
    alpha: Tensor,
    beta: Tensor,
    k: Tensor,
    v: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute exact chunk transition ``(A_chunk, B_chunk)`` for ``S_t = A_t S_{t-1} + B_t``.

    For ``A_t = alpha_t (I - beta_t k_t k_t^T)`` and ``B_t = beta_t k_t v_t^T`` over a chunk
    of length ``C`` (with ``k: (..., C, d_k)``, ``v: (..., C, d_v)``):
        ``A_chunk = alpha_prod * I - W @ Y^T`` of shape ``(..., d_k, d_k)``
        ``B_chunk = (K^T @ T) @ (gamma[:, None] * V)`` of shape ``(..., d_k, d_v)``
    where ``gamma_s = prod_{t=s+1}^{C-1} alpha_t`` (division-free, exact even at ``alpha_t == 0``).
    """
    if v.ndim < 2 or v.shape[:-1] != k.shape[:-1]:
        raise ValueError(
            f"v must match k leading/chunk dims (..., C, d_v): k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    a = alpha.squeeze(-1) if (alpha.ndim == k.ndim and alpha.shape[-1] == 1) else alpha
    c_len, d_k = k.shape[-2], k.shape[-1]
    d_v = v.shape[-1]
    alpha_prod, kt_t, k_t = _wy_chunk_core(alpha, beta, k)
    eye_dk = torch.eye(d_k, dtype=k.dtype, device=k.device)
    if c_len == 0:
        a_chunk = eye_dk.expand(k.shape[:-2] + (d_k, d_k)).clone()
        b_chunk = torch.zeros(k.shape[:-2] + (d_k, d_v), dtype=k.dtype, device=k.device)
        return a_chunk, b_chunk

    w_mat = kt_t * alpha_prod.unsqueeze(-1).unsqueeze(-1)
    a_chunk = alpha_prod.unsqueeze(-1).unsqueeze(-1) * eye_dk - torch.matmul(w_mat, k_t.transpose(-1, -2))
    a_cast = a.to(dtype=k.dtype)
    ones = torch.ones_like(a_cast[..., :1])
    if c_len > 1:
        suffix = torch.flip(torch.cumprod(torch.flip(a_cast[..., 1:], dims=(-1,)), dim=-1), dims=(-1,))
        gamma = torch.cat((suffix, ones), dim=-1)
    else:
        gamma = ones
    b_chunk = torch.matmul(kt_t, gamma.unsqueeze(-1) * v.to(dtype=k.dtype))
    return a_chunk, b_chunk


def matrix_scan_compose(
    left: tuple[Tensor, Tensor],
    right: tuple[Tensor, Tensor],
) -> tuple[Tensor, Tensor]:
    """Associative non-commutative matrix-scan monoid product ``right o left``.

    Given earlier chunk ``left = (A_1, B_1)`` and later chunk ``right = (A_2, B_2)``, returns
        ``(A_2 @ A_1, A_2 @ B_1 + B_2)``.
    """
    a_l, b_l = left
    a_r, b_r = right
    return torch.matmul(a_r, a_l), torch.matmul(a_r, b_l) + b_r


def matrix_scan_adjoint_compose(
    left: tuple[Tensor, Tensor],
    right: tuple[Tensor, Tensor],
) -> tuple[Tensor, Tensor]:
    """Exact associative reverse-time matrix-transpose adjoint product ``left o right``.

    Given earlier adjoint element ``left = (A_1^T, Delta_1)`` and later adjoint element
    ``right = (A_2^T, Delta_2)``, returns
        ``(A_1^T @ A_2^T, A_1^T @ Delta_2 + Delta_1)``.
    """
    at_l, d_l = left
    at_r, d_r = right
    return torch.matmul(at_l, at_r), torch.matmul(at_l, d_r) + d_l


def apply_matrix_scan_reference(
    chunks: list[tuple[Tensor, Tensor]] | tuple[tuple[Tensor, Tensor], ...],
    *,
    direction: str = "forward",
    inclusive: bool = True,
    return_all: bool = False,
) -> tuple[Tensor, Tensor] | list[tuple[Tensor, Tensor]]:
    """Exact reference for ``RED_MATRIX_SCAN_F32`` over matrix transitions ``(A_i, B_i)``.

    Args:
        chunks: Ordered sequence of ``(A_i, B_i)`` pairs (for ``"forward"``) or reverse-time
            transposed adjoint pairs ``(A_i^T, Delta_i)`` (for ``"reverse"``).
        direction: ``"forward"`` composes left-to-right via ``matrix_scan_compose``;
            ``"reverse"`` composes right-to-left via ``matrix_scan_adjoint_compose``.
        inclusive: When ``return_all=True``, return inclusive vs exclusive prefix/suffix scan.
        return_all: If ``False``, return only the full interval reduction; if ``True``,
            return the length-``N`` scan list.
    """
    if direction not in ("forward", "reverse"):
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    n = len(chunks)
    if n == 0:
        raise ValueError("apply_matrix_scan_reference requires at least one chunk")

    def _identity_like(sample: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        a0, b0 = sample
        d_k = a0.shape[-1]
        eye = torch.eye(d_k, dtype=a0.dtype, device=a0.device).expand_as(a0).clone()
        return (eye, torch.zeros_like(b0))

    if not return_all:
        if n == 1:
            return (chunks[0][0].clone(), chunks[0][1].clone())
        if direction == "forward":
            acc = chunks[0]
            for c in chunks[1:]:
                acc = matrix_scan_compose(acc, c)
            return acc
        acc = chunks[-1]
        for c in reversed(chunks[:-1]):
            acc = matrix_scan_adjoint_compose(c, acc)
        return acc

    out: list = [None] * n
    if direction == "forward":
        if inclusive:
            acc = (chunks[0][0].clone(), chunks[0][1].clone())
            out[0] = acc
            for i in range(1, n):
                acc = matrix_scan_compose(acc, chunks[i])
                out[i] = acc
        else:
            acc = _identity_like(chunks[0])
            out[0] = acc
            for i in range(1, n):
                acc = matrix_scan_compose(acc, chunks[i - 1])
                out[i] = acc
    else:
        if inclusive:
            acc = (chunks[-1][0].clone(), chunks[-1][1].clone())
            out[-1] = acc
            for i in range(n - 2, -1, -1):
                acc = matrix_scan_adjoint_compose(chunks[i], acc)
                out[i] = acc
        else:
            acc = _identity_like(chunks[-1])
            out[-1] = acc
            for i in range(n - 2, -1, -1):
                acc = matrix_scan_adjoint_compose(chunks[i + 1], acc)
                out[i] = acc
    return out


def apply_reference(op: int, parts: list[Tensor | tuple[Tensor, Tensor]]) -> Any:
    """Reference semantics of algebraic page morphism over ordered list of shard tensors."""
    if op == RED_AFFINE_SCAN_F32:
        return apply_affine_scan_reference(parts, direction="forward", return_all=False)
    if op == RED_MATRIX_SCAN_F32:
        pair_parts: list[tuple[Tensor, Tensor]] = [p for p in parts if isinstance(p, tuple)]
        if len(pair_parts) != len(parts):
            raise TypeError("RED_MATRIX_SCAN_F32 expects list of (A, B) tensor tuples")
        return apply_matrix_scan_reference(pair_parts, direction="forward", return_all=False)
    if len(parts) == 1:
        return parts[0]
    tparts: list[Tensor] = [p for p in parts if isinstance(p, Tensor)]
    if len(tparts) != len(parts):
        raise TypeError(f"Algebraic op {op:#x} expects Tensor parts, got tuple element")
    if op in (RED_SUM_F32, RED_SUM_I32, RED_SUM_I64):
        out = tparts[0].clone()
        for p in tparts[1:]:
            out = out + p
        return out
    if op in (RED_SUM_F16, RED_SUM_BF16):
        out = tparts[0].to(torch.float32)
        for p in tparts[1:]:
            out = (out + p.to(torch.float32)).to(tparts[0].dtype).to(torch.float32)
        return out.to(tparts[0].dtype)
    if op in (RED_MAX_F32, RED_MAX_F16, RED_MAX_BF16):
        out = tparts[0].clone()
        for p in tparts[1:]:
            out = torch.maximum(out, p)
        return out
    if op in (RED_MIN_F32, RED_MIN_F16, RED_MIN_BF16):
        out = tparts[0].clone()
        for p in tparts[1:]:
            out = torch.minimum(out, p)
        return out
    if op == RED_ONLINE_SOFTMAX_F32:
        # Last dim is 128 floats (or general >=2 when ndim >= 2): [m, l, o_0..]
        row_w = tparts[0].shape[-1] if (tparts[0].ndim >= 2 and tparts[0].shape[-1] >= 2) else 128
        acc = tparts[0].reshape(-1, row_w).clone()
        for p in tparts[1:]:
            b = p.reshape(-1, row_w)
            m = torch.maximum(acc[:, 0:1], b[:, 0:1])
            finite = torch.isfinite(m)
            ea = torch.where(
                finite,
                torch.exp(torch.where(finite, acc[:, 0:1] - m, torch.zeros_like(m))),
                torch.zeros_like(m),
            )
            eb = torch.where(
                finite,
                torch.exp(torch.where(finite, b[:, 0:1] - m, torch.zeros_like(m))),
                torch.zeros_like(m),
            )
            acc[:, 0:1] = m
            acc[:, 1:] = acc[:, 1:] * ea + b[:, 1:] * eb
        return acc.reshape_as(tparts[0])
    if op == RED_WELFORD_F32:
        # Chan's parallel Welford monoid: last dim is 3 floats [count, mean, m2]
        orig_dtype = tparts[0].dtype
        acc = tparts[0].reshape(-1, 3).to(torch.float64).clone()
        for p in tparts[1:]:
            b = p.reshape(-1, 3).to(torch.float64)
            n_a, mu_a, m2_a = acc[:, 0], acc[:, 1], acc[:, 2]
            n_b, mu_b, m2_b = b[:, 0], b[:, 1], b[:, 2]
            n = n_a + n_b
            safe_n = torch.where(n > 0.0, n, torch.ones_like(n))
            delta = mu_b - mu_a
            mu = torch.where(
                n <= 0.0,
                torch.zeros_like(mu_a),
                torch.where(
                    n_a <= 0.0,
                    mu_b,
                    torch.where(n_b <= 0.0, mu_a, mu_a + delta * (n_b / safe_n)),
                ),
            )
            m2 = torch.where(
                n <= 0.0,
                torch.zeros_like(m2_a),
                torch.where(
                    n_a <= 0.0,
                    m2_b,
                    torch.where(
                        n_b <= 0.0,
                        m2_a,
                        m2_a + m2_b + (delta * delta) * (n_a * n_b / safe_n),
                    ),
                ),
            )
            acc = torch.stack((n, mu, m2), dim=-1)
        return acc.to(orig_dtype).reshape_as(tparts[0])
    if op == RED_ONLINE_LSE_F32:
        # Online log-sum-exp monoid: last dim is 2 floats [max, sum_exp]
        orig_dtype = tparts[0].dtype
        acc = tparts[0].reshape(-1, 2).to(torch.float64).clone()
        for p in tparts[1:]:
            b = p.reshape(-1, 2).to(torch.float64)
            m_a, l_a = acc[:, 0], acc[:, 1]
            m_b, l_b = b[:, 0], b[:, 1]
            m = torch.maximum(m_a, m_b)
            finite = torch.isfinite(m)
            ea = torch.where(
                finite,
                torch.exp(torch.where(finite, m_a - m, torch.zeros_like(m))),
                torch.zeros_like(m),
            )
            eb = torch.where(
                finite,
                torch.exp(torch.where(finite, m_b - m, torch.zeros_like(m))),
                torch.zeros_like(m),
            )
            l = l_a * ea + l_b * eb
            acc = torch.stack((m, l), dim=-1)
        return acc.to(orig_dtype).reshape_as(tparts[0])
    if op == RED_GUMBEL_MAX_F32:
        # Split Boltzmann / Gumbel-max sampling monoid: last dim is 3 floats [key_max, win_id, lse]
        orig_dtype = tparts[0].dtype
        acc = tparts[0].reshape(-1, 3).to(torch.float64).clone()
        for p in tparts[1:]:
            b = p.reshape(-1, 3).to(torch.float64)
            k_a, w_a, lse_a = acc[:, 0], acc[:, 1], acc[:, 2]
            k_b, w_b, lse_b = b[:, 0], b[:, 1], b[:, 2]
            tie_take_b = (k_b == k_a) & (
                (w_a < 0.0) | ((w_b >= 0.0) & (w_b < w_a))
            )
            take_b = (k_b > k_a) | tie_take_b
            k_out = torch.where(take_b, k_b, k_a)
            w_out = torch.where(take_b, w_b, w_a)
            lse_out = torch.logaddexp(lse_a, lse_b)
            acc = torch.stack((k_out, w_out, lse_out), dim=-1)
        return acc.to(orig_dtype).reshape_as(tparts[0])
    raise ValueError(f"unsupported algebraic op {op:#x}")


LOCAL_REDUCE = threading.local()


@torch.library.custom_op("mesh_algebra::reduce_send", mutates_args=())
def reduce_send(value: Tensor, group: int, op: int, tag: int) -> None:
    LOCAL_REDUCE.groups[group].put((tag, value))


@reduce_send.register_fake
def reduce_send_fake(value: Tensor, group: int, op: int, tag: int) -> None:
    return None


@torch.library.custom_op("mesh_algebra::reduce_recv", mutates_args=())
def reduce_recv(group: int, op: int, done_tag: int) -> Tensor:
    q = LOCAL_REDUCE.groups[group]
    if red_alg(op) == ALG_C2_INTERVAL:
        want = (done_tag >> 8) - (done_tag & 0xFF)
        items = [q.get() for _ in range(want)]
        items.sort(key=lambda pair: pair[0] & 0xFF)
        return apply_reference(op, [t for _, t in items])
    got = []
    weight = 0
    while weight < done_tag:
        t, v = q.get()
        got.append(v)
        weight += t
    return apply_reference(op, got)


_register_effectful_op(reduce_send, _EffectType.ORDERED)
_register_effectful_op(reduce_recv, _EffectType.ORDERED)
REDUCE_SEND = torch.ops.mesh_algebra.reduce_send.default
REDUCE_RECV = torch.ops.mesh_algebra.reduce_recv.default


def is_reduce_send(node: Any) -> bool:
    return getattr(node, "target", None) is REDUCE_SEND


def is_reduce_recv(node: Any) -> bool:
    return getattr(node, "target", None) is REDUCE_RECV


def reduce_group_of(node: Any) -> Any:
    if is_reduce_send(node):
        return node.args[1]
    return node.args[0] if is_reduce_recv(node) else None
