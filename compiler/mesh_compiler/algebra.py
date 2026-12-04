# Switch-side algebraic page morphisms (Pages^k -> Pages^m) mirroring rdma/mesh-call.h & rdma/mesh-reduce.h.
# Ticket T1: explicit algebraic reduction IR and effectful custom ops for AOT placement & schedule lowering.
from dataclasses import dataclass
import math
import threading

import torch
from torch import Tensor
from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

# Algebraic classes (bits 7..6 of wire op byte, identical to rdma/mesh-call.h)
ALG_NONE = 0
ALG_C0_COMM = 1      # Commutative monoid: any order, any Steiner merge tree; tag = leaf weight
ALG_C1_LIFTED = 2    # Lifted commutative monoid (e.g. online softmax (m,l,o)); tag = leaf weight
ALG_C2_INTERVAL = 3  # Associative non-commutative monoid; tag = lo | (hi << 8) contiguous interval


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
}

ALGEBRAIC_OPS = REGISTRY


def op_for_aten(target, dtype: torch.dtype) -> int | None:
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
):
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

    def _identity_like(sample: Tensor | tuple[Tensor, Tensor]):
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


def apply_reference(op: int, parts: list[Tensor | tuple[Tensor, Tensor]]):
    """Reference semantics of algebraic page morphism over ordered list of shard tensors."""
    if op == RED_AFFINE_SCAN_F32:
        return apply_affine_scan_reference(parts, direction="forward", return_all=False)
    if len(parts) == 1:
        return parts[0]
    if op in (RED_SUM_F32, RED_SUM_I32, RED_SUM_I64):
        out = parts[0].clone()
        for p in parts[1:]:
            out = out + p
        return out
    if op in (RED_SUM_F16, RED_SUM_BF16):
        out = parts[0].to(torch.float32)
        for p in parts[1:]:
            out = (out + p.to(torch.float32)).to(parts[0].dtype).to(torch.float32)
        return out.to(parts[0].dtype)
    if op in (RED_MAX_F32, RED_MAX_F16, RED_MAX_BF16):
        out = parts[0].clone()
        for p in parts[1:]:
            out = torch.maximum(out, p)
        return out
    if op in (RED_MIN_F32, RED_MIN_F16, RED_MIN_BF16):
        out = parts[0].clone()
        for p in parts[1:]:
            out = torch.minimum(out, p)
        return out
    if op == RED_ONLINE_SOFTMAX_F32:
        # Last dim is 128 floats (or general >=2 when ndim >= 2): [m, l, o_0..]
        row_w = parts[0].shape[-1] if (parts[0].ndim >= 2 and parts[0].shape[-1] >= 2) else 128
        acc = parts[0].reshape(-1, row_w).clone()
        for p in parts[1:]:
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
        return acc.reshape_as(parts[0])
    if op == RED_WELFORD_F32:
        # Chan's parallel Welford monoid: last dim is 3 floats [count, mean, m2]
        orig_dtype = parts[0].dtype
        acc = parts[0].reshape(-1, 3).to(torch.float64).clone()
        for p in parts[1:]:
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
        return acc.to(orig_dtype).reshape_as(parts[0])
    if op == RED_ONLINE_LSE_F32:
        # Online log-sum-exp monoid: last dim is 2 floats [max, sum_exp]
        orig_dtype = parts[0].dtype
        acc = parts[0].reshape(-1, 2).to(torch.float64).clone()
        for p in parts[1:]:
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
        return acc.to(orig_dtype).reshape_as(parts[0])
    if op == RED_GUMBEL_MAX_F32:
        # Split Boltzmann / Gumbel-max sampling monoid: last dim is 3 floats [key_max, win_id, lse]
        orig_dtype = parts[0].dtype
        acc = parts[0].reshape(-1, 3).to(torch.float64).clone()
        for p in parts[1:]:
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
        return acc.to(orig_dtype).reshape_as(parts[0])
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


def is_reduce_send(node) -> bool:
    return getattr(node, "target", None) is REDUCE_SEND


def is_reduce_recv(node) -> bool:
    return getattr(node, "target", None) is REDUCE_RECV


def reduce_group_of(node):
    if is_reduce_send(node):
        return node.args[1]
    return node.args[0] if is_reduce_recv(node) else None
