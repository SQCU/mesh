"""Pure FX Frontend Desugaring for ``aten::einsum``.

Translates Einstein summation strings strictly at the PyTorch FX ingestion boundary into
the exact same canonical ``TensorContract`` (or unary permute) representations used by
``aten::mm``, ``aten::bmm``, ``aten::matmul``, and ``aten::linear``. Nothing downstream
of FX ingestion parses einsum syntax or knows whether a contraction came from ``einsum``.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from .contract_ir import EpilogueSpec, TensorContract, row_major_strides


def _expand_ellipsis(sub: str, ndim: int, avail_letters: List[str]) -> Tuple[str, str]:
    if "..." not in sub:
        return sub, ""
    before, after = sub.split("...", 1)
    n_ell = ndim - (len(before) + len(after))
    if n_ell < 0:
        raise ValueError(f"Einsum subscript {sub!r} has too many dims for rank {ndim}")
    ell = "".join(avail_letters[:n_ell])
    return before + ell + after, ell


def normalize_einsum_equation(
    equation: str, shapes: Sequence[Tuple[int, ...]]
) -> Tuple[List[str], str]:
    """Expand ellipses and implicit outputs into explicit ``([sub_0, ...], out_sub)``."""
    eq = equation.replace(" ", "")
    if "->" in eq:
        lhs, rhs = eq.split("->", 1)
        explicit_out = True
    else:
        lhs, rhs = eq, ""
        explicit_out = False

    in_subs = lhs.split(",")
    if len(in_subs) != len(shapes):
        raise ValueError(f"Einsum {equation!r} expects {len(in_subs)} operands, got {len(shapes)}")

    used = {c for c in eq if c.isalpha()}
    avail = [c for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in used]

    max_ell = 0
    for s, sh in zip(in_subs, shapes):
        if "..." in s:
            before, after = s.split("...", 1)
            max_ell = max(max_ell, len(sh) - len(before) - len(after))
    ell_letters = avail[:max_ell]

    norm_in: List[str] = []
    for s, sh in zip(in_subs, shapes):
        if "..." in s:
            before, after = s.split("...", 1)
            n_ell = len(sh) - len(before) - len(after)
            if n_ell < 0:
                raise ValueError(f"Einsum subscript {s!r} exceeds rank {len(sh)}")
            norm_in.append(before + "".join(ell_letters[max_ell - n_ell :]) + after)
        else:
            if len(s) != len(sh):
                raise ValueError(f"Einsum subscript {s!r} rank mismatch vs shape {sh}")
            norm_in.append(s)

    if explicit_out:
        out_sub = rhs.replace("...", "".join(ell_letters)) if "..." in rhs else rhs
    else:
        counts: Dict[str, int] = {}
        for s in norm_in:
            for ch in s:
                counts[ch] = counts.get(ch, 0) + 1
        ell_set = set(ell_letters)
        rest = sorted(ch for ch, cnt in counts.items() if cnt == 1 and ch not in ell_set)
        out_sub = "".join(ell_letters) + "".join(rest)

    return norm_in, out_sub


def _contiguous_group_stride(
    axes_str: str,
    sub: str,
    shape: Tuple[int, ...],
    strides: Tuple[int, ...],
) -> Optional[Tuple[int, int]]:
    if not axes_str:
        return (1, 0)
    pos = [sub.index(ch) for ch in axes_str]
    dims = [int(shape[p]) for p in pos]
    sts = [int(strides[p]) for p in pos]
    if len(pos) == 1:
        return (dims[0], sts[0])
    size = 1
    for d in dims:
        size *= d
    base_stride = sts[-1]
    expected = base_stride
    for d, st in zip(reversed(dims), reversed(sts)):
        if d > 1 and st != expected:
            return None
        expected *= d
    return (size, base_stride)


def desugar_unary_einsum_permute(
    equation: str,
    a_shape: Tuple[int, ...],
) -> Optional[Tuple[int, ...]]:
    """If a unary einsum is a pure axis permutation (e.g. ``'bshd->bhsd'``), return the perm tuple."""
    norm_in, out_sub = normalize_einsum_equation(equation, [a_shape])
    a_sub = norm_in[0]
    if len(a_sub) == len(out_sub) and set(a_sub) == set(out_sub) and len(set(a_sub)) == len(a_sub):
        return tuple(a_sub.index(ch) for ch in out_sub)
    return None


def desugar_binary_einsum(
    equation: str,
    a_shape: Tuple[int, ...],
    b_shape: Tuple[int, ...],
    *,
    a_strides: Optional[Tuple[int, ...]] = None,
    b_strides: Optional[Tuple[int, ...]] = None,
    epilogue: Optional[EpilogueSpec] = None,
) -> Optional[TensorContract]:
    """Desugar a binary Einstein equation into the canonical ``TensorContract`` IR node."""
    norm_in, out_sub = normalize_einsum_equation(equation, [a_shape, b_shape])
    a_sub, b_sub = norm_in[0], norm_in[1]
    if len(set(a_sub)) != len(a_sub) or len(set(b_sub)) != len(b_sub) or len(set(out_sub)) != len(out_sub):
        return None

    a_st = a_strides if a_strides is not None else row_major_strides(a_shape)
    b_st = b_strides if b_strides is not None else row_major_strides(b_shape)

    dim_map: Dict[str, int] = {}
    for ch, d in zip(a_sub, a_shape):
        dim_map[ch] = int(d)
    for ch, d in zip(b_sub, b_shape):
        d_i = int(d)
        if ch in dim_map:
            if dim_map[ch] != d_i:
                if dim_map[ch] == 1:
                    dim_map[ch] = d_i
                elif d_i != 1:
                    return None
        else:
            dim_map[ch] = d_i

    out_shape = tuple(dim_map[ch] for ch in out_sub)
    out_st = row_major_strides(out_shape)

    set_a, set_b, set_o = set(a_sub), set(b_sub), set(out_sub)
    k_set = (set_a & set_b) - set_o
    if not k_set or (set_a - set_b - set_o) or (set_b - set_a - set_o):
        return None

    batch_list = [ch for ch in out_sub if ch in set_a and ch in set_b]
    m_list = [ch for ch in out_sub if ch in set_a and ch not in set_b]
    n_list = [ch for ch in out_sub if ch in set_b and ch not in set_a]
    k_list = [ch for ch in a_sub if ch in k_set]

    def _try_build(b_ax: List[str], m_ax: List[str], n_ax: List[str], k_ax: List[str]) -> Optional[TensorContract]:
        m_str, n_str, k_str = "".join(m_ax), "".join(n_ax), "".join(k_ax)
        ma = _contiguous_group_stride(m_str, a_sub, a_shape, a_st)
        ka = _contiguous_group_stride(k_str, a_sub, a_shape, a_st)
        kb = _contiguous_group_stride(k_str, b_sub, b_shape, b_st)
        nb = _contiguous_group_stride(n_str, b_sub, b_shape, b_st)
        mo = _contiguous_group_stride(m_str, out_sub, out_shape, out_st)
        no = _contiguous_group_stride(n_str, out_sub, out_shape, out_st)
        if None in (ma, ka, kb, nb, mo, no):
            return None
        M, s_am = ma
        K_a, s_ak = ka
        K_b, s_bk = kb
        N, s_bn = nb
        M_o, s_om = mo
        N_o, s_on = no
        if K_a != K_b or M != M_o or N != N_o or (s_on != 1 and N > 1):
            return None

        trans_a = (s_am == 1 and s_ak != 1) if (M > 1 and K_a > 1) else False
        trans_b = (s_bk == 1 and s_bn != 1) if (N > 1 and K_b > 1) else (s_bk <= s_bn)
        b_dims = tuple(dim_map[ch] for ch in b_ax)
        b_st_a = tuple(a_st[a_sub.index(ch)] if (ch in a_sub and a_shape[a_sub.index(ch)] > 1) else 0 for ch in b_ax)
        b_st_b = tuple(b_st[b_sub.index(ch)] if (ch in b_sub and b_shape[b_sub.index(ch)] > 1) else 0 for ch in b_ax)
        b_st_o = tuple(out_st[out_sub.index(ch)] for ch in b_ax)
        m_dims = tuple(dim_map[ch] for ch in m_ax) if m_ax else (1,)
        m_st_a = tuple(a_st[a_sub.index(ch)] for ch in m_ax) if m_ax else (K_a,)
        m_st_o = tuple(out_st[out_sub.index(ch)] for ch in m_ax) if m_ax else (N,)

        ep = epilogue or EpilogueSpec()
        return TensorContract(
            a_shape=tuple(int(x) for x in a_shape),
            b_shape=tuple(int(x) for x in b_shape),
            out_shape=out_shape,
            batch_dims=b_dims,
            batch_strides_a=b_st_a,
            batch_strides_b=b_st_b,
            batch_strides_o=b_st_o,
            M=M,
            N=N,
            K=K_a,
            stride_a_m=s_am if M > 1 else K_a,
            stride_a_k=s_ak if K_a > 1 else 1,
            stride_b_k=s_bk if K_b > 1 else 1,
            stride_b_n=s_bn if N > 1 else K_b,
            stride_o_m=s_om if M > 1 else N,
            stride_o_n=s_on if N > 1 else 1,
            trans_a=trans_a,
            trans_b=trans_b,
            m_dims=m_dims,
            m_strides_a=m_st_a,
            m_strides_o=m_st_o,
            epilogue=ep,
            sym_upper_mirror=ep.sym_upper_mirror,
            accum_src=ep.accum_src,
            scale_a=ep.scale_a,
            scale_b=ep.scale_b,
            debias_scheme=ep.debias_scheme,
        )

    res = _try_build(batch_list, m_list, n_list, k_list)
    if res is not None:
        return res
    for split in range(1, len(m_list)):
        res = _try_build(batch_list + m_list[:split], m_list[split:], n_list, k_list)
        if res is not None:
            return res
    for split in range(1, len(n_list)):
        res = _try_build(batch_list + n_list[:split], m_list, n_list[split:], k_list)
        if res is not None:
            return res
    return None


def decompose_multi_einsum(
    equation: str, shapes: Sequence[Tuple[int, ...]]
) -> List[Tuple[str, int, int]]:
    """Decompose an N-operand einsum into a minimum-FLOP tree of binary contractions."""
    norm_in, out_sub = normalize_einsum_equation(equation, shapes)
    if len(norm_in) == 2:
        return [(f"{norm_in[0]},{norm_in[1]}->{out_sub}", 0, 1)]

    dim_map: Dict[str, int] = {}
    for sub, sh in zip(norm_in, shapes):
        for ch, d in zip(sub, sh):
            dim_map[ch] = max(dim_map.get(ch, 1), int(d))

    active: List[Tuple[int, str]] = [(i, s) for i, s in enumerate(norm_in)]
    steps: List[Tuple[str, int, int]] = []
    next_id = len(norm_in)

    while len(active) > 2:
        best_cost = None
        best_pair = (0, 1)
        best_out = ""
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                si, sj = active[i][1], active[j][1]
                other_chars = set(out_sub)
                for k in range(len(active)):
                    if k != i and k != j:
                        other_chars.update(active[k][1])
                all_ij: List[str] = []
                for ch in si + sj:
                    if ch not in all_ij:
                        all_ij.append(ch)
                inter_out = "".join(ch for ch in all_ij if ch in other_chars)
                cost = math.prod(dim_map[ch] for ch in all_ij)
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_pair = (i, j)
                    best_out = inter_out
        i, j = best_pair
        id_a, sa = active[i]
        id_b, sb = active[j]
        if best_out and best_out[-1] in sa and best_out[-1] not in sb:
            id_a, sa, id_b, sb = id_b, sb, id_a, sa
        steps.append((f"{sa},{sb}->{best_out}", id_a, id_b))
        active.pop(j)
        active.pop(i)
        active.append((next_id, best_out))
        next_id += 1

    (id_a, sa), (id_b, sb) = active[0], active[1]
    if out_sub and out_sub[-1] in sa and out_sub[-1] not in sb:
        id_a, sa, id_b, sb = id_b, sb, id_a, sa
    steps.append((f"{sa},{sb}->{out_sub}", id_a, id_b))
    return steps
