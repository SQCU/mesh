"""General Einstein Contraction & Streaming Online-Monoid IR for MeshCompiler.

Replaces op-name-specific pattern matching with index-space linear algebra:
  - ``EinsumContract``: arbitrary strided batched 2-tensor contraction
    ``O[B, M, N] = sum_K A[B, M, K] * B[B, K, N]`` supporting zero-copy
    transposes, interleaved head layouts (BSHD / BHSD), and GQA broadcasts
    (stride = 0 along group-shared axes).
  - ``EpilogueSpec``: composable cooperative-tensor epilogue DAG
    (scale, residual accumulation, softcap, SiLU/GeLU/ReLU/tanh).
  - ``StreamingSoftmaxContract``: algebraic derivation of online-monoid
    FlashAttention from ANY producer-consumer chain
      ``C1(Q, K) -> [scale / softcap / causal / window] -> softmax(L) -> C2(P, V)``
    eliminating O(Q * KV) HBM materialization without naming ``sdpa``.
  - ``DualContractionActSpec``: register-fused dual-accumulator contraction
    ``act(X @ Wg^T) * (X @ Wu^T)`` derived from any sibling contraction pair.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Sequence, Tuple


class TensorAtom(IntEnum):
    """Element storage / literal-MMA atom within a uniform or mixed-stratum tensor."""
    BF16 = 0
    FP16 = 1
    FP8_E4M3 = 2
    INT8_SYM = 3
    INT4_SYM = 4
    NVFP4_E2M1 = 5


@dataclass(frozen=True)
class StratumSpec:
    """One dtype/scale stratum inside a single logical tensor (supports BlockSplit / intra-tensor mixed dtypes)."""
    col_start: int
    col_extent: int
    atom: TensorAtom = TensorAtom.BF16
    scale_group: int = 0   # 0=unscaled, -1=per-row f32, 16=nvfp4 blk16, 32=blk32, 64=blk64
    basis: str = "id"      # "id" or "fwht64"
    buf_slot: int = 0
    scale_slot: int = -1


@dataclass(frozen=True)
class MixedTensorDomain:
    """Universal tensor domain covering uniform BF16/FP8/INT8/INT4/NVFP4 AND intra-tensor mixed strata.

    All strata along the contracted axis accumulate directly into the same FP32
    register tile before rescaling, softmax, or epilogue reprojection — zero HBM partial sums.
    """
    strata: Tuple[StratumSpec, ...] = field(default_factory=tuple)

    @staticmethod
    def uniform(
        extent: int,
        atom: TensorAtom = TensorAtom.BF16,
        *,
        scale_group: int = 0,
        basis: str = "id",
        buf_slot: int = 0,
        scale_slot: int = -1,
    ) -> "MixedTensorDomain":
        return MixedTensorDomain(
            strata=(
                StratumSpec(
                    col_start=0,
                    col_extent=int(extent),
                    atom=atom,
                    scale_group=int(scale_group),
                    basis=basis,
                    buf_slot=int(buf_slot),
                    scale_slot=int(scale_slot),
                ),
            )
        )

    @property
    def is_uniform(self) -> bool:
        return len(self.strata) <= 1

    @property
    def is_uniform_bf16(self) -> bool:
        return (not self.strata) or (len(self.strata) == 1 and self.strata[0].atom == TensorAtom.BF16)

    @property
    def primary_atom(self) -> TensorAtom:
        return self.strata[0].atom if self.strata else TensorAtom.BF16

    def mma_flavor(self, other: "MixedTensorDomain") -> str:
        if not self.is_uniform or not other.is_uniform:
            return "mixed_strata"
        a, b = self.primary_atom, other.primary_atom
        if a == TensorAtom.BF16 and b == TensorAtom.BF16:
            return "16@16_bf16"
        if a == TensorAtom.FP16 and b == TensorAtom.FP16:
            return "16@16_fp16"
        if a == TensorAtom.FP8_E4M3 and b == TensorAtom.FP8_E4M3:
            return "8@8_fp8"
        if a == TensorAtom.INT8_SYM and b == TensorAtom.INT8_SYM:
            return "8@8_i8"
        if a == TensorAtom.INT8_SYM and b == TensorAtom.INT4_SYM:
            return "8@4_i8i4"
        if a == TensorAtom.INT4_SYM and b == TensorAtom.INT4_SYM:
            return "4@4_i4"
        if a == TensorAtom.NVFP4_E2M1 and b == TensorAtom.NVFP4_E2M1:
            return "4@4_nvfp4"
        return f"mixed_{a.name.lower()}_{b.name.lower()}"


@dataclass(frozen=True)
class StreamingSoftmaxSchedule:
    """Unified FlashAttention-4-grade IR schedule lowered identically to Apple AIR and Blackwell SM120 SASS.

    Captures all algorithmic optimizations at the IR level so both backends execute
    the exact same loop structure, numeric algebra, and wave load-balancing:
      1. Macro-tiling (bq, bkv, full_dv_resident=True -> zero redundant Q@K^T across D_v).
      2. Algebraic base-2 softmax rewrite (scale_log2 = scale * log2(e) -> fast_exp2 / MUFU.EX2).
      3. Causal / window loop splitting (unmasked interior loop + masked boundary + early exit).
      4. FA4 conditional rescale elision (skip O *= alpha when running max does not jump).
      5. Reverse-Q causal wave scheduling (longest causal blocks launch first).
      6. Multi-stage async pipeline depth & mixed-dtype / BlockSplit Q,K,V domains.
    """
    bq: int = 64
    bkv: int = 64
    full_dv_resident: bool = True
    use_exp2: bool = True
    split_causal_loops: bool = True
    conditional_rescale: bool = True
    rescale_threshold: float = 0.0
    reverse_causal_grid: bool = True
    pipeline_stages: int = 2
    num_warps: int = 4
    q_domain: Optional[MixedTensorDomain] = None
    k_domain: Optional[MixedTensorDomain] = None
    v_domain: Optional[MixedTensorDomain] = None
    p_quant_atom: TensorAtom = TensorAtom.BF16  # BF16, FP8_E4M3, INT8_SYM, or NVFP4_E2M1 for literal P@V!

    @property
    def log2e(self) -> float:
        return 1.4426950408889634


def select_streaming_softmax_schedule(
    sc: "StreamingSoftmaxContract",
    *,
    target: str = "apple_air",
    q_domain: Optional[MixedTensorDomain] = None,
    k_domain: Optional[MixedTensorDomain] = None,
    v_domain: Optional[MixedTensorDomain] = None,
    p_quant_atom: Optional[TensorAtom] = None,
) -> StreamingSoftmaxSchedule:
    """Select the canonical FA4-grade IR schedule for any StreamingSoftmaxContract & backend."""
    qd = q_domain or sc.q_domain or MixedTensorDomain.uniform(sc.D_k, TensorAtom.BF16)
    kd = k_domain or sc.k_domain or MixedTensorDomain.uniform(sc.D_k, TensorAtom.BF16)
    vd = v_domain or sc.v_domain or MixedTensorDomain.uniform(sc.D_v, TensorAtom.BF16)

    # Choose P quantization atom to match V's literal MMA flavor (e.g. 4@4, 8@8, or 16@16)
    if p_quant_atom is not None:
        pa = p_quant_atom
    elif vd.is_uniform and vd.primary_atom in (TensorAtom.FP8_E4M3, TensorAtom.INT8_SYM, TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM):
        pa = vd.primary_atom
    else:
        pa = TensorAtom.BF16

    if target == "sm120_sass":
        # Matches cuDNN sm120 64x64x128 4x1x1 (168 regs, 3 CTAs/SM) — and scales to 64x128 for 4@4 / 8@8!
        bq = 64
        bkv = 64 if sc.D_k <= 128 else 32
        stages = 2
        return StreamingSoftmaxSchedule(
            bq=bq,
            bkv=bkv,
            full_dv_resident=(sc.D_v <= 256),
            use_exp2=True,
            split_causal_loops=True,
            conditional_rescale=True,
            rescale_threshold=0.0,
            reverse_causal_grid=sc.causal,
            pipeline_stages=stages,
            num_warps=4,
            q_domain=qd,
            k_domain=kd,
            v_domain=vd,
            p_quant_atom=pa,
        )

    # Apple AIR (M5 Ultra / M5 Max / M4 Pro): 64x64 macro-tile + full D_v residency (zero 2x Q@K^T redundancy!)
    # Overlaid sm_sp buffer keeps TG SRAM at 16 KB (2 concurrent TGs/core on Apple GPU!).
    bq = 64 if sc.Q_len >= 64 else 32
    bkv = 64 if sc.KV_len >= 64 else 32
    return StreamingSoftmaxSchedule(
        bq=bq,
        bkv=bkv,
        full_dv_resident=(sc.D_v <= 128),
        use_exp2=True,
        split_causal_loops=True,
        conditional_rescale=True,
        rescale_threshold=0.0,
        reverse_causal_grid=sc.causal,
        pipeline_stages=2,
        num_warps=4,
        q_domain=qd,
        k_domain=kd,
        v_domain=vd,
        p_quant_atom=pa,
    )


def _row_major_strides(shape: Sequence[int]) -> Tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= int(shape[i])
    return tuple(strides)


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
    """Normalize an Einstein equation (handle whitespace, implicit output, ellipsis)."""
    eq = equation.replace(" ", "")
    if "->" in eq:
        lhs_s, out_s = eq.split("->", 1)
        explicit_out = True
    else:
        lhs_s, out_s = eq, ""
        explicit_out = False
    in_subs = lhs_s.split(",")
    if len(in_subs) != len(shapes):
        raise ValueError(f"Einsum expects {len(in_subs)} operands, got {len(shapes)}")

    used = set(lhs_s.replace(".", "").replace(",", "")) | set(out_s.replace(".", ""))
    avail = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" if c not in used]

    ell_letters = ""
    norm_in: List[str] = []
    for sub, sh in zip(in_subs, shapes):
        if "..." in sub:
            if not ell_letters:
                exp, ell_letters = _expand_ellipsis(sub, len(sh), avail)
            else:
                exp = sub.replace("...", ell_letters)
            norm_in.append(exp)
        else:
            norm_in.append(sub)

    if explicit_out:
        norm_out = out_s.replace("...", ell_letters)
    else:
        counts: Dict[str, int] = {}
        for sub in norm_in:
            for ch in sub:
                counts[ch] = counts.get(ch, 0) + 1
        norm_out = ell_letters + "".join(sorted(ch for ch, c in counts.items() if c == 1 and ch not in ell_letters))

    return norm_in, norm_out


@dataclass(frozen=True)
class EpilogueSpec:
    """Composable elementwise epilogue fused directly into cooperative-tensor store."""
    scale: float = 1.0
    accum_out: bool = False
    softcap: float = 0.0
    act: str = ""  # "", "silu", "gelu", "relu", "tanh"

    @property
    def is_identity(self) -> bool:
        return self.scale == 1.0 and not self.accum_out and self.softcap == 0.0 and not self.act

    def tag(self) -> str:
        parts = []
        if self.accum_out:
            parts.append("a1")
        if self.scale != 1.0:
            parts.append(f"sc{abs(hash(round(self.scale, 8))) % 100000}")
        if self.softcap != 0.0:
            parts.append(f"cap{abs(hash(round(self.softcap, 6))) % 100000}")
        if self.act:
            parts.append(self.act)
        return "_".join(parts) if parts else "id"


@dataclass(frozen=True)
class EinsumContract:
    """Canonical strided batched 2D tensor contraction parsed from any Einstein equation.

    Represents:
        O[b, m, n] = sum_{k=0..K-1} A[b, m, k] * B[b, k, n]
    with exact element strides in A, B, and O (zero-copy for arbitrary transposes,
    interleaved BSHD/BHSD layouts, and GQA broadcast dimensions where stride == 0).
    """
    equation: str
    a_sub: str
    b_sub: str
    out_sub: str
    a_shape: Tuple[int, ...]
    b_shape: Tuple[int, ...]
    out_shape: Tuple[int, ...]
    batch_axes: str
    m_axes: str
    n_axes: str
    k_axes: str
    batch_dims: Tuple[int, ...]
    batch_strides_a: Tuple[int, ...]
    batch_strides_b: Tuple[int, ...]
    batch_strides_o: Tuple[int, ...]
    M: int
    N: int
    K: int
    stride_a_m: int
    stride_a_k: int
    stride_b_k: int
    stride_b_n: int
    stride_o_m: int
    stride_o_n: int
    trans_a: bool
    trans_b: bool
    epilogue: EpilogueSpec = field(default_factory=EpilogueSpec)
    a_domain: Optional[MixedTensorDomain] = None
    b_domain: Optional[MixedTensorDomain] = None

    @property
    def total_batch(self) -> int:
        return math.prod(self.batch_dims) if self.batch_dims else 1

    @property
    def flops(self) -> int:
        return 2 * self.total_batch * self.M * self.N * self.K


def _contiguous_group_stride(
    axes_str: str,
    sub: str,
    shape: Tuple[int, ...],
    strides: Tuple[int, ...],
) -> Optional[Tuple[int, int]]:
    """Verify that `axes_str` forms a single contiguous stride-regular block in `sub`.

    Returns (size, base_stride) where iterating flat idx 0..size-1 steps by `base_stride`,
    or None if non-contiguous / split across multiple non-adjacent strides.
    """
    if not axes_str:
        return (1, 0)
    pos = [sub.index(ch) for ch in axes_str]
    # Axes must appear in strictly increasing order inside `sub` (so flattening preserves order)
    # and form a contiguous block (ignoring size-1 dims between them).
    if pos != sorted(pos):
        return None
    for i in range(len(pos) - 1):
        for p_mid in range(pos[i] + 1, pos[i + 1]):
            if shape[p_mid] != 1:
                return None
    size = 1
    for p in pos:
        size *= int(shape[p])
    # Innermost (rightmost) axis determines element step stride.
    base_stride = int(strides[pos[-1]]) if size > 1 else 0
    # Verify outer axes match exact packed stride product
    expected = base_stride
    for p in reversed(pos):
        d = int(shape[p])
        if d > 1 and int(strides[p]) != expected:
            return None
        expected *= d
    return (size, base_stride)


def parse_binary_einsum(
    equation: str,
    a_shape: Tuple[int, ...],
    b_shape: Tuple[int, ...],
    *,
    a_strides: Optional[Tuple[int, ...]] = None,
    b_strides: Optional[Tuple[int, ...]] = None,
    epilogue: Optional[EpilogueSpec] = None,
) -> Optional[EinsumContract]:
    """Parse any binary Einstein contraction into a zero-copy strided 2D+batch contract.

    Returns ``None`` if the equation requires non-GEMM scatter/trace/non-contiguous
    index flattening (caller can fall back or split).
    """
    norm_in, out_sub = normalize_einsum_equation(equation, [a_shape, b_shape])
    a_sub, b_sub = norm_in[0], norm_in[1]
    if len(set(a_sub)) != len(a_sub) or len(set(b_sub)) != len(b_sub) or len(set(out_sub)) != len(out_sub):
        return None  # repeated index within a single operand (trace/diagonal)

    a_st = a_strides if a_strides is not None else _row_major_strides(a_shape)
    b_st = b_strides if b_strides is not None else _row_major_strides(b_shape)

    # Resolve dimension sizes (supporting size-1 broadcast on batch axes!)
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
    out_st = _row_major_strides(out_shape)

    set_a, set_b, set_o = set(a_sub), set(b_sub), set(out_sub)
    # Every contracted axis must appear in both A and B (no pure unary reduction here)
    k_set = (set_a & set_b) - set_o
    if not k_set:
        return None
    if (set_a - set_b - set_o) or (set_b - set_a - set_o):
        return None  # pure uncontracted sum axis on one operand

    # Classify output axes into batch, M (free-A), N (free-B)
    batch_list = [ch for ch in out_sub if ch in set_a and ch in set_b]
    m_list = [ch for ch in out_sub if ch in set_a and ch not in set_b]
    n_list = [ch for ch in out_sub if ch in set_b and ch not in set_a]
    # Keep K axes in A's order
    k_list = [ch for ch in a_sub if ch in k_set]

    # Note: for GQA like "bghqd,bgkd->bghqk", `h` is in A and Out (not B) -> classified as M!
    # Check if moving any outer non-contiguous M axis (like `h` in "bghqd,bgkd->bghqk") into batch
    # with stride_b = 0 makes M contiguous! That handles GQA ZERO-COPY automatically!
    def _try_build(b_ax: List[str], m_ax: List[str], n_ax: List[str], k_ax: List[str]) -> Optional[EinsumContract]:
        b_str = "".join(b_ax)
        m_str = "".join(m_ax)
        n_str = "".join(n_ax)
        k_str = "".join(k_ax)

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
        if K_a != K_b or M != M_o or N != N_o:
            return None

        # Determine hardware transpose flags from inner-most (unit-stride) dimension!
        # Apple AIR matmul2d:
        #   trans_a = False -> tA ext=(K, M), str=(s_ak, s_am) [fast dim is K]
        #   trans_a = True  -> tA ext=(M, K), str=(s_am, s_ak) [fast dim is M]
        #   trans_b = True  -> tB ext=(K, N), str=(s_bk, s_bn) [fast dim is K, computes A @ B^T]
        #   trans_b = False -> tB ext=(N, K), str=(s_bn, s_bk) [fast dim is N, computes A @ B]
        trans_a = (s_am == 1 and s_ak != 1) if (M > 1 and K_a > 1) else False
        trans_b = (s_bk == 1 and s_bn != 1) if (N > 1 and K_b > 1) else (s_bk <= s_bn)

        # Output must have unit stride along N (or M==1) for cooperative_tensor_store_dv_b16
        # (Or if s_om == 1 and s_on > 1, we can still store transposed tY with ext=(M, N), str=(s_om, s_on)!)
        if s_on != 1 and N > 1:
            return None

        b_dims = tuple(dim_map[ch] for ch in b_ax)
        b_st_a = tuple(
            (a_st[a_sub.index(ch)] if (ch in a_sub and a_shape[a_sub.index(ch)] > 1) else 0)
            for ch in b_ax
        )
        b_st_b = tuple(
            (b_st[b_sub.index(ch)] if (ch in b_sub and b_shape[b_sub.index(ch)] > 1) else 0)
            for ch in b_ax
        )
        b_st_o = tuple(out_st[out_sub.index(ch)] for ch in b_ax)

        return EinsumContract(
            equation=f"{a_sub},{b_sub}->{out_sub}",
            a_sub=a_sub,
            b_sub=b_sub,
            out_sub=out_sub,
            a_shape=tuple(int(x) for x in a_shape),
            b_shape=tuple(int(x) for x in b_shape),
            out_shape=out_shape,
            batch_axes=b_str,
            m_axes=m_str,
            n_axes=n_str,
            k_axes=k_str,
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
            epilogue=epilogue or EpilogueSpec(),
        )

    res = _try_build(batch_list, m_list, n_list, k_list)
    if res is not None:
        return res

    # GQA / broadcast promotion: if an outer M axis (e.g. `h` in `bghqd,bgkd->bghqk`) is not
    # contiguous with the inner M axis `q` in Out or A, promote leading M axes into batch_axes
    # with stride_b = 0! (Zero-copy GQA without repeat_interleave!)
    if len(m_list) > 1:
        for split in range(1, len(m_list)):
            res = _try_build(batch_list + m_list[:split], m_list[split:], n_list, k_list)
            if res is not None:
                return res
    # Same for leading N axes
    if len(n_list) > 1:
        for split in range(1, len(n_list)):
            res = _try_build(batch_list + n_list[:split], m_list, n_list[split:], k_list)
            if res is not None:
                return res
    return None


def decompose_multi_einsum(
    equation: str, shapes: Sequence[Tuple[int, ...]]
) -> List[Tuple[str, int, int]]:
    """Decompose an N-operand einsum into a minimum-FLOP tree of binary contractions.

    Returns list of ``(binary_eq, idx_a, idx_b)`` where operand indices ``>= len(shapes)``
    refer to outputs of previous steps.
    """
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
                all_ij = []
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
        # Order operands so the innermost output axis belongs to B (unit-stride N output)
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


@dataclass(frozen=True)
class StreamingSoftmaxContract:
    """Fused online-monoid streaming contraction chain (derived algebraically from einsum).

    Represents:
        S[b, q, k] = E1(sum_d Q[b, q, d] * K[b, k, d])
        P[b, q, k] = softmax_k(S[b, q, k])
        O[b, q, v] = sum_k P[b, q, k] * V[b, k, v]
    compiled into ONE zero-O(Q*KV) HBM Apple AIR cooperative-tensor kernel.
    """
    batch_dims: Tuple[int, ...]
    batch_strides_q: Tuple[int, ...]
    batch_strides_k: Tuple[int, ...]
    batch_strides_v: Tuple[int, ...]
    batch_strides_o: Tuple[int, ...]
    Q_len: int
    KV_len: int
    D_k: int
    D_v: int
    stride_q_m: int
    stride_q_d: int
    stride_k_l: int
    stride_k_d: int
    stride_v_l: int
    stride_v_d: int
    stride_o_m: int
    stride_o_d: int
    scale: float = 1.0
    softcap: float = 0.0
    causal: bool = False
    causal_diag: int = 1  # mask k >= q + causal_diag (matches torch.triu(diagonal=1)!)
    window_size: int = 0
    save_lse: bool = False
    q_domain: Optional[MixedTensorDomain] = None
    k_domain: Optional[MixedTensorDomain] = None
    v_domain: Optional[MixedTensorDomain] = None
    schedule: Optional[StreamingSoftmaxSchedule] = None

    @property
    def total_batch(self) -> int:
        return math.prod(self.batch_dims) if self.batch_dims else 1

    @property
    def flops(self) -> int:
        # 2 * B * Q * KV * (D_k + D_v), halved when causal & Q == KV
        base = 2 * self.total_batch * self.Q_len * self.KV_len * (self.D_k + self.D_v)
        return base // 2 if (self.causal and self.Q_len == self.KV_len) else base


@dataclass(frozen=True)
class DualContractionActSpec:
    """Register-fused dual-accumulator contraction: O = act(X @ Wg^T) * (X @ Wu^T).

    Loads X ONCE into cooperative-tensor registers, accumulates D_g and D_u in parallel,
    applies act(D_g) * D_u in registers, and writes ONE output tensor (3x less activation HBM).
    """
    M: int
    N: int
    K: int
    act_kind: int  # 1 = SiLU, 0 = GeLU
    stride_x_m: int
    stride_x_k: int
    stride_wg_n: int
    stride_wg_k: int
    stride_wu_n: int
    stride_wu_k: int
    stride_o_m: int
    stride_o_n: int
    trans_b_g: bool = True
    trans_b_u: bool = True


def match_streaming_softmax_pair(
    c1: EinsumContract,
    c2: EinsumContract,
    softmax_dim: int,
    *,
    scale: float = 1.0,
    softcap: float = 0.0,
    causal: bool = False,
    causal_diag: int = 1,
    window_size: int = 0,
    save_lse: bool = False,
) -> Optional[StreamingSoftmaxContract]:
    """Algebraically verify that ``C1(Q, K) -> softmax(dim) -> C2(P, V)`` forms a valid
    online associative monoid streaming contraction over the reduction axis ``L``.

    Works for ANY index letters, ANY batch/head/GQA layout (BHSD, BSHD, etc.),
    and ANY D_k, D_v (no named ``sdpa`` op required).
    """
    ndim_s = len(c1.out_shape)
    sm_ax = softmax_dim if softmax_dim >= 0 else (ndim_s + softmax_dim)
    if sm_ax < 0 or sm_ax >= ndim_s or sm_ax >= len(c2.a_sub):
        return None
    l_char_c1 = c1.out_sub[sm_ax]
    l_char_c2 = c2.a_sub[sm_ax]

    # Axis L (alpha-equivalent between c1 and c2!) must be C1's free-N axis AND C2's contracted-K axis!
    if c1.n_axes != l_char_c1 or c2.k_axes != l_char_c2:
        return None
    # C1 and C2 must share identical batch dimensions and identical M (query) axis!
    if c1.batch_dims != c2.batch_dims or c1.M != c2.M or c1.N != c2.K:
        return None
    # C1 produces Q@K^T (K contracted over D_k, fast dim D_k on Q and K)
    if c1.trans_a or not c1.trans_b:
        return None
    # C2 consumes P (row-major [Q, L]) and V (fast dim D_v: trans_b == False)
    if c2.trans_a or c2.trans_b:
        return None
    if c1.stride_o_n != 1 or c2.stride_o_n != 1:
        return None

    # If causal masking applies to the innermost query axis while outer M axes exist
    # (e.g. GQA "bghqd,bgkd->bghqk" where M folded "hq"), promote outer M axes into batch
    # with stride_k = stride_v = 0 so q in [0, Q_len) matches causal_diag exactly!
    b_dims = list(c1.batch_dims)
    b_sq = list(c1.batch_strides_a)
    b_sk = list(c1.batch_strides_b)
    b_sv = list(c2.batch_strides_b)
    b_so = list(c2.batch_strides_o)
    q_len = c1.M
    if len(c1.m_axes) > 1 and (causal or window_size > 0):
        outer_m = c1.m_axes[:-1]
        inner_q = c1.m_axes[-1]
        q_len = int(c1.a_shape[c1.a_sub.index(inner_q)])
        a_st = _row_major_strides(c1.a_shape)
        o_st = _row_major_strides(c2.out_shape)
        for ch in outer_m:
            b_dims.append(int(c1.a_shape[c1.a_sub.index(ch)]))
            b_sq.append(int(a_st[c1.a_sub.index(ch)]))
            b_sk.append(0)
            b_sv.append(0)
            b_so.append(int(o_st[c2.out_sub.index(ch)]))

    return StreamingSoftmaxContract(
        batch_dims=tuple(b_dims),
        batch_strides_q=tuple(b_sq),
        batch_strides_k=tuple(b_sk),
        batch_strides_v=tuple(b_sv),
        batch_strides_o=tuple(b_so),
        Q_len=q_len,
        KV_len=c1.N,
        D_k=c1.K,
        D_v=c2.N,
        stride_q_m=c1.stride_a_m,
        stride_q_d=c1.stride_a_k,
        stride_k_l=c1.stride_b_n,
        stride_k_d=c1.stride_b_k,
        stride_v_l=c2.stride_b_k,
        stride_v_d=c2.stride_b_n,
        stride_o_m=c2.stride_o_m,
        stride_o_d=c2.stride_o_n,
        scale=scale,
        softcap=softcap,
        causal=causal,
        causal_diag=causal_diag,
        window_size=window_size,
        save_lse=save_lse,
    )
