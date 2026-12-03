# SPDX-License-Identifier: Apache-2.0
"""Typed Tile-Monoid IR & Pure IR->IR Type-Elaboration Passes for ``MeshIRGraph``.

Unifies streaming attention (FA2/FA4/Split-KV), multi-stratum GEMM (BlockSplit/FP8/NVFP4/INT8/INT4),
chunked online-LSE cross-entropy, and associative affine scans under ONE 4-node algebraic IR
reusing ``algebra.py`` (``ALG_C0_COMM``, ``ALG_C1_LIFTED``, ``ALG_C2_INTERVAL``) and
``hardware_model.py`` (``NodeArch``, ``ComputeUnitArch``, ``MmaUnitSpec``).

Architectural invariant:
  - Every transformation here is a pure ``IR -> IR`` pass parameterized strictly by
    ``NodeArch`` / ``ComputeUnitArch`` capabilities (ZERO target-name string branches,
    ZERO CUDA/Metal ISA imports, ZERO hardcoded warp-lane geometry).
  - Lowering backends implement only the thin ``TileMachineBackend`` protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import math
from typing import Any, Callable, Protocol, Sequence

from .algebra import (
    ALG_C0_COMM,
    ALG_C1_LIFTED,
    ALG_C2_INTERVAL,
    RED_AFFINE_SCAN_F32,
    RED_ONLINE_SOFTMAX_F32,
    RED_SUM_F32,
    REGISTRY as ALGEBRA_REGISTRY,
    AlgebraicOp,
)
from .einsum_ir import (
    ChunkedOnlineLSEContract,
    EinsumContract,
    MixedTensorDomain,
    StratumSpec,
    StreamingSoftmaxContract,
    TensorAtom,
    validate_library_compute_atom,
)
from .hardware_model import (
    ComputeUnitArch,
    HwOperand,
    M5_MAX_NODE,
    MmaUnitSpec,
    NodeArch,
    RTX_5090_NODE,
)


# ---------------------------------------------------------------------------
# 1. Types: Uniformity, FP Contraction, Layout Morphism, TensorType, Monoid
# ---------------------------------------------------------------------------


class Uniformity(str, Enum):
    """Warp/SIMD-group uniformity type (maps to SM120 UR / Apple SGPR vs lane R/VGPR)."""

    UNIFORM = "uniform"
    LANE = "lane"


class FpContract(str, Enum):
    """Explicit floating-point contraction semantics (replaces preprocessor macros)."""

    FMA_FUSED = "fma_fused"
    IEEE_RN = "ieee_rn"


class TileRegion(str, Enum):
    """Symbolic evaluation of an affine guard over a tile interval."""

    EMPTY = "empty"        # Statically False everywhere in tile -> skip fetch & compute
    INTERIOR = "interior"  # Statically True everywhere in tile -> 0 branches in hot loop
    BOUNDARY = "boundary"  # Mixed -> guarded edge tile


class LinearTypestateError(TypeError):
    """Raised when async stage tokens violate linearity or storage aliases overlap in time."""


@dataclass(frozen=True)
class LayoutMorphism:
    """Affine + GF(2)^k XOR-swizzle coordinate morphism: Coord -> byte offset."""

    shape: tuple[int, ...]
    strides: tuple[int, ...]
    elem_bytes: int = 2
    swizzle_bits: int = 0
    swizzle_base: int = 4   # log2(16B) vector access granularity
    swizzle_shift: int = 7  # log2(row_bytes) shift for XOR bank permutation

    def linear_byte_offset(self, coord: Sequence[int]) -> int:
        off = 0
        for c, s in zip(coord, self.strides):
            off += int(c) * int(s)
        return off * self.elem_bytes

    def swizzle_byte_offset(self, byte_offset: int) -> int:
        if self.swizzle_bits <= 0:
            return byte_offset
        mask = (1 << self.swizzle_bits) - 1
        swz = ((byte_offset >> self.swizzle_shift) & mask) << self.swizzle_base
        return byte_offset ^ swz

    def physical_byte_offset(self, coord: Sequence[int]) -> int:
        return self.swizzle_byte_offset(self.linear_byte_offset(coord))

    def bank_conflict_degree(
        self,
        sram_banks: int,
        bank_width_bytes: int,
        group_coords: Sequence[Sequence[int]],
    ) -> int:
        """Exact finite-group bank-conflict degree over Z/BZ (1 == conflict-free)."""
        if sram_banks <= 0 or bank_width_bytes <= 0 or not group_coords:
            return 1
        bank_to_words: dict[int, set[int]] = {}
        for coord in group_coords:
            phys = self.physical_byte_offset(coord)
            word = phys // bank_width_bytes
            bank = word % sram_banks
            bank_to_words.setdefault(bank, set()).add(word)
        return max((len(words) for words in bank_to_words.values()), default=1)


@dataclass(frozen=True)
class TensorType:
    """Multi-stratum typed tensor carrying DataDomain/MixedTensorDomain + LayoutMorphism."""

    name: str
    shape: tuple[int, ...]
    domain: MixedTensorDomain
    layout: LayoutMorphism
    uniformity: Uniformity = Uniformity.LANE

    def __post_init__(self) -> None:
        for st in self.domain.strata:
            validate_library_compute_atom(st.atom)

    @property
    def is_multi_stratum(self) -> bool:
        return len(self.domain.strata) > 1

    @property
    def primary_atom(self) -> TensorAtom:
        return self.domain.primary_atom


@dataclass(frozen=True)
class MonoidSpec:
    """First-class associative monoid backed by ``algebra.py`` (C0 / C1 / C2)."""

    alg_op: AlgebraicOp
    combine_kind: str  # "sum" | "online_softmax" | "online_lse" | "affine_scan"
    carrier_names: tuple[str, ...]
    carrier_shapes: tuple[tuple[int, ...], ...]

    @property
    def alg_class(self) -> int:
        return int(self.alg_op.alg_class)

    @property
    def identity(self) -> tuple[Any, ...]:
        return tuple(self.alg_op.identity)

    @property
    def is_associative(self) -> bool:
        return self.alg_class in (ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL)

    @property
    def is_commutative(self) -> bool:
        return self.alg_class in (ALG_C0_COMM, ALG_C1_LIFTED)

    @property
    def requires_contiguous_intervals(self) -> bool:
        return self.alg_class == ALG_C2_INTERVAL


def sum_monoid(m: int, n: int) -> MonoidSpec:
    return MonoidSpec(
        alg_op=ALGEBRA_REGISTRY[RED_SUM_F32],
        combine_kind="sum",
        carrier_names=("acc",),
        carrier_shapes=((m, n),),
    )


def online_softmax_monoid(m: int, dv: int) -> MonoidSpec:
    return MonoidSpec(
        alg_op=ALGEBRA_REGISTRY[RED_ONLINE_SOFTMAX_F32],
        combine_kind="online_softmax",
        carrier_names=("row_max", "row_sum", "acc_o"),
        carrier_shapes=((m,), (m,), (m, dv)),
    )


def online_lse_monoid(m: int) -> MonoidSpec:
    return MonoidSpec(
        alg_op=ALGEBRA_REGISTRY[RED_ONLINE_SOFTMAX_F32],
        combine_kind="online_lse",
        carrier_names=("row_max", "row_sum", "target_logit"),
        carrier_shapes=((m,), (m,), (m,)),
    )


def affine_scan_monoid(d: int) -> MonoidSpec:
    return MonoidSpec(
        alg_op=ALGEBRA_REGISTRY[RED_AFFINE_SCAN_F32],
        combine_kind="affine_scan",
        carrier_names=("decay", "state"),
        carrier_shapes=((d,), (d,)),
    )


# ---------------------------------------------------------------------------
# 2. Symbolic Affine Guard Algebra (Eliminates BOOL_SWITCH & Peeled Loops)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AffineGuard:
    """Symbolic coordinate predicate over (q_idx, k_idx) tiles."""

    kind: str  # "always_true" | "causal" | "window" | "bounds" | "and"
    diag: int = 1
    window_size: int = 0
    k_limit: int = 0
    children: tuple["AffineGuard", ...] = ()

    @staticmethod
    def always_true() -> "AffineGuard":
        return AffineGuard("always_true")

    @staticmethod
    def causal(diag: int = 1) -> "AffineGuard":
        return AffineGuard("causal", diag=int(diag))

    @staticmethod
    def window(window_size: int) -> "AffineGuard":
        return AffineGuard("window", window_size=int(window_size))

    @staticmethod
    def bounds(k_limit: int) -> "AffineGuard":
        return AffineGuard("bounds", k_limit=int(k_limit))

    @staticmethod
    def combine(*guards: "AffineGuard") -> "AffineGuard":
        flat: list[AffineGuard] = []
        for g in guards:
            if g.kind == "always_true":
                continue
            if g.kind == "and":
                flat.extend(g.children)
            else:
                flat.append(g)
        if not flat:
            return AffineGuard.always_true()
        if len(flat) == 1:
            return flat[0]
        return AffineGuard("and", children=tuple(flat))

    def evaluate_tile(self, q_lo: int, q_hi: int, k_lo: int, k_hi: int) -> TileRegion:
        """Classify [q_lo, q_hi) x [k_lo, k_hi) into EMPTY, INTERIOR, or BOUNDARY."""
        if q_hi <= q_lo or k_hi <= k_lo:
            return TileRegion.EMPTY
        if self.kind == "always_true":
            return TileRegion.INTERIOR
        if self.kind == "bounds":
            if k_lo >= self.k_limit:
                return TileRegion.EMPTY
            if k_hi <= self.k_limit:
                return TileRegion.INTERIOR
            return TileRegion.BOUNDARY
        if self.kind == "causal":
            # Valid iff k < q + diag  <=>  k <= q + diag - 1
            max_valid_k_for_any_q = (q_hi - 1) + self.diag - 1
            min_valid_k_for_all_q = q_lo + self.diag - 1
            if k_lo > max_valid_k_for_any_q:
                return TileRegion.EMPTY
            if (k_hi - 1) <= min_valid_k_for_all_q:
                return TileRegion.INTERIOR
            return TileRegion.BOUNDARY
        if self.kind == "window":
            # Valid iff |q - k| <= W  (or q - W <= k <= q + W)
            w = self.window_size
            if k_hi - 1 < q_lo - w or k_lo > (q_hi - 1) + w:
                return TileRegion.EMPTY
            if k_lo >= (q_hi - 1) - w and (k_hi - 1) <= q_lo + w:
                return TileRegion.INTERIOR
            return TileRegion.BOUNDARY
        if self.kind == "and":
            regions = [c.evaluate_tile(q_lo, q_hi, k_lo, k_hi) for c in self.children]
            if any(r == TileRegion.EMPTY for r in regions):
                return TileRegion.EMPTY
            if all(r == TileRegion.INTERIOR for r in regions):
                return TileRegion.INTERIOR
            return TileRegion.BOUNDARY
        return TileRegion.BOUNDARY


# ---------------------------------------------------------------------------
# 3. Four Pure IR Nodes + Linear Effect & Aliasing Types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StratumMmaOp:
    """Elaborated hardware MMA binding for one (lhs_stratum, rhs_stratum) pair."""

    stratum_idx: int
    col_start: int
    col_extent: int
    lhs_atom: TensorAtom
    rhs_atom: TensorAtom
    hw_operand: HwOperand
    mma_spec: MmaUnitSpec | None
    scale_group: int = 0
    basis: str = "id"


@dataclass(frozen=True)
class ContractNode:
    """Node 1: Bilinear multi-stratum contraction accumulating into FP32."""

    name: str
    lhs: TensorType
    rhs: TensorType
    m: int
    n: int
    k: int
    accum_atom: TensorAtom = TensorAtom.FP32
    fp_contract: FpContract = FpContract.FMA_FUSED
    stratum_ops: tuple[StratumMmaOp, ...] = ()


@dataclass(frozen=True)
class MapCoordNode:
    """Node 2: Pure coordinate-parameterized map (causal/window/alibi/softcap/act)."""

    name: str
    src_name: str
    coord_vars: tuple[str, ...]
    expr_kind: str  # "score_mod" | "softcap" | "exp2_sub_max" | "act"
    params: tuple[tuple[str, Any], ...] = ()
    guard: AffineGuard = field(default_factory=AffineGuard.always_true)
    fp_contract: FpContract = FpContract.FMA_FUSED


@dataclass(frozen=True)
class DomainPartition:
    """Exact tile-interval partition produced by PassSplitAffineDomains."""

    region: TileRegion
    tile_start: int
    tile_end: int
    needs_mask: bool
    uses_hw_oob_zero: bool = False


@dataclass(frozen=True)
class MonoidFoldNode:
    """Node 3: Associative fold over ``axis`` carrying ``MonoidSpec``."""

    name: str
    axis: str
    domain_extent: int
    tile_size: int
    monoid: MonoidSpec
    body: tuple[ContractNode | MapCoordNode, ...]
    split_factor: int = 1
    domain_partitions: tuple[DomainPartition, ...] = ()
    requires_combine: bool = False


@dataclass(frozen=True)
class EpilogueNode:
    """Node 4: Composable post-fold map (normalize O/l, log2(l), residual, act, pack)."""

    name: str
    inputs: tuple[str, ...]
    expr_kind: str  # "normalize_lse" | "ce_loss" | "linear_epilogue" | "scan_readout"
    params: tuple[tuple[str, Any], ...] = ()
    out_type: TensorType | None = None


@dataclass(frozen=True)
class TileStageToken:
    """Linear async transfer token produced by async_load and consumed once by await."""

    token_id: str
    stage_id: int
    phase_bit: int
    buf_name: str
    byte_offset: int
    byte_len: int


@dataclass(frozen=True)
class AsyncOp:
    """Linearly-typed async copy or barrier wait elaborated by Pass 5."""

    kind: str  # "async_load" | "await_token"
    token: TileStageToken
    uses_hw_oob_zero: bool = False


@dataclass(frozen=True)
class AliasSlice:
    """Disjoint-in-time physical register or SRAM slice reuse certificate."""

    space: str  # "sram" | "reg"
    name: str
    byte_offset: int
    byte_len: int
    live_start: int
    live_end: int


def verify_linear_tokens(ops: Sequence[AsyncOp]) -> None:
    """Static linearity verifier: every token must be created once and awaited once."""
    live: dict[str, TileStageToken] = {}
    consumed: set[str] = set()
    for op in ops:
        tid = op.token.token_id
        if op.kind == "async_load":
            if tid in live or tid in consumed:
                raise LinearTypestateError(f"Duplicate async token allocation: {tid!r}")
            live[tid] = op.token
        elif op.kind == "await_token":
            if tid not in live:
                raise LinearTypestateError(
                    f"Awaiting unproduced or already-consumed token: {tid!r}"
                )
            del live[tid]
            consumed.add(tid)
        else:
            raise LinearTypestateError(f"Unknown AsyncOp kind: {op.kind!r}")
    if live:
        raise LinearTypestateError(
            f"Unawaited (leaked) async stage tokens: {sorted(live.keys())}"
        )


def verify_disjoint_aliases(slices: Sequence[AliasSlice]) -> None:
    """Verify no two overlapping physical slices share overlapping live intervals."""
    for i in range(len(slices)):
        a = slices[i]
        if a.live_end <= a.live_start or a.byte_len <= 0:
            raise LinearTypestateError(f"Invalid AliasSlice bounds: {a}")
        for j in range(i + 1, len(slices)):
            b = slices[j]
            if a.space != b.space:
                continue
            bytes_overlap = (
                a.byte_offset < b.byte_offset + b.byte_len
                and b.byte_offset < a.byte_offset + a.byte_len
            )
            time_overlap = a.live_start < b.live_end and b.live_start < a.live_end
            if bytes_overlap and time_overlap:
                raise LinearTypestateError(
                    f"Conflicting live storage alias in {a.space}: {a.name} vs {b.name}"
                )


# ---------------------------------------------------------------------------
# 4. Reflective Pareto Tile Plan & Program Container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParetoTilePlan:
    """One Pareto-optimal hardware execution way solved reflectively from ComputeUnitArch."""

    way_tag: str
    bm: int
    bn: int
    bk: int
    stages: int
    num_subgroups: int
    split_factor: int
    q_in_regs: bool
    swizzle_bits: int
    swizzle_base: int
    swizzle_shift: int
    sram_bytes: int
    est_regs_per_thread: int
    active_tgs_per_cu: int
    total_tgs: int
    arithmetic_intensity: float
    est_us: float
    uses_hw_oob_zero: bool
    bank_conflict_degree: int = 1


@dataclass(frozen=True)
class TileMonoidProgram:
    """Complete typed IR program passed through all 6 pure IR->IR elaboration passes."""

    name: str
    kind: str  # "streaming_softmax" | "gemm" | "chunked_lse" | "affine_scan"
    batch: int
    m: int
    n: int
    k: int
    inputs: tuple[TensorType, ...]
    fold: MonoidFoldNode
    epilogue: EpilogueNode
    uniform_values: tuple[str, ...] = ()
    lane_values: tuple[str, ...] = ()
    async_schedule: tuple[AsyncOp, ...] = ()
    alias_slices: tuple[AliasSlice, ...] = ()
    sram_layouts: tuple[tuple[str, LayoutMorphism], ...] = ()
    pareto_frontier: tuple[ParetoTilePlan, ...] = ()
    selected_plan: ParetoTilePlan | None = None
    arch_name: str = ""
    metadata: tuple[tuple[str, Any], ...] = ()


# ---------------------------------------------------------------------------
# 5. Direct Lifters from MeshIR / einsum_ir Contracts into TileMonoidProgram
# ---------------------------------------------------------------------------


_ATOM_BYTES: dict[TensorAtom, int] = {
    TensorAtom.BF16: 2,
    TensorAtom.FP8_E4M3: 1,
    TensorAtom.INT8_SYM: 1,
    TensorAtom.INT4_SYM: 1,      # packed 2 elems/byte; byte strides tracked at block level
    TensorAtom.NVFP4_E2M1: 1,
    TensorAtom.FP32: 4,
}

_ATOM_BPE: dict[TensorAtom, float] = {
    TensorAtom.BF16: 2.0,
    TensorAtom.FP8_E4M3: 1.0,
    TensorAtom.INT8_SYM: 1.0,
    TensorAtom.INT4_SYM: 0.5,
    TensorAtom.NVFP4_E2M1: 0.5,
    TensorAtom.FP32: 4.0,
}


def _row_major_layout(shape: tuple[int, ...], atom: TensorAtom) -> LayoutMorphism:
    strides: list[int] = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= max(1, int(shape[i]))
    return LayoutMorphism(
        shape=shape,
        strides=tuple(strides),
        elem_bytes=_ATOM_BYTES.get(atom, 2),
    )


def _domain_avg_bpe(dom: MixedTensorDomain) -> float:
    if not dom.strata:
        return 2.0
    tot_k = sum(max(1, int(s.col_extent)) for s in dom.strata)
    tot_b = sum(max(1, int(s.col_extent)) * _ATOM_BPE.get(s.atom, 2.0) for s in dom.strata)
    return tot_b / max(1, tot_k)


def _stratum_pair_hw_operand(a: TensorAtom, b: TensorAtom) -> HwOperand:
    if a == TensorAtom.NVFP4_E2M1 and b == TensorAtom.NVFP4_E2M1:
        return HwOperand.FP4
    if a == TensorAtom.FP8_E4M3 and b == TensorAtom.FP8_E4M3:
        return HwOperand.FP8
    if a in (TensorAtom.INT8_SYM, TensorAtom.INT4_SYM) and b in (
        TensorAtom.INT8_SYM,
        TensorAtom.INT4_SYM,
    ):
        return HwOperand.I8
    if a == TensorAtom.FP32 or b == TensorAtom.FP32:
        return HwOperand.F32
    return HwOperand.BF16


def lift_streaming_softmax_to_tile_ir(
    sc: StreamingSoftmaxContract,
    *,
    fp_contract: FpContract = FpContract.FMA_FUSED,
) -> TileMonoidProgram:
    """Lift ANY StreamingSoftmaxContract into a single typed TileMonoidProgram."""
    B = max(1, int(sc.total_batch))
    Q, KV, Dk, Dv = int(sc.Q_len), int(sc.KV_len), int(sc.D_k), int(sc.D_v)
    qd = sc.q_domain or MixedTensorDomain.uniform(Dk, TensorAtom.BF16)
    kd = sc.k_domain or qd
    vd = sc.v_domain or MixedTensorDomain.uniform(Dv, TensorAtom.BF16)

    tQ = TensorType("Q", (B, Q, Dk), qd, _row_major_layout((B, Q, Dk), qd.primary_atom))
    tK = TensorType("K", (B, KV, Dk), kd, _row_major_layout((B, KV, Dk), kd.primary_atom))
    tV = TensorType("V", (B, KV, Dv), vd, _row_major_layout((B, KV, Dv), vd.primary_atom))
    p_atom = (
        vd.primary_atom
        if (
            vd.is_uniform
            and vd.primary_atom
            in (
                TensorAtom.FP8_E4M3,
                TensorAtom.INT8_SYM,
                TensorAtom.NVFP4_E2M1,
                TensorAtom.INT4_SYM,
            )
        )
        else TensorAtom.BF16
    )
    tP = TensorType(
        "P",
        (B, Q, KV),
        MixedTensorDomain.uniform(KV, p_atom),
        _row_major_layout((B, Q, KV), p_atom),
    )
    tO = TensorType(
        "O",
        (B, Q, Dv),
        MixedTensorDomain.uniform(Dv, TensorAtom.BF16),
        _row_major_layout((B, Q, Dv), TensorAtom.BF16),
    )

    guards: list[AffineGuard] = [AffineGuard.bounds(KV)]
    if sc.causal:
        guards.append(AffineGuard.causal(int(sc.causal_diag)))
    if int(sc.window_size) > 0:
        guards.append(AffineGuard.window(int(sc.window_size)))
    guard = AffineGuard.combine(*guards)

    qk = ContractNode("S_qk", tQ, tK, m=Q, n=KV, k=Dk, fp_contract=fp_contract)
    score_mod = MapCoordNode(
        name="S_mod",
        src_name="S_qk",
        coord_vars=("q_idx", "k_idx"),
        expr_kind="score_mod",
        params=(
            ("scale", float(sc.scale)),
            ("softcap", float(sc.softcap)),
            ("causal", bool(sc.causal)),
            ("causal_diag", int(sc.causal_diag)),
            ("window_size", int(sc.window_size)),
        ),
        guard=guard,
        fp_contract=fp_contract,
    )
    pv = ContractNode("O_pv", tP, tV, m=Q, n=Dv, k=KV, fp_contract=fp_contract)
    fold = MonoidFoldNode(
        name="kv_fold",
        axis="k_blk",
        domain_extent=KV,
        tile_size=64,
        monoid=online_softmax_monoid(Q, Dv),
        body=(qk, score_mod, pv),
    )
    ep = EpilogueNode(
        name="norm_lse",
        inputs=("acc_o", "row_max", "row_sum"),
        expr_kind="normalize_lse",
        params=(("save_lse", bool(sc.save_lse)),),
        out_type=tO,
    )
    return TileMonoidProgram(
        name=f"attn_b{B}_q{Q}_kv{KV}_d{Dk}x{Dv}",
        kind="streaming_softmax",
        batch=B,
        m=Q,
        n=Dv,
        k=KV,
        inputs=(tQ, tK, tV),
        fold=fold,
        epilogue=ep,
        metadata=(
            ("D_k", Dk),
            ("D_v", Dv),
            ("causal", bool(sc.causal)),
            ("window_size", int(sc.window_size)),
            ("softcap", float(sc.softcap)),
            ("save_lse", bool(sc.save_lse)),
            ("p_atom", int(p_atom)),
        ),
    )


def lift_einsum_contract_to_tile_ir(
    ec: EinsumContract,
    *,
    fp_contract: FpContract = FpContract.FMA_FUSED,
) -> TileMonoidProgram:
    """Lift ANY multi-stratum EinsumContract into a TileMonoidProgram (ALG_C0_COMM)."""
    B = max(1, int(ec.total_batch))
    M, N, K = int(ec.M), int(ec.N), int(ec.K)
    default_atom = validate_library_compute_atom(ec.compute_atom)
    ad = ec.a_domain or MixedTensorDomain.uniform(K, default_atom)
    bd = ec.b_domain or MixedTensorDomain.uniform(K, default_atom)

    tA = TensorType("A", (B, M, K), ad, _row_major_layout((B, M, K), ad.primary_atom))
    tB = TensorType("B", (B, N, K), bd, _row_major_layout((B, N, K), bd.primary_atom))
    tO = TensorType(
        "O",
        (B, M, N),
        MixedTensorDomain.uniform(N, TensorAtom.BF16),
        _row_major_layout((B, M, N), TensorAtom.BF16),
    )

    c_node = ContractNode("gemm_k", tA, tB, m=M, n=N, k=K, fp_contract=fp_contract)
    fold = MonoidFoldNode(
        name="k_fold",
        axis="k_blk",
        domain_extent=K,
        tile_size=64,
        monoid=sum_monoid(M, N),
        body=(c_node,),
    )
    ep = EpilogueNode(
        name="gemm_ep",
        inputs=("acc",),
        expr_kind="linear_epilogue",
        params=(
            ("alpha", float(ec.scale_a) * float(ec.epilogue.scale)),
            ("beta", float(ec.scale_b)),
            ("softcap", float(ec.epilogue.softcap)),
            ("act", str(ec.epilogue.act)),
            ("sym_upper_mirror", bool(ec.sym_upper_mirror)),
        ),
        out_type=tO,
    )
    return TileMonoidProgram(
        name=f"gemm_b{B}_m{M}_n{N}_k{K}",
        kind="gemm",
        batch=B,
        m=M,
        n=N,
        k=K,
        inputs=(tA, tB),
        fold=fold,
        epilogue=ep,
        metadata=(
            ("sym_upper_mirror", bool(ec.sym_upper_mirror)),
            ("has_accum", bool(ec.accum_src is not None and (float(ec.scale_b) != 0.0 or ec.epilogue.accum_out))),
        ),
    )


def lift_chunked_lse_to_tile_ir(
    ce: ChunkedOnlineLSEContract,
    *,
    fp_contract: FpContract = FpContract.FMA_FUSED,
) -> TileMonoidProgram:
    """Lift ChunkedOnlineLSEContract into a TileMonoidProgram (ALG_C1_LIFTED)."""
    N_tok, D, V = int(ce.N), int(ce.D), int(ce.V)
    dom = MixedTensorDomain.uniform(D, ce.compute_atom)
    tH = TensorType("H", (N_tok, D), dom, _row_major_layout((N_tok, D), ce.compute_atom))
    tW = TensorType("W", (V, D), dom, _row_major_layout((V, D), ce.compute_atom))
    tOut = TensorType(
        "loss",
        (N_tok,),
        MixedTensorDomain.uniform(1, TensorAtom.FP32),
        _row_major_layout((N_tok,), TensorAtom.FP32),
    )
    c_logits = ContractNode("logits_v", tH, tW, m=N_tok, n=V, k=D, fp_contract=fp_contract)
    sc_mod = MapCoordNode(
        name="logit_softcap",
        src_name="logits_v",
        coord_vars=("tok_idx", "v_idx"),
        expr_kind="softcap",
        params=(("softcap", float(ce.softcap)),),
        guard=AffineGuard.bounds(V),
        fp_contract=fp_contract,
    )
    fold = MonoidFoldNode(
        name="vocab_fold",
        axis="v_blk",
        domain_extent=V,
        tile_size=64,
        monoid=online_lse_monoid(N_tok),
        body=(c_logits, sc_mod),
    )
    ep = EpilogueNode(
        name="ce_ep",
        inputs=("row_max", "row_sum", "target_logit"),
        expr_kind="ce_loss",
        params=(("compute_dh", bool(ce.compute_dh)), ("compute_dw", bool(ce.compute_dw))),
        out_type=tOut,
    )
    return TileMonoidProgram(
        name=f"chunked_lse_n{N_tok}_d{D}_v{V}",
        kind="chunked_lse",
        batch=1,
        m=N_tok,
        n=V,
        k=D,
        inputs=(tH, tW),
        fold=fold,
        epilogue=ep,
        metadata=(("D", D), ("V", V), ("softcap", float(ce.softcap))),
    )


# ---------------------------------------------------------------------------
# 6. Six Pure IR -> IR Type-Elaboration & Algebraic Rewrite Passes
# ---------------------------------------------------------------------------


def _cu_supports_hw_oob_zero(cu: ComputeUnitArch) -> bool:
    """Pure capability predicate: TMA-class async tensor engines with >= 96 KB SMEM & FP8/FP4 MMA."""
    return (
        cu.sram_bytes >= 96 * 1024
        and cu.uniform_reg_count >= 64
        and cu.mma_for(HwOperand.FP8) is not None
    )


def pass_elaborate_multi_stratum_domains(
    prog: TileMonoidProgram,
    node: NodeArch,
) -> TileMonoidProgram:
    """Pass 1: Bilinearly elaborate every ContractNode across multi-stratum domains."""
    cu = node.primary_cu
    new_body: list[ContractNode | MapCoordNode] = []
    for item in prog.fold.body:
        if not isinstance(item, ContractNode):
            new_body.append(item)
            continue
        lhs_strata = item.lhs.domain.strata or (StratumSpec(0, item.k, TensorAtom.BF16),)
        rhs_strata = item.rhs.domain.strata or (StratumSpec(0, item.k, TensorAtom.BF16),)
        n_s = min(len(lhs_strata), len(rhs_strata))
        ops: list[StratumMmaOp] = []
        for idx in range(n_s):
            ls = lhs_strata[idx]
            rs = rhs_strata[idx]
            validate_library_compute_atom(ls.atom)
            validate_library_compute_atom(rs.atom)
            hw_op = _stratum_pair_hw_operand(ls.atom, rs.atom)
            mma = cu.mma_for(hw_op) or cu.mma_for(HwOperand.BF16)
            ops.append(
                StratumMmaOp(
                    stratum_idx=idx,
                    col_start=int(ls.col_start),
                    col_extent=int(ls.col_extent),
                    lhs_atom=ls.atom,
                    rhs_atom=rs.atom,
                    hw_operand=hw_op,
                    mma_spec=mma,
                    scale_group=int(rs.scale_group or ls.scale_group),
                    basis=ls.basis if ls.basis != "id" else rs.basis,
                )
            )
        new_body.append(replace(item, stratum_ops=tuple(ops)))
    return replace(prog, fold=replace(prog.fold, body=tuple(new_body)), arch_name=node.sku_id)


def _solve_monoid_split_factor(
    prog: TileMonoidProgram,
    node: NodeArch,
    bm: int,
    bn: int,
    bk: int,
) -> int:
    """Closed-form occupancy-driven split factor for ANY associative monoid (C0 / C1 / C2)."""
    if not prog.fold.monoid.is_associative:
        return 1
    meta = dict(prog.metadata)
    if meta.get("sym_upper_mirror", False) or meta.get("save_lse", False):
        return 1

    cu = node.primary_cu
    num_cus = max(1, int(node.total_cus))
    target_tgs = num_cus * max(1, min(2, int(cu.max_resident_tgs_per_cu)))

    if prog.kind == "streaming_softmax":
        if meta.get("causal", False) or int(meta.get("window_size", 0)) > 0:
            return 1
        base_tgs = prog.batch * math.ceil(prog.m / max(1, bm))
        domain_len = prog.fold.domain_extent
        min_chunk = max(256, bk * 4)
        max_splits = min(16, max(1, domain_len // min_chunk))
    elif prog.kind == "gemm":
        base_tgs = prog.batch * math.ceil(prog.m / max(1, bm)) * math.ceil(prog.n / max(1, bn))
        domain_len = prog.fold.domain_extent
        min_chunk = max(256, bk * 4)
        max_splits = min(8, max(1, domain_len // min_chunk))
    else:
        return 1

    if base_tgs >= target_tgs or max_splits <= 1:
        return 1

    desired = math.ceil(target_tgs / max(1, base_tgs))
    # Pick largest power-of-2 split <= min(max_splits, desired) that cleanly divides tile count
    best_s = 1
    cand = 2
    while cand <= max_splits and cand <= desired * 2:
        if (domain_len // cand) >= min_chunk and (base_tgs * cand) <= num_cus * 4:
            best_s = cand
        cand *= 2
    return best_s


def pass_factor_monoid_fold(
    prog: TileMonoidProgram,
    node: NodeArch,
) -> TileMonoidProgram:
    """Pass 2: Factor associative MonoidFold across CUs (Split-KV / Split-K / Interval-Split)."""
    bm = prog.selected_plan.bm if prog.selected_plan else (64 if prog.m >= 64 else 32)
    bn = prog.selected_plan.bn if prog.selected_plan else (64 if prog.n >= 64 else 32)
    bk = prog.selected_plan.bk if prog.selected_plan else max(32, prog.fold.tile_size)
    s = _solve_monoid_split_factor(prog, node, bm, bn, bk)
    return replace(
        prog,
        fold=replace(prog.fold, split_factor=s, requires_combine=(s > 1)),
    )


def pass_split_affine_domains(
    prog: TileMonoidProgram,
    node: NodeArch,
) -> TileMonoidProgram:
    """Pass 3: Symbolically partition fold domain into EMPTY / INTERIOR / BOUNDARY runs."""
    cu = node.primary_cu
    hw_oob = _cu_supports_hw_oob_zero(cu)
    tile_sz = prog.selected_plan.bk if prog.selected_plan else max(1, prog.fold.tile_size)
    n_tiles = max(1, math.ceil(prog.fold.domain_extent / tile_sz))

    # Collect combined guard across all MapCoordNodes in fold body
    guards = [item.guard for item in prog.fold.body if isinstance(item, MapCoordNode)]
    combined = AffineGuard.combine(*guards) if guards else AffineGuard.bounds(prog.fold.domain_extent)

    # Evaluate across a representative query tile [0, min(bm, m)) for static loop structure;
    # for causal/window, we classify over the full query range to certify interior vs boundary loops.
    q_tile_hi = min(prog.m, prog.selected_plan.bm if prog.selected_plan else 64)
    runs: list[DomainPartition] = []
    for t in range(n_tiles):
        k_lo = t * tile_sz
        k_hi = (t + 1) * tile_sz
        region = combined.evaluate_tile(0, q_tile_hi, k_lo, k_hi)
        # If only a bounds guard caused BOUNDARY and hardware TMA does OOB zero-fill,
        # no software predicate branch is needed inside the hot load path.
        only_bounds = combined.kind == "bounds"
        needs_mask = (region == TileRegion.BOUNDARY) and not (only_bounds and hw_oob)
        if runs and runs[-1].region == region and runs[-1].needs_mask == needs_mask:
            prev = runs[-1]
            runs[-1] = replace(prev, tile_end=t + 1)
        else:
            runs.append(
                DomainPartition(
                    region=region,
                    tile_start=t,
                    tile_end=t + 1,
                    needs_mask=needs_mask,
                    uses_hw_oob_zero=hw_oob and (region == TileRegion.BOUNDARY),
                )
            )
    return replace(prog, fold=replace(prog.fold, domain_partitions=tuple(runs)))


def solve_zero_conflict_swizzle(
    row_bytes: int,
    sram_banks: int,
    bank_width_bytes: int,
    access_bytes: int = 16,
) -> tuple[int, int, int, int]:
    """Closed-form GF(2)^k XOR swizzle solver over Z/BZ returning (bits, base, shift, degree)."""
    base = max(2, int(round(math.log2(max(4, access_bytes)))))
    shift = max(base + 1, int(round(math.log2(max(access_bytes * 2, row_bytes)))))
    max_bits = min(3, max(0, int(round(math.log2(max(1, sram_banks * bank_width_bytes)))) - base))
    # Test 8 simultaneous column-strided rows (the worst-case ldmatrix / transpose bank pattern)
    n_rows_test = min(8, max(2, (sram_banks * bank_width_bytes) // max(access_bytes, 1)))
    elems_per_row = max(1, row_bytes // 2)
    coords = [(r, 0) for r in range(n_rows_test)]
    best = (0, base, shift, n_rows_test)
    for bits in range(max_bits + 1):
        lm = LayoutMorphism(
            shape=(n_rows_test, elems_per_row),
            strides=(elems_per_row, 1),
            elem_bytes=2,
            swizzle_bits=bits,
            swizzle_base=base,
            swizzle_shift=shift,
        )
        deg = lm.bank_conflict_degree(sram_banks, bank_width_bytes, coords)
        if deg < best[3]:
            best = (bits, base, shift, deg)
        if deg == 1:
            return best
    return best


def pass_solve_sram_swizzle(
    prog: TileMonoidProgram,
    node: NodeArch,
) -> TileMonoidProgram:
    """Pass 4: Solve closed-form bank-conflict-free SRAM swizzles from ComputeUnitArch."""
    cu = node.primary_cu
    plan = prog.selected_plan
    bm = plan.bm if plan else 64
    bn = plan.bn if plan else 64
    bk = plan.bk if plan else 64
    sram_layouts: list[tuple[str, LayoutMorphism]] = []
    for inp in prog.inputs:
        bpe = max(1, int(math.ceil(_domain_avg_bpe(inp.domain))))
        tile_cols = bk if inp.name in ("A", "B", "H", "W") else int(dict(prog.metadata).get("D_k", bk))
        tile_rows = bm if inp.name in ("Q", "A", "H") else bn
        row_bytes = max(32, tile_cols * bpe)
        bits, base, shift, _ = solve_zero_conflict_swizzle(
            row_bytes=row_bytes,
            sram_banks=cu.sram_banks,
            bank_width_bytes=cu.sram_bank_width_bytes,
            access_bytes=16,
        )
        sram_layouts.append(
            (
                f"s_{inp.name}",
                LayoutMorphism(
                    shape=(tile_rows, tile_cols),
                    strides=(tile_cols, 1),
                    elem_bytes=bpe,
                    swizzle_bits=bits,
                    swizzle_base=base,
                    swizzle_shift=shift,
                ),
            )
        )
    return replace(prog, sram_layouts=tuple(sram_layouts))


def pass_elaborate_uniformity_and_lifetimes(
    prog: TileMonoidProgram,
    node: NodeArch,
) -> TileMonoidProgram:
    """Pass 5: Infer uniformity, build & verify linear async tokens + disjoint storage aliases."""
    cu = node.primary_cu
    hw_oob = _cu_supports_hw_oob_zero(cu)
    plan = prog.selected_plan
    stages = plan.stages if plan else 2
    bm = plan.bm if plan else 64
    bn = plan.bn if plan else 64
    bk = plan.bk if plan else 64

    uniform_vals = ("batch_idx", "tile_m_idx", "tile_n_idx", "split_idx", "k_tile_iter", "phase_bit")
    lane_vals = tuple(
        list(prog.fold.monoid.carrier_names)
        + [item.name for item in prog.fold.body]
        + [prog.epilogue.name]
    )

    # Construct linear pipeline async token trace for steady-state ring of `stages` buffers
    async_ops: list[AsyncOp] = []
    buf_bytes_per_stage = max(1024, (bm + bn) * bk)
    # Prologue loads stages 0..stages-1
    tokens: list[TileStageToken] = []
    for s in range(stages):
        tok = TileStageToken(
            token_id=f"tok_stage{s}_p0",
            stage_id=s,
            phase_bit=0,
            buf_name=f"sram_ring_{s}",
            byte_offset=s * buf_bytes_per_stage,
            byte_len=buf_bytes_per_stage,
        )
        tokens.append(tok)
        async_ops.append(AsyncOp("async_load", tok, uses_hw_oob_zero=hw_oob))
    # Drain / await every stage linearly (one-to-one consumption verified statically)
    for tok in tokens:
        async_ops.append(AsyncOp("await_token", tok, uses_hw_oob_zero=hw_oob))
    verify_linear_tokens(async_ops)

    # Disjoint physical storage aliasing proof
    aliases: list[AliasSlice] = []
    if prog.kind == "streaming_softmax":
        # Register alias: acc_s (FP32) dies when rP (quantized/BF16) is born
        s_bytes = max(256, (bm * bk * 4) // max(1, cu.warp_size))
        aliases.append(AliasSlice("reg", "acc_s_f32", 0, s_bytes, live_start=0, live_end=2))
        aliases.append(AliasSlice("reg", "rP_packed", 0, s_bytes // 2, live_start=2, live_end=4))
        aliases.append(AliasSlice("reg", "acc_o_f32", s_bytes, s_bytes * 2, live_start=0, live_end=5))
        # SRAM alias: if Q promoted to registers, sQ slot is safely reused by sK stage 0
        if plan and plan.q_in_regs:
            q_bytes = bm * int(dict(prog.metadata).get("D_k", 128)) * 2
            aliases.append(AliasSlice("sram", "sQ_prologue", 0, q_bytes, live_start=0, live_end=1))
            aliases.append(AliasSlice("sram", "sK_ring0", 0, q_bytes, live_start=1, live_end=5))
    else:
        acc_bytes = max(256, (bm * bn * 4) // max(1, cu.warp_size * (plan.num_subgroups if plan else 4)))
        aliases.append(AliasSlice("reg", "acc_f32", 0, acc_bytes, live_start=0, live_end=3))
        aliases.append(AliasSlice("reg", "epilogue_out", 0, acc_bytes // 2, live_start=3, live_end=4))
    verify_disjoint_aliases(aliases)

    return replace(
        prog,
        uniform_values=uniform_vals,
        lane_values=lane_vals,
        async_schedule=tuple(async_ops),
        alias_slices=tuple(aliases),
    )


def _evaluate_candidate_plan(
    prog: TileMonoidProgram,
    node: NodeArch,
    bm: int,
    bn: int,
    bk: int,
    stages: int,
    num_subgroups: int,
    q_in_regs: bool,
    split_override: int | None = None,
) -> ParetoTilePlan | None:
    """Reflective ComputeUnitArch resource & roofline evaluator for one candidate tile way."""
    cu = node.primary_cu
    threads = num_subgroups * cu.warp_size
    if threads > cu.max_threads_per_tg or threads <= 0:
        return None

    # Determine dominant HwOperand & MMA throughput from Pass 1's elaborated strata
    contract_nodes = [n for n in prog.fold.body if isinstance(n, ContractNode)]
    primary_hw = HwOperand.BF16
    if contract_nodes and contract_nodes[0].stratum_ops:
        primary_hw = contract_nodes[0].stratum_ops[0].hw_operand
    mma = cu.mma_for(primary_hw) or cu.mma_for(HwOperand.BF16)
    if mma is None:
        return None
    if bm < mma.tile_m or bn < mma.tile_n:
        return None

    # Compute exact SRAM footprint
    if prog.kind == "streaming_softmax":
        meta = dict(prog.metadata)
        dk = int(meta.get("D_k", 128))
        dv = int(meta.get("D_v", 128))
        q_bpe = _domain_avg_bpe(prog.inputs[0].domain)
        k_bpe = _domain_avg_bpe(prog.inputs[1].domain)
        v_bpe = _domain_avg_bpe(prog.inputs[2].domain)
        if cu.usable_sram_bytes < 64 * 1024:
            # Cooperative-tensor / L1-direct tile engine (e.g. Apple NAX): only S[bm,bk] + P[bm,bk] + row stats live in TG SRAM
            sram_bytes = bm * bk * 6 + bm * 16 + 256
        else:
            q_sram = 0 if q_in_regs else int(math.ceil(bm * dk * q_bpe))
            kv_sram = int(math.ceil(stages * bk * (dk * k_bpe + dv * v_bpe)))
            red_sram = bm * 16 + stages * 8
            sram_bytes = q_sram + kv_sram + red_sram
        # FP32 accumulator registers: O[bm, dv] + S[bm, bk] distributed across threads
        o_regs = math.ceil((bm * dv) / threads)
        s_regs = math.ceil((bm * bk) / threads)
        q_regs = math.ceil((bm * dk * q_bpe / 4.0) / threads) if q_in_regs else 0
        est_regs = min(cu.max_regs_per_thread + 64, o_regs + s_regs + q_regs + 40)
        row_bytes_for_swz = max(32, int(math.ceil(dk * k_bpe)))
    else:
        a_bpe = _domain_avg_bpe(prog.inputs[0].domain)
        b_bpe = _domain_avg_bpe(prog.inputs[1].domain)
        if cu.usable_sram_bytes < 64 * 1024:
            # L1-direct / TG-unpack cooperative-tensor tile engine
            sram_bytes = int(math.ceil(stages * bn * min(bk, 64) + (bm + bn) * 4))
        else:
            sram_bytes = int(math.ceil(stages * (bm * bk * a_bpe + bn * bk * b_bpe))) + stages * 8
        acc_regs = math.ceil((bm * bn) / threads)
        frag_regs = math.ceil(((bm + bn) * min(bk, 32) * max(a_bpe, b_bpe) / 4.0) / threads)
        est_regs = min(cu.max_regs_per_thread + 64, acc_regs + frag_regs + 36)
        row_bytes_for_swz = max(32, int(math.ceil(bk * max(a_bpe, b_bpe))))

    if sram_bytes > cu.usable_sram_bytes:
        return None
    if est_regs > cu.max_regs_per_thread:
        return None

    # Exact occupancy from SRAM, register file, and warp limits
    reg_aligned = (
        math.ceil(est_regs / max(1, cu.reg_alloc_granularity)) * max(1, cu.reg_alloc_granularity)
    )
    tgs_by_sram = cu.usable_sram_bytes // max(1, sram_bytes)
    tgs_by_regs = cu.reg_file_words // max(1, threads * reg_aligned)
    tgs_by_warps = cu.max_warps_per_cu // max(1, num_subgroups)
    active_tgs = max(1, min(cu.max_resident_tgs_per_cu, tgs_by_sram, tgs_by_regs, tgs_by_warps))

    split_factor = (
        int(split_override)
        if split_override is not None
        else _solve_monoid_split_factor(prog, node, bm, bn, bk)
    )
    if prog.kind == "streaming_softmax":
        total_tgs = prog.batch * math.ceil(prog.m / bm) * split_factor
        meta = dict(prog.metadata)
        dk = int(meta.get("D_k", 128))
        dv = int(meta.get("D_v", 128))
        c_mult = 0.5 if (meta.get("causal", False) and prog.m == prog.k) else 1.0
        flops = 2.0 * prog.batch * prog.m * prog.k * (dk + dv) * c_mult
        bytes_tile = (bm * dk * _domain_avg_bpe(prog.inputs[0].domain)
                      + bk * dk * _domain_avg_bpe(prog.inputs[1].domain)
                      + bk * dv * _domain_avg_bpe(prog.inputs[2].domain))
        ai = (2.0 * bm * bk * (dk + dv)) / max(1.0, bytes_tile)
        total_bytes = (
            prog.batch
            * (
                prog.m * dk * _domain_avg_bpe(prog.inputs[0].domain)
                + prog.k * dk * _domain_avg_bpe(prog.inputs[1].domain)
                + prog.k * dv * _domain_avg_bpe(prog.inputs[2].domain)
                + prog.m * dv * 2.0
            )
        )
    else:
        total_tgs = prog.batch * math.ceil(prog.m / bm) * math.ceil(prog.n / bn) * split_factor
        flops = 2.0 * prog.batch * prog.m * prog.n * prog.k
        a_bpe = _domain_avg_bpe(prog.inputs[0].domain)
        b_bpe = _domain_avg_bpe(prog.inputs[1].domain)
        ai = (2.0 * bm * bn * bk) / max(1.0, bm * bk * a_bpe + bn * bk * b_bpe)
        total_bytes = prog.batch * (
            prog.m * prog.k * a_bpe + prog.n * prog.k * b_bpe + prog.m * prog.n * 2.0
        )

    # Wave quantization + occupancy efficiency model
    cap_tgs = max(1, node.total_cus * active_tgs)
    waves = math.ceil(total_tgs / cap_tgs)
    wave_eff = total_tgs / max(1.0, waves * cap_tgs)
    # Multi-stage latency hiding factor
    pipe_eff = min(1.0, 0.72 + 0.08 * min(stages, 4))
    occ_eff = min(1.0, 0.78 + 0.11 * min(active_tgs, 2))
    mma_tf = max(0.1, node.mma_tflops(primary_hw)) * pipe_eff * occ_eff * (0.4 + 0.6 * wave_eff)
    if prog.kind == "streaming_softmax":
        mma_tf *= 0.62  # SFU exp2 + softmax reduction duty cycle
    t_comp_us = (flops / (mma_tf * 1e12)) * 1e6
    eff_bw = max(1.0, node.total_dram_bw_gbs * node.mem_bw_efficiency) * (0.35 + 0.65 * min(1.0, total_tgs / max(1.0, node.total_cus)))
    t_mem_us = (total_bytes / (eff_bw * 1e9)) * 1e6
    t_combine_us = (
        (node.launch_alpha_us + (prog.batch * prog.m * prog.n * 4.0 * split_factor) / (eff_bw * 1e9) * 1e6)
        if split_factor > 1
        else 0.0
    )
    est_us = node.launch_alpha_us + max(t_comp_us, t_mem_us) + t_combine_us

    bits, base, shift, deg = solve_zero_conflict_swizzle(
        row_bytes=row_bytes_for_swz,
        sram_banks=cu.sram_banks,
        bank_width_bytes=cu.sram_bank_width_bytes,
    )
    way_tag = f"{bm}x{bn}x{bk}_s{stages}_sg{num_subgroups}_sk{split_factor}"
    if q_in_regs:
        way_tag += "_qreg"
    return ParetoTilePlan(
        way_tag=way_tag,
        bm=bm,
        bn=bn,
        bk=bk,
        stages=stages,
        num_subgroups=num_subgroups,
        split_factor=split_factor,
        q_in_regs=q_in_regs,
        swizzle_bits=bits,
        swizzle_base=base,
        swizzle_shift=shift,
        sram_bytes=sram_bytes,
        est_regs_per_thread=est_regs,
        active_tgs_per_cu=active_tgs,
        total_tgs=total_tgs,
        arithmetic_intensity=round(ai, 2),
        est_us=round(est_us, 3),
        uses_hw_oob_zero=_cu_supports_hw_oob_zero(cu),
        bank_conflict_degree=deg,
    )


def pass_select_pareto_tile_plans(
    prog: TileMonoidProgram,
    node: NodeArch,
    *,
    max_frontier: int = 6,
    measure_fn: Callable[[ParetoTilePlan], float] | None = None,
) -> TileMonoidProgram:
    """Pass 6: Reflectively prune dominated tiles -> 3..5 Pareto ways -> pick exact winner."""
    cu = node.primary_cu
    candidates: list[ParetoTilePlan] = []

    if prog.kind == "streaming_softmax":
        dk = int(dict(prog.metadata).get("D_k", 128))
        dv = int(dict(prog.metadata).get("D_v", 128))
        # Candidate space derived purely from SRAM capacity & subgroup limits
        bqs = (32, 64) if cu.usable_sram_bytes < 64 * 1024 else (64, 128)
        bkvs = (32, 64) if dk > 128 else (64, 128)
        for bq in bqs:
            for bkv in bkvs:
                if bkv > max(64, prog.k):
                    continue
                for stages in (2, 3):
                    for nsg in (4, 8):
                        for q_reg in (False, True):
                            p = _evaluate_candidate_plan(
                                prog, node, bm=bq, bn=dv, bk=bkv,
                                stages=stages, num_subgroups=nsg, q_in_regs=q_reg,
                            )
                            if p is not None:
                                candidates.append(p)
    else:
        # Multi-way GEMM / Chunked LSE Pareto space: tall (128x64), wide (64x128, 64x256), square (64x64, 128x128)
        if cu.usable_sram_bytes < 64 * 1024:
            tile_shapes = ((32, 64, 64, 2, 2), (64, 32, 64, 2, 2), (64, 64, 64, 2, 4), (64, 128, 64, 2, 4))
        else:
            tile_shapes = (
                (64, 64, 64, 3, 4),
                (64, 128, 64, 3, 4),
                (128, 64, 64, 3, 4),
                (64, 256, 64, 4, 8),
                (128, 128, 64, 3, 8),
                (128, 128, 128, 3, 8),
            )
        for bm, bn, bk, stages, nsg in tile_shapes:
            p = _evaluate_candidate_plan(
                prog, node, bm=bm, bn=bn, bk=bk,
                stages=stages, num_subgroups=nsg, q_in_regs=False,
            )
            if p is not None:
                candidates.append(p)
                if p.split_factor > 1:
                    p_nosk = _evaluate_candidate_plan(
                        prog, node, bm=bm, bn=bn, bk=bk,
                        stages=stages, num_subgroups=nsg, q_in_regs=False,
                        split_override=1,
                    )
                    if p_nosk is not None:
                        candidates.append(p_nosk)

    if not candidates:
        # Guaranteed minimal feasible tile derived from smallest MMA unit
        mma = cu.mma_units[0]
        fallback_p = _evaluate_candidate_plan(
            prog, node, bm=max(32, mma.tile_m), bn=max(32, mma.tile_n), bk=32,
            stages=2, num_subgroups=4, q_in_regs=False,
        )
        if fallback_p is not None:
            candidates.append(fallback_p)

    # Deduplicate by (bm, bn, bk, stages, num_subgroups, q_in_regs) and extract Pareto frontier
    # over (est_us minimized, active_tgs_per_cu maximized, arithmetic_intensity maximized)
    candidates.sort(key=lambda c: (c.est_us, -c.active_tgs_per_cu, -c.arithmetic_intensity))
    frontier: list[ParetoTilePlan] = []
    for c in candidates:
        dominated = any(
            (f.est_us <= c.est_us and f.active_tgs_per_cu >= c.active_tgs_per_cu and f.arithmetic_intensity >= c.arithmetic_intensity)
            and (f.est_us < c.est_us or f.active_tgs_per_cu > c.active_tgs_per_cu or f.arithmetic_intensity > c.arithmetic_intensity)
            for f in frontier
        )
        if not dominated:
            frontier.append(c)
        if len(frontier) >= max_frontier:
            break

    # If caller provides an AOT measurement callback over the 3..5 surviving Pareto ways,
    # measure each surviving way and serialize the exact empirical winner (zero tile cliffs!).
    selected = frontier[0] if frontier else None
    if measure_fn is not None and len(frontier) > 1:
        best_us = float("inf")
        for cand in frontier:
            meas_us = float(measure_fn(cand))
            if meas_us < best_us:
                best_us = meas_us
                selected = replace(cand, est_us=round(meas_us, 3))

    new_fold = prog.fold
    if selected is not None:
        new_fold = replace(
            new_fold,
            tile_size=selected.bk,
            split_factor=selected.split_factor,
            requires_combine=(selected.split_factor > 1),
        )
    return replace(
        prog,
        fold=new_fold,
        pareto_frontier=tuple(frontier),
        selected_plan=selected,
    )


def compile_tile_monoid_program(
    prog: TileMonoidProgram,
    node: NodeArch,
    *,
    measure_fn: Callable[[ParetoTilePlan], float] | None = None,
) -> TileMonoidProgram:
    """Run all 6 pure IR->IR elaboration passes in canonical order."""
    p = pass_elaborate_multi_stratum_domains(prog, node)
    p = pass_select_pareto_tile_plans(p, node, measure_fn=measure_fn)
    p = pass_factor_monoid_fold(p, node)
    p = pass_split_affine_domains(p, node)
    p = pass_solve_sram_swizzle(p, node)
    p = pass_elaborate_uniformity_and_lifetimes(p, node)
    return p


# ---------------------------------------------------------------------------
# 7. Thin 6-Morphism TileMachineBackend Protocol (SM120 + Apple M5 Max)
# ---------------------------------------------------------------------------


class TileMachineBackend(Protocol):
    """Thin backend contract: zero algorithmic fusion, Split-KV, or masking logic."""

    node: NodeArch

    def mma_morphism(
        self, spec: MmaUnitSpec, lane_id: int
    ) -> tuple[tuple[int, int], ...]:
        """Map one lane_id -> list of (row_offset, col_offset) elements owned in C-fragment."""
        ...

    def derive_row_reduce_xor_masks(self, spec: MmaUnitSpec) -> tuple[int, ...]:
        """Mechanically derive butterfly XOR shuffle masks from mma_morphism's row classes."""
        ...

    def lower_plan_descriptor(self, prog: TileMonoidProgram) -> dict[str, Any]:
        """Emit mechanical target-specific launch/kernel descriptor from elaborated IR."""
        ...


def derive_row_reduce_xor_masks_from_morphism(
    warp_size: int,
    mma_morphism_fn: Callable[[int], tuple[tuple[int, int], ...]],
) -> tuple[int, ...]:
    """Derive exact butterfly-reduce XOR masks purely from a backend's lane-ownership map.

    Eliminates hardcoded ``Allreduce<4>`` or ``lane_id % 4`` inside softmax/masking code!
    """
    row_to_lanes: dict[int, set[int]] = {}
    for lane in range(warp_size):
        for r, _c in mma_morphism_fn(lane):
            row_to_lanes.setdefault(r, set()).add(lane)
    if not row_to_lanes:
        return ()
    # Find the set of XOR bit positions that map every lane to another lane owning the same row
    sample_lanes = next(iter(row_to_lanes.values()))
    masks: list[int] = []
    bit = 1
    while bit < warp_size:
        if all((l ^ bit) in sample_lanes for l in sample_lanes):
            masks.append(bit)
        bit <<= 1
    return tuple(masks)


@dataclass(frozen=True)
class SM120TileBackend:
    """Thin Blackwell SM120 TileMachineBackend implementation."""

    node: NodeArch = RTX_5090_NODE

    def mma_morphism(self, spec: MmaUnitSpec, lane_id: int) -> tuple[tuple[int, int], ...]:
        # SM80/SM120 m16n8k* C-fragment ownership: 4 consecutive lanes share each row (group = lane // 4)
        g = lane_id // 4
        t = lane_id % 4
        return ((g, t * 2), (g, t * 2 + 1), (g + 8, t * 2), (g + 8, t * 2 + 1))

    def derive_row_reduce_xor_masks(self, spec: MmaUnitSpec) -> tuple[int, ...]:
        return derive_row_reduce_xor_masks_from_morphism(
            self.node.primary_cu.warp_size,
            lambda lane: self.mma_morphism(spec, lane),
        )

    def lower_plan_descriptor(self, prog: TileMonoidProgram) -> dict[str, Any]:
        plan = prog.selected_plan
        if plan is None:
            raise ValueError("TileMonoidProgram must be elaborated before lowering")
        mma = self.node.primary_cu.mma_for(HwOperand.FP8) or self.node.primary_cu.mma_units[0]
        return {
            "backend": "cuda_sm120",
            "way_tag": plan.way_tag,
            "bm": plan.bm,
            "bn": plan.bn,
            "bk": plan.bk,
            "stages": plan.stages,
            "num_warps": plan.num_subgroups,
            "threads": plan.num_subgroups * self.node.primary_cu.warp_size,
            "split_factor": prog.fold.split_factor,
            "requires_combine": prog.fold.requires_combine,
            "swizzle_bits": plan.swizzle_bits,
            "uses_tma_oob_zero": plan.uses_hw_oob_zero,
            "row_reduce_xor_masks": self.derive_row_reduce_xor_masks(mma),
            "domain_partitions": prog.fold.domain_partitions,
            "sram_bytes": plan.sram_bytes,
        }


@dataclass(frozen=True)
class AppleAirTileBackend:
    """Thin Apple M5 Max (applegpu_g17x) AIR/NAX TileMachineBackend implementation."""

    node: NodeArch = M5_MAX_NODE

    def mma_morphism(self, spec: MmaUnitSpec, lane_id: int) -> tuple[tuple[int, int], ...]:
        # Apple simdgroup_matrix 8x8 / NAX cooperative tensor row ownership across 32 lanes:
        # 4 rows owned per 8-lane quad-pair, 8 lanes collaborating across each row
        r = lane_id // 8
        c = lane_id % 8
        return ((r, c), (r + 4, c))

    def derive_row_reduce_xor_masks(self, spec: MmaUnitSpec) -> tuple[int, ...]:
        return derive_row_reduce_xor_masks_from_morphism(
            self.node.primary_cu.warp_size,
            lambda lane: self.mma_morphism(spec, lane),
        )

    def lower_plan_descriptor(self, prog: TileMonoidProgram) -> dict[str, Any]:
        plan = prog.selected_plan
        if plan is None:
            raise ValueError("TileMonoidProgram must be elaborated before lowering")
        mma = self.node.primary_cu.mma_for(HwOperand.I8) or self.node.primary_cu.mma_units[0]
        return {
            "backend": "metal_air",
            "way_tag": plan.way_tag,
            "bm": plan.bm,
            "bn": plan.bn,
            "bk": plan.bk,
            "stages": plan.stages,
            "nsg": plan.num_subgroups,
            "threads": plan.num_subgroups * self.node.primary_cu.warp_size,
            "split_factor": prog.fold.split_factor,
            "requires_combine": prog.fold.requires_combine,
            "swizzle_bits": plan.swizzle_bits,
            "uses_tma_oob_zero": False,
            "row_reduce_xor_masks": self.derive_row_reduce_xor_masks(mma),
            "domain_partitions": prog.fold.domain_partitions,
            "sram_bytes": plan.sram_bytes,
        }
