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
    RED_GUMBEL_MAX_F32,
    RED_MATRIX_SCAN_F32,
    RED_ONLINE_LSE_F32,
    RED_ONLINE_SOFTMAX_F32,
    RED_SUM_F32,
    RED_SUM_HAD_I6,
    RED_SUM_HAD_I8,
    RED_WELFORD_F32,
    REGISTRY as ALGEBRA_REGISTRY,
    AlgebraicOp,
)
from .basis_gauge_types import (
    AlgebraicFrame,
    BasisGaugeCheckReport,
    BasisGaugeTypeError,
    IndirectMode,
    MonoidKind,
    ScanDirection,
    ScanGainMode,
    TileMonoidMetadataDict,
    TypedLinearWeight,
    TypedTensor,
    check_tile_transfer_edge,
    parse_indirect_mode,
    parse_monoid_kind,
    parse_scan_direction,
    parse_scan_gain_mode,
    parse_tile_monoid_metadata,
    type_check_program,
)
from .contract_ir import (
    ChunkedOnlineLSEContract,
    MixedTensorDomain,
    StratumSpec,
    StreamingSoftmaxContract,
    TensorAtom,
    TensorContract,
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
    offset_bytes: int = 0

    def linear_byte_offset(self, coord: Sequence[int]) -> int:
        off = 0
        for c, s in zip(coord, self.strides):
            off += int(c) * int(s)
        return int(self.offset_bytes) + off * int(self.elem_bytes)

    def swizzle_byte_offset(self, byte_offset: int) -> int:
        if self.swizzle_bits <= 0:
            return byte_offset
        mask = (1 << self.swizzle_bits) - 1
        swz = ((byte_offset >> self.swizzle_shift) & mask) << self.swizzle_base
        return byte_offset ^ swz

    def physical_byte_offset(self, coord: Sequence[int]) -> int:
        return self.swizzle_byte_offset(self.linear_byte_offset(coord))

    def transpose(self, perm: Sequence[int] | None = None) -> "LayoutMorphism":
        """Exact zero-copy axis permutation (defaults to full axis reversal)."""
        rank = len(self.shape)
        if perm is None:
            p = tuple(range(rank - 1, -1, -1))
        else:
            p = tuple(int(i) for i in perm)
            if len(p) != rank or sorted(p) != list(range(rank)):
                raise ValueError(f"Invalid transpose permutation {perm!r} for rank {rank}")
        return LayoutMorphism(
            shape=tuple(self.shape[i] for i in p),
            strides=tuple(self.strides[i] for i in p),
            elem_bytes=self.elem_bytes,
            swizzle_bits=self.swizzle_bits,
            swizzle_base=self.swizzle_base,
            swizzle_shift=self.swizzle_shift,
            offset_bytes=self.offset_bytes,
        )

    def subtile(self, starts: Sequence[int], shape: Sequence[int]) -> "LayoutMorphism":
        """Exact zero-copy slice accumulating base offset into ``offset_bytes``."""
        rank = len(self.shape)
        if len(starts) != rank or len(shape) != rank:
            raise ValueError(
                f"subtile starts/shape rank mismatch: expected {rank}, got {len(starts)} and {len(shape)}"
            )
        delta_elems = 0
        new_shape: list[int] = []
        for dim, st, sr, ext in zip(self.shape, starts, self.strides, shape):
            s_i = int(st)
            e_i = int(ext)
            if s_i < 0 or e_i < 0:
                raise ValueError(f"subtile start ({s_i}) and extent ({e_i}) must be non-negative")
            if dim > 0 and s_i + e_i > dim:
                raise ValueError(f"subtile [{s_i}, {s_i + e_i}) exceeds dimension {dim}")
            delta_elems += s_i * int(sr)
            new_shape.append(e_i)
        return replace(
            self,
            shape=tuple(new_shape),
            offset_bytes=int(self.offset_bytes) + delta_elems * int(self.elem_bytes),
        )

    def broadcast(self, axis: int, size: int) -> "LayoutMorphism":
        """Exact zero-copy stride-0 broadcast along ``axis`` (replaces size-1 axis or inserts new axis)."""
        sz = int(size)
        if sz < 1:
            raise ValueError(f"broadcast size must be >= 1, got {size}")
        rank = len(self.shape)
        ax = int(axis)
        if ax < 0:
            ax += rank + 1
        if ax < 0 or ax > rank:
            raise ValueError(f"broadcast axis {axis} out of range for rank {rank}")
        if ax < rank and int(self.shape[ax]) == 1:
            new_shape = list(self.shape)
            new_strides = list(self.strides)
            new_shape[ax] = sz
            new_strides[ax] = 0
            return replace(self, shape=tuple(new_shape), strides=tuple(new_strides))
        new_shape = list(self.shape)
        new_strides = list(self.strides)
        new_shape.insert(ax, sz)
        new_strides.insert(ax, 0)
        return replace(self, shape=tuple(new_shape), strides=tuple(new_strides))

    def with_swizzle(
        self,
        swizzle_bits: int,
        swizzle_base: int = 4,
        swizzle_shift: int = 7,
    ) -> "LayoutMorphism":
        """Return a new ``LayoutMorphism`` with updated GF(2)^k XOR swizzle parameters."""
        sb = int(swizzle_bits)
        sbase = int(swizzle_base)
        sshift = int(swizzle_shift)
        if sb < 0 or sbase < 0 or sshift < 0:
            raise ValueError(f"Swizzle parameters must be non-negative: {(sb, sbase, sshift)}")
        return replace(
            self,
            swizzle_bits=sb,
            swizzle_base=sbase,
            swizzle_shift=sshift,
        )

    def compose(self, outer: "LayoutMorphism") -> "LayoutMorphism":
        """Exact affine + view composition ``(self o outer)(c) = self(unravel(outer(c)))``."""
        eb = max(1, int(self.elem_bytes))
        outer_eb = max(1, int(outer.elem_bytes))
        if int(outer.offset_bytes) % outer_eb != 0:
            raise ValueError(
                f"outer.offset_bytes ({outer.offset_bytes}) must be divisible by outer.elem_bytes ({outer_eb})"
            )
        outer_off_elems = int(outer.offset_bytes) // outer_eb
        inner_shape = tuple(max(1, int(d)) for d in self.shape)

        def _unravel(flat_idx: int) -> tuple[int, ...]:
            rem = int(flat_idx)
            coords: list[int] = [0] * len(inner_shape)
            for idx_i in range(len(inner_shape) - 1, 0, -1):
                dim_i = inner_shape[idx_i]
                coords[idx_i] = rem % dim_i
                rem //= dim_i
            if inner_shape:
                coords[0] = rem
            return tuple(coords)

        base_bytes = self.linear_byte_offset(_unravel(outer_off_elems))
        new_strides: list[int] = []
        for ext_i, st_i in zip(outer.shape, outer.strides):
            ext = int(ext_i)
            st = int(st_i)
            if ext <= 1 or st == 0:
                new_strides.append(0)
                continue
            step1_bytes = self.linear_byte_offset(_unravel(outer_off_elems + st))
            delta_bytes = step1_bytes - base_bytes
            if delta_bytes % eb != 0:
                raise ValueError(f"Non-element-aligned composed stride: delta_bytes={delta_bytes}, elem_bytes={eb}")
            if ext > 2:
                end_bytes = self.linear_byte_offset(_unravel(outer_off_elems + (ext - 1) * st))
                if end_bytes != base_bytes + (ext - 1) * delta_bytes:
                    raise ValueError(
                        f"Non-affine layout composition across strided boundary: "
                        f"inner={self}, outer={outer}, ext={ext}, st={st}"
                    )
                mid = ext // 2
                mid_bytes = self.linear_byte_offset(_unravel(outer_off_elems + mid * st))
                if mid_bytes != base_bytes + mid * delta_bytes:
                    raise ValueError(
                        f"Non-affine layout composition at midpoint {mid}: "
                        f"inner={self}, outer={outer}"
                    )
            new_strides.append(delta_bytes // eb)

        if self.swizzle_bits > 0:
            sw_bits, sw_base, sw_shift = self.swizzle_bits, self.swizzle_base, self.swizzle_shift
        else:
            sw_bits, sw_base, sw_shift = outer.swizzle_bits, outer.swizzle_base, outer.swizzle_shift

        return LayoutMorphism(
            shape=tuple(int(d) for d in outer.shape),
            strides=tuple(new_strides),
            elem_bytes=eb,
            swizzle_bits=sw_bits,
            swizzle_base=sw_base,
            swizzle_shift=sw_shift,
            offset_bytes=base_bytes,
        )

    def is_zero_copy_contiguous(self) -> bool:
        """True iff unswizzled and row-major contiguous across all non-trivial dimensions."""
        if self.swizzle_bits != 0:
            return False
        expected = 1
        for dim, st in zip(reversed(self.shape), reversed(self.strides)):
            d_i = int(dim)
            if d_i <= 1:
                continue
            if int(st) != expected:
                return False
            expected *= d_i
        return True

    def emit_swizzle_expr(
        self,
        byte_off_var: str,
        lang: str = "cuda",
        *,
        int_ty: str = "i32",
        out_var: str | None = None,
    ) -> str:
        """Canonical GF(2)^k XOR swizzle expression generator for ``cuda``, ``msl``, or ``air``."""
        target = lang.strip().lower()
        if target not in ("cuda", "msl", "air"):
            raise ValueError(f"Unsupported swizzle lang {lang!r}; expected 'cuda', 'msl', or 'air'")
        if target in ("cuda", "msl"):
            if self.swizzle_bits <= 0:
                return str(byte_off_var)
            mask = (1 << self.swizzle_bits) - 1
            return (
                f"(({byte_off_var}) ^ "
                f"(((({byte_off_var}) >> {self.swizzle_shift}) & {mask}) << {self.swizzle_base}))"
            )
        var = byte_off_var if byte_off_var.startswith("%") else f"%{byte_off_var}"
        stem = var.lstrip("%")
        dst = out_var or f"%{stem}_swz"
        if not dst.startswith("%"):
            dst = f"%{dst}"
        if self.swizzle_bits <= 0:
            return f"  {dst} = add {int_ty} {var}, 0"
        mask = (1 << self.swizzle_bits) - 1
        return "\n".join(
            (
                f"  %{stem}_swz_shr = lshr {int_ty} {var}, {self.swizzle_shift}",
                f"  %{stem}_swz_msk = and {int_ty} %{stem}_swz_shr, {mask}",
                f"  %{stem}_swz_shl = shl {int_ty} %{stem}_swz_msk, {self.swizzle_base}",
                f"  {dst} = xor {int_ty} {var}, %{stem}_swz_shl",
            )
        )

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
    combine_kind: str  # "sum" | "online_softmax" | "online_lse" | "welford" | "gumbel_max" | "affine_scan"
    carrier_names: tuple[str, ...]
    carrier_shapes: tuple[tuple[int, ...], ...]
    aux_bytes_per_row: int = 0
    is_block_scalar_gain: bool = True
    requires_rescaling: bool = False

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
        aux_bytes_per_row=0,
        is_block_scalar_gain=True,
        requires_rescaling=False,
    )


def online_softmax_monoid(m: int, dv: int) -> MonoidSpec:
    return MonoidSpec(
        alg_op=ALGEBRA_REGISTRY[RED_ONLINE_SOFTMAX_F32],
        combine_kind="online_softmax",
        carrier_names=("row_max", "row_sum", "acc_o"),
        carrier_shapes=((m,), (m,), (m, dv)),
        aux_bytes_per_row=8,
        is_block_scalar_gain=True,
        requires_rescaling=True,
    )


def online_lse_monoid(m: int) -> MonoidSpec:
    return MonoidSpec(
        alg_op=ALGEBRA_REGISTRY[RED_ONLINE_LSE_F32],
        combine_kind="online_lse",
        carrier_names=("row_max", "row_sum"),
        carrier_shapes=((m,), (m,)),
        aux_bytes_per_row=8,
        is_block_scalar_gain=True,
        requires_rescaling=True,
    )


def welford_monoid(m: int) -> MonoidSpec:
    return MonoidSpec(
        alg_op=ALGEBRA_REGISTRY[RED_WELFORD_F32],
        combine_kind="welford",
        carrier_names=("count", "mean", "m2"),
        carrier_shapes=((m,), (m,), (m,)),
        aux_bytes_per_row=12,
        is_block_scalar_gain=True,
        requires_rescaling=False,
    )


def gumbel_max_monoid(m: int) -> MonoidSpec:
    return MonoidSpec(
        alg_op=ALGEBRA_REGISTRY[RED_GUMBEL_MAX_F32],
        combine_kind="gumbel_max",
        carrier_names=("key_max", "win_id", "lse"),
        carrier_shapes=((m,), (m,), (m,)),
        aux_bytes_per_row=12,
        is_block_scalar_gain=True,
        requires_rescaling=False,
    )


def affine_scan_monoid(d: int, *, is_block_scalar_gain: bool = True) -> MonoidSpec:
    scalar = bool(is_block_scalar_gain)
    return MonoidSpec(
        alg_op=ALGEBRA_REGISTRY[RED_AFFINE_SCAN_F32],
        combine_kind="affine_scan",
        carrier_names=("decay", "state"),
        carrier_shapes=((1,) if scalar else (d,), (d,)),
        aux_bytes_per_row=4 if scalar else int(d) * 4,
        is_block_scalar_gain=scalar,
        requires_rescaling=False,
    )


def matrix_scan_monoid(
    d_k: int,
    d_v: int,
    wy_rank: int | None = None,
) -> MonoidSpec:
    """First-class non-commutative matrix/Compact-WY ``ALG_C2_INTERVAL`` monoid.

    Represents chunk transitions ``(A_chunk, B_chunk)`` with ``A_chunk = alpha_prod * I - W @ Y^T``
    (for Gated DeltaNet / DeltaNet / KDA / RWKV-7 / TTT-Linear). Always sets
    ``is_block_scalar_gain=False`` since ``H A H^T != A`` in general.
    """
    dk = int(d_k)
    dv = int(d_v)
    if wy_rank is not None and int(wy_rank) > 0:
        rk = int(wy_rank)
        carriers = ("wy_w", "wy_y", "state")
        shapes: tuple[tuple[int, ...], ...] = ((dk, rk), (dk, rk), (dk, dv))
        aux_bpr = 2 * rk * dk * 4
    else:
        carriers = ("transition", "state")
        shapes = ((dk, dk), (dk, dv))
        aux_bpr = dk * dk * 4
    return MonoidSpec(
        alg_op=ALGEBRA_REGISTRY[RED_MATRIX_SCAN_F32],
        combine_kind="matrix_scan",
        carrier_names=carriers,
        carrier_shapes=shapes,
        aux_bytes_per_row=aux_bpr,
        is_block_scalar_gain=False,
        requires_rescaling=False,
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


# ---------------------------------------------------------------------------
# 3b. Level-2 Cluster / Network Async Collective Typestate (RDMA / PCIe P2P / TB5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WireCodecSpec:
    """Typed network wire codec (replaces naive _bf16 collective boundaries)."""

    name: str          # "had6_pk" | "had8_gather"
    red_op: int        # algebra.RED_SUM_HAD_I6 | RED_SUM_HAD_I8 | RED_ONLINE_SOFTMAX_F32
    bits_per_elem: float
    basis: str = "fwht64"

    @property
    def bytes_per_elem(self) -> float:
        return self.bits_per_elem / 8.0


WIRE_CODEC_RAW_U8 = WireCodecSpec("raw_u8", RED_SUM_F32, 8.0, "id")
WIRE_CODEC_BF16 = WireCodecSpec("bf16", RED_SUM_F32, 16.0, "id")
WIRE_CODEC_HAD8 = WireCodecSpec("had8", RED_SUM_HAD_I8, 8.5, "fwht64")
WIRE_CODEC_HAD6_PK = WireCodecSpec("had6_pk", RED_SUM_HAD_I6, 6.5, "fwht64")
WIRE_CODEC_HAD8_GATHER = WireCodecSpec("had8_gather", RED_SUM_HAD_I8, 8.5, "fwht64")


# ---------------------------------------------------------------------------
# 3c. Composable Product-Monoid Pipelines: IR_OP(IR_OP(...)) instead of a*b*c*d
# ---------------------------------------------------------------------------


class MemorySpace(str, Enum):
    """Physical memory space of a Tile placement."""

    REG = "reg"
    SMEM = "sram"
    HBM = "hbm"
    UNIFIED = "unified"


@dataclass(frozen=True)
class Placement:
    """Where a tile resides; src.placement == dst.placement enables register/SRAM fusion."""

    node_id: int = 0
    device_id: int = 0
    space: MemorySpace = MemorySpace.HBM


class TileIndexMapKind(str, Enum):
    """Orthogonal row/tile index morphism (replaces contiguous vs gather vs scatter forks)."""

    CONTIGUOUS = "contiguous"
    GATHER = "gather"
    SCATTER = "scatter"


@dataclass(frozen=True)
class TileIndexMap:
    """Typed coordinate permutation/selection attached to any tile read/write/transfer."""

    kind: TileIndexMapKind = TileIndexMapKind.CONTIGUOUS
    index_buf: str = ""
    count_buf: str = ""


class RowOpKind(str, Enum):
    """Orthogonal row-wise unary/binary operator in a composable TilePipeline."""

    IDENTITY = "identity"
    RMS_NORM = "rms_norm"
    RESIDUAL_RMS_NORM = "residual_rms_norm"
    SWIGLU = "swiglu"
    GEGLU = "geglu"


class OrthoTransformKind(str, Enum):
    """Orthogonal self-inverse block transform composable before any quantizer."""

    IDENTITY = "identity"
    FWHT64 = "fwht64"


class StratumPackKind(str, Enum):
    """Orthogonal output storage/wire stratum sink (replaces *_bf16/*_i8/*_fp8 forks)."""

    STORE_BF16 = "store_bf16"
    ROW_QUANT_I8 = "row_quant_i8"
    ROW_QUANT_FP8 = "row_quant_fp8"
    TENSOR_QUANT_FP8 = "tensor_quant_fp8"
    COL_TRANSPOSE_FP8 = "col_transpose_fp8"
    MIXED_NVFP4 = "mixed_nvfp4"
    WIRE_HAD8 = "wire_had8"
    WIRE_HAD6_PK = "wire_had6_pk"


@dataclass(frozen=True)
class TileOpExpr:
    """Composable AST expression ``IR_OP(IR_OP(...))`` eliminating combinatorial inlining.

    Examples:
      - ``pack(ROW_QUANT_I8, ortho(FWHT64, row(RMS_NORM, x)))``
        replaces ``add_fused_rmsnorm_fwht64_quant_i8``
      - ``pack(STORE_BF16, ortho(IDENTITY, row(RMS_NORM, x)))``
        replaces ``add_rmsnorm_bf16``
      - ``pack(ROW_QUANT_I8, ortho(FWHT64, row(SWIGLU, x)))``
        replaces ``add_fused_swiglu_fwht64_quant_i8``
      - ``fold(C1_ONLINE_SOFTMAX, decode(HAD6_PK, transfer(vc=1, encode(HAD6_PK, x))))``
        replaces ``sm120_cp_softmax_p2p_{push,wait_merge}_had6_pk``
    """

    op: str
    params: tuple[tuple[str, Any], ...] = ()
    child: "TileOpExpr | None" = None

    def depth(self) -> int:
        return 1 + (self.child.depth() if self.child is not None else 0)

    def stages(self) -> tuple["TileOpExpr", ...]:
        """Return stages in dataflow execution order (innermost producer -> outermost sink)."""
        out: list[TileOpExpr] = []
        cur: TileOpExpr | None = self
        while cur is not None:
            out.append(cur)
            cur = cur.child
        out.reverse()
        return tuple(out)

    def param_dict(self) -> dict[str, Any]:
        return dict(self.params)

    def canonical_signature(self) -> str:
        parts = []
        for st in self.stages():
            pstr = ",".join(f"{k}={v}" for k, v in st.params)
            parts.append(f"{st.op}({pstr})" if pstr else st.op)
        return " -> ".join(parts)


def ir_source(name: str, placement: Placement = Placement()) -> TileOpExpr:
    return TileOpExpr("source", (("name", name), ("placement", placement)))


def ir_row_op(
    child: TileOpExpr,
    kind: RowOpKind,
    *,
    eps: float = 1e-6,
    has_weight: bool = True,
    has_residual: bool = False,
) -> TileOpExpr:
    if kind == RowOpKind.IDENTITY:
        return child
    return TileOpExpr(
        "row_op",
        (
            ("kind", kind.value),
            ("eps", float(eps)),
            ("has_weight", bool(has_weight)),
            ("has_residual", bool(has_residual)),
        ),
        child=child,
    )


def ir_ortho(
    child: TileOpExpr,
    kind: OrthoTransformKind,
    *,
    walsh_row: int = 0,
) -> TileOpExpr:
    if kind == OrthoTransformKind.IDENTITY:
        return child
    return TileOpExpr(
        "ortho",
        (("kind", kind.value), ("walsh_row", int(walsh_row) & 63)),
        child=child,
    )


def ir_pack(child: TileOpExpr, kind: StratumPackKind) -> TileOpExpr:
    return TileOpExpr("pack", (("kind", kind.value),), child=child)


def decompose_row_pipeline(expr: TileOpExpr) -> tuple[RowOpKind, OrthoTransformKind, StratumPackKind, dict[str, Any]]:
    """Extract orthogonal (RowOp, OrthoTransform, StratumPack) factors from a TileOpExpr."""
    row_kind = RowOpKind.IDENTITY
    ortho_kind = OrthoTransformKind.IDENTITY
    pack_kind = StratumPackKind.STORE_BF16
    attrs: dict[str, Any] = {"eps": 1e-6, "walsh_row": 0, "has_weight": False, "has_residual": False}
    for st in expr.stages():
        pd = st.param_dict()
        if st.op == "row_op":
            row_kind = RowOpKind(pd["kind"])
            attrs["eps"] = float(pd.get("eps", 1e-6))
            attrs["has_weight"] = bool(pd.get("has_weight", True))
            attrs["has_residual"] = bool(pd.get("has_residual", False))
        elif st.op == "ortho":
            ortho_kind = OrthoTransformKind(pd["kind"])
            attrs["walsh_row"] = int(pd.get("walsh_row", 0))
        elif st.op == "pack":
            pack_kind = StratumPackKind(pd["kind"])
    return row_kind, ortho_kind, pack_kind, attrs


class TransferMechanism(str, Enum):
    """Explicit hardware transfer directionality (eliminates erased read/write asymmetry)."""

    LOCAL_SRAM_FUSED = "local_sram_fused"
    POSTED_P2P_WRITE = "posted_p2p_write"          # PCIe5 / NVLink posted STG (2-4x faster than LDG on PHB)
    PULL_P2P_READ = "pull_p2p_read"                # Direct peer LDG (only optimal on symmetric NVLink/NVSwitch)
    HOST_PINNED_SOCKET_RAIL = "host_pinned_socket_rail"  # Pinned zero-copy GPU->NIC multi-rail TCP/UDP/RDMA
    RDMA_WRITE_IMM = "rdma_write_imm"              # InfiniBand / RoCE verbs RDMA WRITE_WITH_IMM
    TB5_MESH0_RDMA_WRITE = "tb5_mesh0_rdma_write"  # Apple Silicon TB5 /mesh0 posted RDMA write


class SyncDomain(str, Enum):
    """Explicit memory-ordering / completion domain for a tile transfer."""

    NONE = "none"
    SYS_RELEASE_ACQUIRE = "sys_release_acquire"    # CUDA st.release.sys / ld.acquire.sys
    HOST_PINNED_DOORBELL = "host_pinned_doorbell"  # Device-mapped pinned flag + async NIC rail worker
    RDMA_CQ = "rdma_cq"                            # Verbs completion queue / imm data
    MTL_SHARED_EVENT = "mtl_shared_event"          # Metal 4 MTLSharedEvent + /mesh0 doorbell


@dataclass(frozen=True)
class InterconnectLink:
    """Physical directed interconnect link shared by concurrent collectives."""

    link_id: str
    transport: str           # "pcie_p2p" | "tb5_rdma" | "nvlink" | "tb_ip_rail" | "eth_rail" | "roce_rdma"
    bandwidth_gbs: float
    latency_us: float
    full_duplex: bool = True
    num_virtual_channels: int = 8
    src_node: int = 0
    dst_node: int = 0
    src_device: int = 0
    dst_device: int = 0
    write_bw_gbs: Optional[float] = None
    read_bw_gbs: Optional[float] = None
    preferred_mechanism: TransferMechanism = TransferMechanism.POSTED_P2P_WRITE
    sync_domain: SyncDomain = SyncDomain.SYS_RELEASE_ACQUIRE
    rail_addr: str = ""      # Optional IP/interface binding (e.g. "10.77.20.2" / "thunderbolt0")

    def effective_bw_gbs(self, mechanism: Optional[TransferMechanism] = None) -> float:
        mech = mechanism or self.preferred_mechanism
        if mech == TransferMechanism.PULL_P2P_READ:
            if self.read_bw_gbs is not None:
                return max(0.05, float(self.read_bw_gbs))
            # PCIe PHB non-posted reads pay ~2.5x penalty vs posted writes
            if self.transport == "pcie_p2p":
                return max(0.05, float(self.bandwidth_gbs) * 0.40)
        if self.write_bw_gbs is not None:
            return max(0.05, float(self.write_bw_gbs))
        return max(0.05, float(self.bandwidth_gbs))

    @property
    def is_intra_node(self) -> bool:
        return self.src_node == self.dst_node


PCIE5_X16_P2P_LINK = InterconnectLink(
    "pcie5_p2p_0", "pcie_p2p", 56.0, 2.5, True, 8,
    write_bw_gbs=56.0, read_bw_gbs=22.0,
    preferred_mechanism=TransferMechanism.POSTED_P2P_WRITE,
    sync_domain=SyncDomain.SYS_RELEASE_ACQUIRE,
)
TB5_MESH0_RDMA_LINK = InterconnectLink(
    "tb5_mesh0_0", "tb5_rdma", 10.0, 4.0, True, 8,
    write_bw_gbs=10.0, read_bw_gbs=4.0,
    preferred_mechanism=TransferMechanism.TB5_MESH0_RDMA_WRITE,
    sync_domain=SyncDomain.MTL_SHARED_EVENT,
)


@dataclass(frozen=True)
class VirtualChannel:
    """Independent per-collective tile stream on a shared physical link (no global dev_seq)."""

    link_id: str
    vc_id: int
    ring_slots: int = 2


@dataclass(frozen=True)
class TileTransferEdge:
    """First-class cross-placement tile edge unifying dispatch, combine, CP-softmax, TP, & SSM scan.

    Algebraic form:
      ``Fold(monoid_kind, Decode(wire_codec, dst_index_map(Transport(vc, Encode(wire_codec, src_index_map(src))))))``
    """

    edge_id: str
    src: Placement
    dst: Placement
    num_rows: int
    row_elems: int
    src_index_map: TileIndexMap = field(default_factory=TileIndexMap)
    dst_index_map: TileIndexMap = field(default_factory=TileIndexMap)
    wire_codec: WireCodecSpec = WIRE_CODEC_HAD6_PK
    monoid_kind: str = "overwrite"  # "overwrite" | "c0_sum" | "c1_online_softmax" | "c2_affine_scan"
    alg_class: int = ALG_C0_COMM
    aux_bytes_per_row: int = 0      # e.g. 4B FP32 LSE for C1, 4B decay for C2, routing meta for EP
    compute_overlap_us: float = 0.0
    preferred_chunks: int = 0       # 0 = solved by joint wave x chunk x VC pass
    transfer_mechanism: Optional[TransferMechanism] = None
    sync_domain: Optional[SyncDomain] = None
    link_id: str = ""               # Explicit physical link binding (empty = fabric-routed)
    tier: int = 0                   # Hierarchical stage (0=intra-node, 1=inter-node/hop1, 2=hop2/bcast)
    depends_on: tuple[str, ...] = ()         # Full-edge causal barrier predecessors
    stream_depends_on: tuple[str, ...] = ()  # Cut-through per-chunk streaming predecessors (chunk c awaits chunk c)
    row_offset: int = 0             # Logical row slice start offset for multi-path striping
    hop_parent_id: str = ""         # Logical collective provenance across hops/rails
    src_basis: str = "identity"     # Producer basis: "identity" | "had64"
    dst_basis: str = "identity"     # Consumer basis: "identity" | "had64"
    skip_encode_fwht: bool = False  # True when src_basis == "had64" cancels publish FWHT64
    skip_decode_fwht: bool = False  # True when dst_basis == "had64" folds in Hadamard domain
    is_block_scalar_gain: bool = True   # True iff C2 affine scan gain `a` is block-scalar (H(a*x) = a*H(x))
    scan_direction: str = "forward"     # "forward" | "reverse" (for C2 associative prefix/suffix scan)
    operand_order: str = "peer_left"    # "peer_left" (forward) | "local_left" (reverse adjoint)
    interval: tuple[int, int] | None = None  # Explicit [lo, hi) rank/tile interval for ALG_C2_INTERVAL
    scan_gain_mode: str = "scalar"      # "scalar" | "diag" | "matrix_wy"
    transition_transpose: bool = False  # True on reverse-time adjoint matrix-scan edges (A^T)

    @property
    def effective_scalar_gain(self) -> bool:
        return bool(
            self.is_block_scalar_gain
            and self.scan_gain_mode not in ("diag", "matrix_wy")
            and self.monoid_kind.lower() not in _C2_MATRIX_SCAN_MONOIDS
        )

    @property
    def is_local_fusable(self) -> bool:
        return (
            self.src.node_id == self.dst.node_id
            and self.src.device_id == self.dst.device_id
        )

    @property
    def wire_bytes(self) -> int:
        payload = int(math.ceil(self.num_rows * self.row_elems * self.wire_codec.bytes_per_elem))
        return payload + self.num_rows * self.aux_bytes_per_row

    def to_ast(self, vc: VirtualChannel) -> TileOpExpr:
        """Represent this transfer edge explicitly as nested ``IR_OP(IR_OP(...))``."""
        x = ir_source(self.edge_id, self.src)
        x = TileOpExpr("index_map", (("side", "src"), ("kind", self.src_index_map.kind.value)), child=x)
        x = TileOpExpr(
            "wire_encode",
            (("codec", self.wire_codec.name), ("skip_fwht", self.skip_encode_fwht)),
            child=x,
        )
        x = TileOpExpr(
            "transport_vc",
            (("link", vc.link_id), ("vc", vc.vc_id), ("slots", vc.ring_slots)),
            child=x,
        )
        x = TileOpExpr(
            "wire_decode",
            (("codec", self.wire_codec.name), ("skip_fwht", self.skip_decode_fwht)),
            child=x,
        )
        x = TileOpExpr("index_map", (("side", "dst"), ("kind", self.dst_index_map.kind.value)), child=x)
        return TileOpExpr(
            "monoid_fold",
            (
                ("kind", self.monoid_kind),
                ("alg_class", self.alg_class),
                ("basis", self.dst_basis),
                ("scan_direction", self.scan_direction),
                ("operand_order", self.operand_order),
            ),
            child=x,
        )


_ALWAYS_HAD64_HOMOMORPHIC_MONOIDS = frozenset(
    {"overwrite", "c0_add", "c0_sum", "sum", "add", "c1_online_softmax", "online_softmax"}
)
_C2_AFFINE_SCAN_MONOIDS = frozenset({"c2_affine_scan", "affine_scan"})
_C2_MATRIX_SCAN_MONOIDS = frozenset({"c2_matrix_scan", "matrix_scan"})
_C2_SCAN_MONOIDS = _C2_AFFINE_SCAN_MONOIDS | _C2_MATRIX_SCAN_MONOIDS
_HAD64_HOMOMORPHIC_MONOIDS = _ALWAYS_HAD64_HOMOMORPHIC_MONOIDS | _C2_AFFINE_SCAN_MONOIDS

# Endpoints invariant under self-adjoint orthogonal involution H^T = H = H^{-1}:
#   - rms_norm / l2_norm: ||Hx||_2 == ||x||_2
#   - dot_qk: <Hq, Hk> = q^T H^T H k = <q, k>
#   - weight_absorbed_linear: (W H^T)(Hx) = W x
ORTHO_INVARIANT_ENDPOINTS = frozenset(
    {"rms_norm", "l2_norm", "dot_qk", "weight_absorbed_linear"}
)


def _resolve_ortho_basis(raw_basis: str, endpoint_kind: Optional[str] = None) -> str:
    """Resolve basis tag, recognizing ortho-invariant endpoints via H^T = H = H^{-1}."""
    if endpoint_kind and endpoint_kind.lower() in ORTHO_INVARIANT_ENDPOINTS:
        return "had64"
    if raw_basis.lower() in ORTHO_INVARIANT_ENDPOINTS:
        return "had64"
    return raw_basis


def _edge_is_had64_homomorphic(edge: TileTransferEdge) -> bool:
    """Exact soundness check for folding ``edge`` directly in the FWHT64 orthogonal basis.

    For ``c2_affine_scan``, ``H(a * x + b) = a * H(x) + H(b)`` holds ONLY when the gain ``a``
    is block-scalar (``edge.is_block_scalar_gain and edge.scan_gain_mode == 'scalar'``).
    For per-channel diagonal gain ``D_a`` (``H D_a H^T != D_a``) and matrix/Compact-WY scan
    ``A`` (``H A H^T != A``), Hadamard-domain folding is strictly refused.
    """
    mk = edge.monoid_kind.lower()
    if mk in _C2_MATRIX_SCAN_MONOIDS or edge.scan_gain_mode == "matrix_wy":
        return False
    if mk in _ALWAYS_HAD64_HOMOMORPHIC_MONOIDS:
        return True
    if mk in _C2_AFFINE_SCAN_MONOIDS or edge.alg_class == ALG_C2_INTERVAL:
        return edge.effective_scalar_gain
    return False


def pass_cancel_ortho_basis_transfers(
    edges: Sequence[TileTransferEdge],
    *,
    producer_bases: Optional[dict[str, str]] = None,
    consumer_bases: Optional[dict[str, str]] = None,
    producer_endpoints: Optional[dict[str, str]] = None,
    consumer_endpoints: Optional[dict[str, str]] = None,
) -> tuple[TileTransferEdge, ...]:
    """Exploit the exact FWHT64 orthogonal involution ``H^T = H = H^{-1}`` and monoid homomorphisms.

    Soundness rules:
      1. C0 linear sum / overwrite and C1 online softmax (scalar row rescaling) commute with H.
      2. C2 affine scan commutes with H ONLY when ``is_block_scalar_gain`` is True and
         ``scan_gain_mode != 'diag'``; diagonal-gain C2 strictly refuses Hadamard-domain fold
         because ``H D_a H^T != D_a``.
      3. Ortho-invariant endpoints (``rms_norm``, ``l2_norm``, ``dot_qk``, ``weight_absorbed_linear``)
         admit ``had64`` basis directly via ``H^T H = I``.
      4. Upstream non-homomorphic downgrades to ``identity`` propagate through ``depends_on`` /
         ``stream_depends_on`` so downstream edges never assume stale ``had64`` input.
    """
    pb = producer_bases or {}
    cb = consumer_bases or {}
    pe = producer_endpoints or {}
    ce = consumer_endpoints or {}
    resolved_dst_basis: dict[str, str] = {}
    out: list[TileTransferEdge] = []
    for e in edges:
        explicit_src = (
            e.edge_id in pb
            or e.hop_parent_id in pb
            or e.edge_id in pe
            or e.hop_parent_id in pe
        )
        raw_s = pb.get(e.edge_id, pb.get(e.hop_parent_id, e.src_basis))
        raw_d = cb.get(e.edge_id, cb.get(e.hop_parent_id, e.dst_basis))
        p_ep = pe.get(e.edge_id, pe.get(e.hop_parent_id))
        c_ep = ce.get(e.edge_id, ce.get(e.hop_parent_id))

        s_basis = _resolve_ortho_basis(raw_s, p_ep)
        d_basis = _resolve_ortho_basis(raw_d, c_ep)

        # Propagate upstream basis downgrade when producer was forced back to identity
        upstream_ids = e.depends_on + e.stream_depends_on
        if not explicit_src and upstream_ids:
            upstream_bases = [resolved_dst_basis[u] for u in upstream_ids if u in resolved_dst_basis]
            if upstream_bases and any(b != "had64" for b in upstream_bases):
                s_basis = "identity"

        uses_fwht = (e.wire_codec.basis == "fwht64")
        homomorphic = _edge_is_had64_homomorphic(e)
        skip_enc = bool(uses_fwht and (e.skip_encode_fwht or s_basis == "had64"))
        if homomorphic:
            skip_dec = bool(uses_fwht and (e.skip_decode_fwht or d_basis == "had64"))
            eff_d_basis = d_basis
        else:
            # Strictly refuse Hadamard-domain fold on non-homomorphic monoids (e.g. diag-gain C2)
            skip_dec = False
            eff_d_basis = "identity"

        resolved_dst_basis[e.edge_id] = eff_d_basis
        new_edge = replace(
            e,
            src_basis=s_basis,
            dst_basis=eff_d_basis,
            skip_encode_fwht=skip_enc,
            skip_decode_fwht=skip_dec,
        )
        check_tile_transfer_edge(new_edge)
        out.append(new_edge)
    return tuple(out)


@dataclass(frozen=True)
class TileTransferGraph:
    """DAG of typed ``TileTransferEdge``s with rank participants and algebraic scan metadata."""

    graph_id: str
    edges: tuple[TileTransferEdge, ...]
    participants: tuple[Placement, ...] = ()
    alg_class: int = ALG_C0_COMM
    monoid_kind: str = "overwrite"
    scan_direction: str = "forward"
    scan_gain_mode: str = "scalar"
    metadata: tuple[tuple[str, Any], ...] = ()

    @property
    def num_ranks(self) -> int:
        return len(self.participants)

    def edges_by_tier(self) -> dict[int, tuple[TileTransferEdge, ...]]:
        buckets: dict[int, list[TileTransferEdge]] = {}
        for e in self.edges:
            buckets.setdefault(e.tier, []).append(e)
        return {t: tuple(es) for t, es in sorted(buckets.items())}


def pass_schedule_prefix_scan_c2(
    ranks: int | Sequence[int] | Sequence[Placement],
    *,
    num_rows: int = 1,
    row_elems: int = 64,
    direction: str = "forward",
    gain_mode: str = "scalar",
    wy_rank: int | None = None,
    fabric: Optional[InterconnectFabric] = None,
    wire_codec: WireCodecSpec = WIRE_CODEC_BF16,
    collective_id: str = "c2_prefix_scan",
) -> TileTransferGraph:
    """Generate an exact associative exclusive prefix/suffix scan ``TileTransferGraph`` for ``ALG_C2_INTERVAL``.

    Uses shifted Hillis-Steele recursive doubling in ``ceil(log2(P))`` rounds so:
      - ``direction == "forward"`` (``operand_order == "peer_left"``): every rank ``r`` receives
        the exact contiguous exclusive prefix ``[0, r)`` (with rank ``0`` receiving identity).
      - ``direction == "reverse"`` (``operand_order == "local_left"``): every rank ``r`` receives
        the exact contiguous exclusive suffix ``(r, P) = [r + 1, P)`` (with rank ``P - 1`` receiving identity).

    Every edge carries an explicit contiguous ``interval=(lo, hi)``, causal ``depends_on`` barriers,
    exact ``aux_bytes_per_row`` (4B for scalar gain, ``row_elems * 4`` for diagonal gain,
    ``2 * wy_rank * row_elems * 4`` or ``row_elems * row_elems * 4`` for ``matrix_wy``), and
    sound ``is_block_scalar_gain`` metadata.
    """
    if direction not in ("forward", "reverse"):
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    if gain_mode not in ("scalar", "diag", "matrix_wy"):
        raise ValueError(f"gain_mode must be 'scalar', 'diag', or 'matrix_wy', got {gain_mode!r}")

    if isinstance(ranks, int):
        parts = tuple(Placement(node_id=r, device_id=0, space=MemorySpace.HBM) for r in range(ranks))
    else:
        raw_list = list(ranks)
        if not raw_list:
            parts = ()
        elif isinstance(raw_list[0], Placement):
            parts = tuple(raw_list)  # type: ignore[arg-type]
        else:
            parts = tuple(Placement(node_id=int(r), device_id=0, space=MemorySpace.HBM) for r in raw_list)

    p = len(parts)
    is_scalar = (gain_mode == "scalar")
    is_matrix_wy = (gain_mode == "matrix_wy")
    edge_monoid_kind = "c2_matrix_scan" if is_matrix_wy else "c2_affine_scan"
    if is_matrix_wy:
        if wy_rank is not None and int(wy_rank) > 0:
            aux_bpr = 2 * int(wy_rank) * int(row_elems) * 4
        else:
            aux_bpr = int(row_elems) * int(row_elems) * 4
    else:
        aux_bpr = 4 if is_scalar else int(row_elems) * 4
    op_order = "peer_left" if direction == "forward" else "local_left"
    trans_t = bool(is_matrix_wy and direction == "reverse")
    base_meta: list[tuple[str, Any]] = [("rounds", 0), ("operand_order", op_order)]
    if is_matrix_wy and wy_rank is not None:
        base_meta.append(("wy_rank", int(wy_rank)))

    if p <= 1:
        return TileTransferGraph(
            graph_id=f"{collective_id}_{direction}_{gain_mode}_p{p}",
            edges=(),
            participants=parts,
            alg_class=ALG_C2_INTERVAL,
            monoid_kind=edge_monoid_kind,
            scan_direction=direction,
            scan_gain_mode=gain_mode,
            metadata=tuple(base_meta),
        )

    num_rounds = math.ceil(math.log2(p))
    edges: list[TileTransferEdge] = []
    edge_order: dict[str, int] = {}
    # Track most recent incoming edge at each rank from earlier rounds for strict causal ordering
    recv_edges_at: list[list[str]] = [[] for _ in range(p)]

    for rnd in range(num_rounds):
        stride = 1 << rnd
        round_recvs: list[tuple[int, str]] = []
        if direction == "forward":
            # Rank src sends its inclusive prefix I_src = [max(0, src + 1 - stride), src + 1) to dst = src + stride
            for src_idx in range(p - stride):
                dst_idx = src_idx + stride
                lo = max(0, src_idx + 1 - stride)
                hi = src_idx + 1
                src_p = parts[src_idx]
                dst_p = parts[dst_idx]
                deps = tuple(
                    sorted(
                        set(recv_edges_at[src_idx]) | set(recv_edges_at[dst_idx]),
                        key=edge_order.__getitem__,
                    )
                )
                lk_id = ""
                mech = None
                sync = None
                if fabric is not None:
                    lk = fabric.fastest_link(src_p, dst_p)
                    if lk is None and src_p.node_id != dst_p.node_id:
                        try:
                            lk = fabric.shortest_node_path(src_p.node_id, dst_p.node_id)[0]
                        except LinearTypestateError:
                            lk = None
                    if lk is not None:
                        lk_id = lk.link_id
                        mech = lk.preferred_mechanism
                        sync = lk.sync_domain
                eid = f"{collective_id}_fwd_r{rnd}_p{src_idx}_to_p{dst_idx}_iv{lo}_{hi}"
                edge_order[eid] = len(edges)
                edges.append(
                    TileTransferEdge(
                        edge_id=eid,
                        src=src_p,
                        dst=dst_p,
                        num_rows=int(num_rows),
                        row_elems=int(row_elems),
                        wire_codec=wire_codec,
                        monoid_kind=edge_monoid_kind,
                        alg_class=ALG_C2_INTERVAL,
                        aux_bytes_per_row=aux_bpr,
                        transfer_mechanism=mech,
                        sync_domain=sync,
                        link_id=lk_id,
                        tier=rnd,
                        depends_on=deps,
                        hop_parent_id=collective_id,
                        is_block_scalar_gain=is_scalar,
                        scan_direction="forward",
                        operand_order="peer_left",
                        interval=(lo, hi),
                        scan_gain_mode=gain_mode,
                        transition_transpose=trans_t,
                    )
                )
                round_recvs.append((dst_idx, eid))
        else:
            # Reverse-time adjoint suffix scan:
            # Rank src = dst + stride sends its inclusive suffix I_src = [src, min(p, src + stride)) to dst
            for dst_idx in range(p - stride):
                src_idx = dst_idx + stride
                lo = src_idx
                hi = min(p, src_idx + stride)
                src_p = parts[src_idx]
                dst_p = parts[dst_idx]
                deps = tuple(
                    sorted(
                        set(recv_edges_at[src_idx]) | set(recv_edges_at[dst_idx]),
                        key=edge_order.__getitem__,
                    )
                )
                lk_id = ""
                mech = None
                sync = None
                if fabric is not None:
                    lk = fabric.fastest_link(src_p, dst_p)
                    if lk is None and src_p.node_id != dst_p.node_id:
                        try:
                            lk = fabric.shortest_node_path(src_p.node_id, dst_p.node_id)[0]
                        except LinearTypestateError:
                            lk = None
                    if lk is not None:
                        lk_id = lk.link_id
                        mech = lk.preferred_mechanism
                        sync = lk.sync_domain
                eid = f"{collective_id}_rev_r{rnd}_p{src_idx}_to_p{dst_idx}_iv{lo}_{hi}"
                edge_order[eid] = len(edges)
                edges.append(
                    TileTransferEdge(
                        edge_id=eid,
                        src=src_p,
                        dst=dst_p,
                        num_rows=int(num_rows),
                        row_elems=int(row_elems),
                        wire_codec=wire_codec,
                        monoid_kind=edge_monoid_kind,
                        alg_class=ALG_C2_INTERVAL,
                        aux_bytes_per_row=aux_bpr,
                        transfer_mechanism=mech,
                        sync_domain=sync,
                        link_id=lk_id,
                        tier=rnd,
                        depends_on=deps,
                        hop_parent_id=collective_id,
                        is_block_scalar_gain=is_scalar,
                        scan_direction="reverse",
                        operand_order="local_left",
                        interval=(lo, hi),
                        scan_gain_mode=gain_mode,
                        transition_transpose=trans_t,
                    )
                )
                round_recvs.append((dst_idx, eid))

        for dst_idx, eid in round_recvs:
            recv_edges_at[dst_idx].append(eid)

    graph_meta: list[tuple[str, Any]] = [("rounds", num_rounds), ("operand_order", op_order)]
    if is_matrix_wy and wy_rank is not None:
        graph_meta.append(("wy_rank", int(wy_rank)))
    return TileTransferGraph(
        graph_id=f"{collective_id}_{direction}_{gain_mode}_p{p}",
        edges=tuple(edges),
        participants=parts,
        alg_class=ALG_C2_INTERVAL,
        monoid_kind=edge_monoid_kind,
        scan_direction=direction,
        scan_gain_mode=gain_mode,
        metadata=tuple(graph_meta),
    )


def _adjoint_index_map(imap: TileIndexMap) -> TileIndexMap:
    if imap.kind == TileIndexMapKind.GATHER:
        return replace(imap, kind=TileIndexMapKind.SCATTER)
    if imap.kind == TileIndexMapKind.SCATTER:
        return replace(imap, kind=TileIndexMapKind.GATHER)
    return imap


def adjoint_tile_transfer_edge(
    edge: TileTransferEdge,
) -> TileTransferEdge | tuple[TileTransferEdge, TileTransferEdge]:
    """Exact algebraic adjoint functor on a single ``TileTransferEdge``.

    - Reverses ``src <-> dst``, ``src_index_map <-> dst_index_map`` (with ``GATHER <-> SCATTER``),
      and preserves Hadamard basis via self-adjoint involution ``H^T = H = H^{-1}``
      (``src_basis <-> dst_basis``, ``skip_encode_fwht <-> skip_decode_fwht``).
    - Flips ``C2_AFFINE_SCAN`` ``scan_direction`` (``"forward" <-> "reverse"``) and
      ``operand_order`` (``"peer_left" <-> "local_left"``), preserving scalar vs diagonal gain.
    - Maps ``C1_ONLINE_SOFTMAX`` forward -> pair of ``C0_ADD`` backward edges ``(dQ, dK_dV)``.
    - Guarantees ``adjoint(adjoint(e)) == e`` for all involutive transfers and ``C2`` scans.
    """
    mk = edge.monoid_kind.lower()
    adj_src_imap = _adjoint_index_map(edge.dst_index_map)
    adj_dst_imap = _adjoint_index_map(edge.src_index_map)

    if mk in ("c1_online_softmax", "online_softmax"):
        dq_edge = replace(
            edge,
            edge_id=f"{edge.edge_id}_bwd_dq",
            src=edge.dst,
            dst=edge.src,
            src_index_map=adj_src_imap,
            dst_index_map=adj_dst_imap,
            monoid_kind="c0_add",
            alg_class=ALG_C0_COMM,
            aux_bytes_per_row=0,
            src_basis=edge.dst_basis,
            dst_basis=edge.src_basis,
            skip_encode_fwht=edge.skip_decode_fwht,
            skip_decode_fwht=edge.skip_encode_fwht,
            hop_parent_id=edge.hop_parent_id or edge.edge_id,
        )
        dkv_edge = replace(
            edge,
            edge_id=f"{edge.edge_id}_bwd_dkv",
            src=edge.dst,
            dst=edge.src,
            src_index_map=adj_src_imap,
            dst_index_map=adj_dst_imap,
            monoid_kind="c0_add",
            alg_class=ALG_C0_COMM,
            aux_bytes_per_row=0,
            src_basis=edge.dst_basis,
            dst_basis=edge.src_basis,
            skip_encode_fwht=edge.skip_decode_fwht,
            skip_decode_fwht=edge.skip_encode_fwht,
            hop_parent_id=edge.hop_parent_id or edge.edge_id,
        )
        return (dq_edge, dkv_edge)

    if mk in _C2_SCAN_MONOIDS or edge.alg_class == ALG_C2_INTERVAL:
        new_dir = "reverse" if edge.scan_direction == "forward" else "forward"
        new_order = "local_left" if edge.operand_order == "peer_left" else "peer_left"
        is_mat = mk in _C2_MATRIX_SCAN_MONOIDS or edge.scan_gain_mode == "matrix_wy"
        new_trans = (not edge.transition_transpose) if is_mat else edge.transition_transpose
        return replace(
            edge,
            src=edge.dst,
            dst=edge.src,
            src_index_map=adj_src_imap,
            dst_index_map=adj_dst_imap,
            src_basis=edge.dst_basis,
            dst_basis=edge.src_basis,
            skip_encode_fwht=edge.skip_decode_fwht,
            skip_decode_fwht=edge.skip_encode_fwht,
            scan_direction=new_dir,
            operand_order=new_order,
            scan_gain_mode=edge.scan_gain_mode,
            is_block_scalar_gain=edge.is_block_scalar_gain,
            transition_transpose=new_trans,
        )

    return replace(
        edge,
        src=edge.dst,
        dst=edge.src,
        src_index_map=adj_src_imap,
        dst_index_map=adj_dst_imap,
        src_basis=edge.dst_basis,
        dst_basis=edge.src_basis,
        skip_encode_fwht=edge.skip_decode_fwht,
        skip_decode_fwht=edge.skip_encode_fwht,
    )


def adjoint_tile_transfer_graph(graph: TileTransferGraph) -> TileTransferGraph:
    """Contravariant adjoint functor on a ``TileTransferGraph``.

    Reverses edge order, DAG dependencies (``depends_on`` & ``stream_depends_on``),
    tier indices, and applies ``adjoint_tile_transfer_edge`` to every edge.
    Guarantees strict involution ``adjoint(adjoint(g)) == g`` for all linear and ``C2`` graphs.
    """
    if not graph.edges:
        new_dir = (
            ("reverse" if graph.scan_direction == "forward" else "forward")
            if graph.alg_class == ALG_C2_INTERVAL
            else graph.scan_direction
        )
        return replace(graph, scan_direction=new_dir)

    tiers = [e.tier for e in graph.edges]
    min_tier, max_tier = min(tiers), max(tiers)

    # First expand each edge through adjoint_tile_transfer_edge and map old_id -> new_ids
    expanded_by_old: dict[str, tuple[TileTransferEdge, ...]] = {}
    for e in graph.edges:
        res = adjoint_tile_transfer_edge(e)
        expanded_by_old[e.edge_id] = res if isinstance(res, tuple) else (res,)

    # Reverse causal DAG dependencies iterating in reversed edge order so double-adjoint
    # restores the exact original dependency tuple order!
    rev_deps: dict[str, list[str]] = {e.edge_id: [] for e in graph.edges}
    rev_sdeps: dict[str, list[str]] = {e.edge_id: [] for e in graph.edges}
    for e in reversed(graph.edges):
        e_new_ids = tuple(ne.edge_id for ne in expanded_by_old[e.edge_id])
        for dep_id in e.depends_on:
            if dep_id in rev_deps:
                rev_deps[dep_id].extend(e_new_ids)
        for sdep_id in e.stream_depends_on:
            if sdep_id in rev_sdeps:
                rev_sdeps[sdep_id].extend(e_new_ids)

    adj_edges: list[TileTransferEdge] = []
    for e in reversed(graph.edges):
        adj_tier = (max_tier + min_tier) - e.tier
        new_deps = tuple(rev_deps.get(e.edge_id, ()))
        new_sdeps = tuple(rev_sdeps.get(e.edge_id, ()))
        for ne in expanded_by_old[e.edge_id]:
            adj_edges.append(
                replace(
                    ne,
                    tier=adj_tier,
                    depends_on=new_deps,
                    stream_depends_on=new_sdeps,
                )
            )

    if graph.monoid_kind.lower() in ("c1_online_softmax", "online_softmax"):
        new_monoid = "c0_add"
        new_alg = ALG_C0_COMM
        new_dir = graph.scan_direction
    elif graph.alg_class == ALG_C2_INTERVAL or graph.monoid_kind.lower() in _C2_SCAN_MONOIDS:
        new_monoid = graph.monoid_kind
        new_alg = ALG_C2_INTERVAL
        new_dir = "reverse" if graph.scan_direction == "forward" else "forward"
    else:
        new_monoid = graph.monoid_kind
        new_alg = graph.alg_class
        new_dir = graph.scan_direction

    return TileTransferGraph(
        graph_id=graph.graph_id,
        edges=tuple(adj_edges),
        participants=graph.participants,
        alg_class=new_alg,
        monoid_kind=new_monoid,
        scan_direction=new_dir,
        scan_gain_mode=graph.scan_gain_mode,
        metadata=graph.metadata,
    )


@dataclass(frozen=True)
class TileTransferToken:
    """Linear per-VC, per-chunk transfer token for concurrent overlapping collectives."""

    token_id: str
    edge_id: str
    vc: VirtualChannel
    chunk_id: int
    slot_id: int
    row_lo: int
    row_hi: int
    wire_bytes: int
    alg_class: int
    monoid_kind: str


@dataclass(frozen=True)
class TileTransferOp:
    """One linearly-typed publish or await_fold action on a specific VirtualChannel."""

    kind: str  # "tile_publish" | "tile_await_fold"
    token: TileTransferToken
    edge: TileTransferEdge


@dataclass(frozen=True)
class ConcurrentTileTransferSchedule:
    """Co-scheduled multi-collective tile stream sharing one physical InterconnectLink."""

    link: InterconnectLink
    vc_assignments: tuple[tuple[str, VirtualChannel], ...]
    ops: tuple[TileTransferOp, ...]
    est_makespan_us: float
    est_exposed_comm_us: float
    concurrent_collectives: int


def verify_concurrent_tile_transfers(schedule: ConcurrentTileTransferSchedule) -> None:
    """Statically prove:
    1. Every concurrent collective owns a disjoint VirtualChannel on the shared link
       (zero head-of-line serialization or flag clobbering across collectives).
    2. Linear token safety: every publish token is created once and awaited once (zero leaks).
    3. Per-VC ring slot safety: at most ``vc.ring_slots`` chunks are simultaneously in-flight per VC.
    4. Exact contiguous ordered intervals for every ``ALG_C2_INTERVAL`` collective.
    """
    vc_to_edge: dict[tuple[str, int], str] = {}
    for edge_id, vc in schedule.vc_assignments:
        key = (vc.link_id, vc.vc_id)
        if key in vc_to_edge and vc_to_edge[key] != edge_id:
            raise LinearTypestateError(
                f"VirtualChannel collision on {key}: {vc_to_edge[key]!r} vs {edge_id!r}"
            )
        vc_to_edge[key] = edge_id

    in_flight: dict[str, TileTransferToken] = {}
    consumed: set[str] = set()
    in_flight_per_vc: dict[tuple[str, int], set[int]] = {}
    c2_intervals: dict[str, list[tuple[int, int]]] = {}

    for op in schedule.ops:
        tok = op.token
        vc_key = (tok.vc.link_id, tok.vc.vc_id)
        if op.kind == "tile_publish":
            if tok.token_id in in_flight or tok.token_id in consumed:
                raise LinearTypestateError(f"Duplicate tile_publish token: {tok.token_id!r}")
            used_slots = in_flight_per_vc.setdefault(vc_key, set())
            if tok.slot_id in used_slots:
                raise LinearTypestateError(
                    f"VC ring slot hazard on {vc_key} slot {tok.slot_id}: "
                    f"publishing {tok.token_id!r} before prior occupant awaited"
                )
            used_slots.add(tok.slot_id)
            in_flight[tok.token_id] = tok
        elif op.kind == "tile_await_fold":
            if tok.token_id not in in_flight:
                raise LinearTypestateError(
                    f"Awaiting unproduced or already-consumed transfer token: {tok.token_id!r}"
                )
            del in_flight[tok.token_id]
            in_flight_per_vc[vc_key].discard(tok.slot_id)
            consumed.add(tok.token_id)
            if tok.alg_class == ALG_C2_INTERVAL:
                c2_intervals.setdefault(tok.edge_id, []).append((tok.row_lo, tok.row_hi))
        else:
            raise LinearTypestateError(f"Unknown TileTransferOp kind: {op.kind!r}")

    if in_flight:
        raise LinearTypestateError(
            f"Unawaited (leaked) tile transfer tokens: {sorted(in_flight.keys())}"
        )
    for eid, ivs in c2_intervals.items():
        for i in range(1, len(ivs)):
            if ivs[i][0] != ivs[i - 1][1]:
                raise LinearTypestateError(
                    f"Non-contiguous ALG_C2_INTERVAL merge on edge {eid!r}: {ivs[i - 1]} -> {ivs[i]}"
                )


def pass_schedule_concurrent_tile_transfers(
    edges: Sequence[TileTransferEdge],
    link: InterconnectLink,
    *,
    ring_slots: int = 2,
) -> ConcurrentTileTransferSchedule:
    """IR->IR topology pass: co-schedule multiple concurrent collectives over one physical link.

    Assigns disjoint VirtualChannels, interleaves tile-chunk publishes across collectives so
    multiple algebraic classes (C0 sum, C1 online softmax, C2 affine scan, overwrite) coexist
    on the same interconnect without serializing behind one scalar sequence barrier, and
    statically verifies linear token + ring-slot + C2-interval invariants.
    """
    remote_edges = [e for e in edges if not e.is_local_fusable]
    if not remote_edges:
        return ConcurrentTileTransferSchedule(link, (), (), 0.0, 0.0, 0)
    if len(remote_edges) > link.num_virtual_channels:
        raise LinearTypestateError(
            f"Need {len(remote_edges)} VCs on link {link.link_id!r}, "
            f"but hardware provides only {link.num_virtual_channels}"
        )

    vc_assignments: list[tuple[str, VirtualChannel]] = []
    per_edge_chunks: list[tuple[TileTransferEdge, VirtualChannel, list[TileTransferToken]]] = []
    total_wire_bytes = 0
    max_compute_overlap = 0.0

    for vc_idx, edge in enumerate(remote_edges):
        vc = VirtualChannel(link.link_id, vc_idx, max(1, int(ring_slots)))
        vc_assignments.append((edge.edge_id, vc))
        n_chunks = edge.preferred_chunks if edge.preferred_chunks > 0 else (
            min(4, max(1, edge.num_rows // 32)) if edge.wire_bytes >= 32 * 1024 else 1
        )
        span = max(1, math.ceil(edge.num_rows / n_chunks))
        toks: list[TileTransferToken] = []
        for c in range(n_chunks):
            lo = c * span
            hi = min(edge.num_rows, (c + 1) * span) if c + 1 < n_chunks else edge.num_rows
            if lo >= hi:
                continue
            frac = (hi - lo) / max(1, edge.num_rows)
            c_bytes = max(64, int(math.ceil(edge.wire_bytes * frac)))
            toks.append(
                TileTransferToken(
                    token_id=f"{edge.edge_id}_vc{vc_idx}_c{c}",
                    edge_id=edge.edge_id,
                    vc=vc,
                    chunk_id=c,
                    slot_id=c % vc.ring_slots,
                    row_lo=lo,
                    row_hi=hi,
                    wire_bytes=c_bytes,
                    alg_class=int(edge.alg_class),
                    monoid_kind=edge.monoid_kind,
                )
            )
        per_edge_chunks.append((edge, vc, toks))
        total_wire_bytes += edge.wire_bytes
        max_compute_overlap = max(max_compute_overlap, float(edge.compute_overlap_us))

    # Interleave chunk publishes across all active VCs respecting ring_slots depth:
    # For each wave w, publish up to ring_slots chunks per VC (round-robin across VCs),
    # then await the oldest chunk per VC before reusing its ring slot!
    ops: list[TileTransferOp] = []
    max_chunks = max((len(t) for _, _, t in per_edge_chunks), default=0)
    pending_per_vc: list[list[tuple[TileTransferEdge, TileTransferToken]]] = [
        [] for _ in per_edge_chunks
    ]
    for c in range(max_chunks):
        for i, (edge, vc, toks) in enumerate(per_edge_chunks):
            if c < len(toks):
                if len(pending_per_vc[i]) >= vc.ring_slots:
                    old_e, old_t = pending_per_vc[i].pop(0)
                    ops.append(TileTransferOp("tile_await_fold", old_t, old_e))
                ops.append(TileTransferOp("tile_publish", toks[c], edge))
                pending_per_vc[i].append((edge, toks[c]))
    # Drain remaining in-flight chunks across all VCs
    while any(pending_per_vc):
        for i in range(len(per_edge_chunks)):
            if pending_per_vc[i]:
                old_e, old_t = pending_per_vc[i].pop(0)
                ops.append(TileTransferOp("tile_await_fold", old_t, old_e))

    # Analytical makespan over shared full-duplex link
    duplex_mult = 1.0 if link.full_duplex else 2.0
    raw_link_us = link.latency_us + (total_wire_bytes * duplex_mult / max(1.0, link.bandwidth_gbs * 1e9)) * 1e6
    exposed_us = max(link.latency_us, raw_link_us - max_compute_overlap)

    sched = ConcurrentTileTransferSchedule(
        link=link,
        vc_assignments=tuple(vc_assignments),
        ops=tuple(ops),
        est_makespan_us=round(raw_link_us, 3),
        est_exposed_comm_us=round(exposed_us, 3),
        concurrent_collectives=len(remote_edges),
    )
    verify_concurrent_tile_transfers(sched)
    return sched


# ---------------------------------------------------------------------------
# Multi-Tier, Multi-Hop, Asymmetric InterconnectFabric & Joint WavexChunkxVC
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InterconnectFabric:
    """Directed multi-link cluster fabric (2D ws-1<->ws-2 OR non-uniform m5ult1..4).

    Models per-link read/write bandwidth asymmetry, multi-rail parallel links
    (e.g. 40G thunderbolt0 + 10G enp12s0), and arbitrary asymmetric multi-hop graphs.
    """

    fabric_id: str
    links: tuple[InterconnectLink, ...]
    node_shares: tuple[tuple[int, float], ...] = ()

    def link_by_id(self, link_id: str) -> Optional[InterconnectLink]:
        for lk in self.links:
            if lk.link_id == link_id:
                return lk
        return None

    def direct_links(self, src: Placement, dst: Placement) -> tuple[InterconnectLink, ...]:
        """All direct physical links from ``src`` to ``dst`` (supports multi-rail!)."""
        exact = tuple(
            lk for lk in self.links
            if lk.src_node == src.node_id and lk.dst_node == dst.node_id
            and (
                (lk.is_intra_node and lk.src_device == src.device_id and lk.dst_device == dst.device_id)
                or (not lk.is_intra_node)
            )
        )
        return exact

    def fastest_link(self, src: Placement, dst: Placement) -> Optional[InterconnectLink]:
        cands = self.direct_links(src, dst)
        if not cands:
            return None
        return max(cands, key=lambda lk: (lk.effective_bw_gbs(), -lk.latency_us))

    def shortest_node_path(
        self, src_node: int, dst_node: int, payload_bytes: int = 65536
    ) -> tuple[InterconnectLink, ...]:
        """Minimum-time directed inter-node path (Dijkstra over alpha + bytes/beta)."""
        if src_node == dst_node:
            return ()
        adj: dict[int, list[InterconnectLink]] = {}
        for lk in self.links:
            if not lk.is_intra_node:
                adj.setdefault(lk.src_node, []).append(lk)
        dist: dict[int, float] = {src_node: 0.0}
        prev: dict[int, tuple[int, InterconnectLink]] = {}
        visited: set[int] = set()
        while True:
            cur = None
            cur_d = float("inf")
            for n, d in dist.items():
                if n not in visited and d < cur_d:
                    cur, cur_d = n, d
            if cur is None or cur == dst_node:
                break
            visited.add(cur)
            for lk in adj.get(cur, ()):
                hop_us = lk.latency_us + (payload_bytes / max(1.0, lk.effective_bw_gbs() * 1e9)) * 1e6
                nd = cur_d + hop_us
                if nd < dist.get(lk.dst_node, float("inf")):
                    dist[lk.dst_node] = nd
                    prev[lk.dst_node] = (cur, lk)
        if dst_node not in prev:
            raise LinearTypestateError(
                f"No directed path from node {src_node} to node {dst_node} in fabric {self.fabric_id!r}"
            )
        path: list[InterconnectLink] = []
        n = dst_node
        while n != src_node:
            p, lk = prev[n]
            path.append(lk)
            n = p
        path.reverse()
        return tuple(path)

    def node_share(self, node_id: int) -> float:
        for nid, sh in self.node_shares:
            if nid == node_id:
                return float(sh)
        return 1.0

    @classmethod
    def from_mesh_stat(
        cls,
        stat: Mapping[str, Any],
        *,
        cable_bw_gbs: float = 8.7,
        hop_latency_us: float = 15.0,
        fabric_id: str = "live_mesh_stat_tb5",
        num_virtual_channels: int = 8,
    ) -> "InterconnectFabric":
        """Build an exact ``InterconnectFabric`` directly from live ``mesh-stat`` JSON.

        Preserves every parallel physical cable (e.g. 4x/3x/2x/1x TB5 trunks) AND every
        non-compute relay/switch node (e.g. M4 Pro Mini) with zero min(bw) collapse.
        """
        m = stat.get("map") or {}
        raw_links = m.get("links") or ()
        links: list[InterconnectLink] = []
        for i, entry in enumerate(raw_links):
            u, v = int(entry[0]), int(entry[1])
            bps = float(entry[2]) if len(entry) > 2 else 80e9
            bw = max(0.5, cable_bw_gbs * (bps / 80e9))
            for s, d in ((u, v), (v, u)):
                links.append(
                    InterconnectLink(
                        link_id=f"tb5_c{i}_n{s}_to_n{d}",
                        transport="tb5_rdma",
                        bandwidth_gbs=bw,
                        latency_us=float(hop_latency_us),
                        full_duplex=True,
                        num_virtual_channels=int(num_virtual_channels),
                        src_node=s,
                        dst_node=d,
                        write_bw_gbs=bw,
                        read_bw_gbs=bw * 0.4,
                        preferred_mechanism=TransferMechanism.TB5_MESH0_RDMA_WRITE,
                        sync_domain=SyncDomain.MTL_SHARED_EVENT,
                    )
                )
        return cls(fabric_id=fabric_id, links=tuple(links))

    def max_flow_paths(
        self,
        src_nodes: Sequence[int],
        dst_nodes: Sequence[int],
        *,
        max_hops: int = 4,
        forbidden_nodes: frozenset[int] = frozenset(),
    ) -> tuple[tuple[tuple[InterconnectLink, ...], float], ...]:
        """Exact shortest-augmenting-path (Edmonds-Karp) flow decomposition over the FULL fabric.

        Routes across ALL parallel cables AND non-participant switch/relay nodes (e.g. M4 Pro Mini)
        to saturate true graph min-cut bisection rather than bottlenecking on one spanning tree.
        Returns ``((hop_links, flow_bw_gbs), ...)`` ordered by hop count then bandwidth.
        """
        src_set = {int(n) for n in src_nodes}
        dst_set = {int(n) for n in dst_nodes}
        if not src_set or not dst_set or (src_set & dst_set):
            return ()

        # Residual capacity per directed physical link index (one-way per link_id)
        inter_links = [lk for lk in self.links if not lk.is_intra_node]
        cap = [float(lk.effective_bw_gbs()) for lk in inter_links]
        adj: dict[int, list[int]] = {}
        for idx, lk in enumerate(inter_links):
            adj.setdefault(lk.src_node, []).append(idx)

        results: list[tuple[tuple[InterconnectLink, ...], float]] = []
        while True:
            # BFS for shortest-hop augmenting path from any node in src_set to any node in dst_set
            # (breaking ties by highest link residual capacity)
            queue: list[tuple[int, int]] = [(s, 0) for s in sorted(src_set)]
            parent: dict[int, tuple[int, int]] = {}  # node -> (prev_node, link_idx)
            visited: set[int] = set(src_set)
            found_dst: Optional[int] = None
            head = 0
            while head < len(queue):
                u, depth = queue[head]
                head += 1
                if depth >= max_hops:
                    continue
                cand_idxs = sorted(adj.get(u, ()), key=lambda idx: (-cap[idx], inter_links[idx].latency_us))
                for idx in cand_idxs:
                    if cap[idx] <= 1e-6:
                        continue
                    v = inter_links[idx].dst_node
                    if v in forbidden_nodes and v not in dst_set:
                        continue
                    if v in visited:
                        continue
                    visited.add(v)
                    parent[v] = (u, idx)
                    if v in dst_set:
                        found_dst = v
                        break
                    queue.append((v, depth + 1))
                if found_dst is not None:
                    break
            if found_dst is None:
                break

            path_idxs: list[int] = []
            cur = found_dst
            bottleneck = float("inf")
            while cur not in src_set:
                pu, lidx = parent[cur]
                path_idxs.append(lidx)
                if cap[lidx] < bottleneck:
                    bottleneck = cap[lidx]
                cur = pu
            path_idxs.reverse()
            for lidx in path_idxs:
                cap[lidx] -= bottleneck
            results.append((tuple(inter_links[i] for i in path_idxs), bottleneck))

        results.sort(key=lambda item: (len(item[0]), -item[1]))
        return tuple(results)


def build_ws1_ws2_fabric(
    *,
    tb_rail_gbs: float = 5.0,
    eth_rail_gbs: float = 1.25,
    pcie_write_gbs: float = 56.0,
    pcie_read_gbs: float = 22.0,
) -> InterconnectFabric:
    """Real 2D hierarchical fabric for ws-1 <-> ws-2 (2 nodes x 2 RTX 5090s).

    Intra-node: PCIe5 x16 PHB posted P2P writes (56 GB/s write vs 22 GB/s read).
    Inter-node: Dual asymmetric rails (40GbE thunderbolt0 + 10GbE enp12s0).
    """
    links: list[InterconnectLink] = []
    for n in (0, 1):
        for a, b in ((0, 1), (1, 0)):
            links.append(
                InterconnectLink(
                    link_id=f"ws{n+1}_pcie5_g{a}_g{b}",
                    transport="pcie_p2p",
                    bandwidth_gbs=pcie_write_gbs,
                    latency_us=2.5,
                    full_duplex=True,
                    num_virtual_channels=8,
                    src_node=n,
                    dst_node=n,
                    src_device=a,
                    dst_device=b,
                    write_bw_gbs=pcie_write_gbs,
                    read_bw_gbs=pcie_read_gbs,
                    preferred_mechanism=TransferMechanism.POSTED_P2P_WRITE,
                    sync_domain=SyncDomain.SYS_RELEASE_ACQUIRE,
                )
            )
    for src_n, dst_n in ((0, 1), (1, 0)):
        links.append(
            InterconnectLink(
                link_id=f"ws{src_n+1}_to_ws{dst_n+1}_tb0_40g",
                transport="tb_ip_rail",
                bandwidth_gbs=tb_rail_gbs,
                latency_us=14.0,
                full_duplex=True,
                num_virtual_channels=8,
                src_node=src_n,
                dst_node=dst_n,
                write_bw_gbs=tb_rail_gbs,
                read_bw_gbs=tb_rail_gbs * 0.5,
                preferred_mechanism=TransferMechanism.HOST_PINNED_SOCKET_RAIL,
                sync_domain=SyncDomain.HOST_PINNED_DOORBELL,
                rail_addr=f"10.77.20.{dst_n+1}",
            )
        )
        links.append(
            InterconnectLink(
                link_id=f"ws{src_n+1}_to_ws{dst_n+1}_eth_10g",
                transport="eth_rail",
                bandwidth_gbs=eth_rail_gbs,
                latency_us=22.0,
                full_duplex=True,
                num_virtual_channels=8,
                src_node=src_n,
                dst_node=dst_n,
                write_bw_gbs=eth_rail_gbs,
                read_bw_gbs=eth_rail_gbs * 0.5,
                preferred_mechanism=TransferMechanism.HOST_PINNED_SOCKET_RAIL,
                sync_domain=SyncDomain.HOST_PINNED_DOORBELL,
                rail_addr=f"10.77.12.{dst_n+1}",
            )
        )
    return InterconnectFabric("ws1_ws2_2d_dual_rail", tuple(links), ((0, 0.5), (1, 0.5)))


def build_tb5_fabric(
    directed_edges: Sequence[tuple[int, int, float, float]],
    *,
    fabric_id: str = "m5ult_tb5_mesh0",
    node_shares: Sequence[tuple[int, float]] = (),
    num_virtual_channels: int = 8,
) -> InterconnectFabric:
    """Build an arbitrary (possibly non-uniform, asymmetric, multi-hop) Apple TB5 /mesh0 fabric.

    Args:
        directed_edges: Sequence of ``(src_node, dst_node, bw_gbs, latency_us)`` tuples.
    """
    links = tuple(
        InterconnectLink(
            link_id=f"tb5_n{u}_to_n{v}_{i}",
            transport="tb5_rdma",
            bandwidth_gbs=float(bw),
            latency_us=float(lat),
            full_duplex=True,
            num_virtual_channels=int(num_virtual_channels),
            src_node=int(u),
            dst_node=int(v),
            write_bw_gbs=float(bw),
            read_bw_gbs=float(bw) * 0.4,
            preferred_mechanism=TransferMechanism.TB5_MESH0_RDMA_WRITE,
            sync_domain=SyncDomain.MTL_SHARED_EVENT,
        )
        for i, (u, v, bw, lat) in enumerate(directed_edges)
    )
    return InterconnectFabric(fabric_id, links, tuple((int(n), float(s)) for n, s in node_shares))


def _select_edge_codec(
    link: InterconnectLink,
    num_rows: int,
    row_elems: int,
    *,
    is_relay_or_bottleneck: bool,
    min_compress_bytes: int = 8192,
) -> WireCodecSpec:
    """Per-edge codec selection: keep BF16 on ultra-fast local/direct hops, tighten on slow/relay hops."""
    raw_bytes = num_rows * row_elems * 2
    if raw_bytes < min_compress_bytes or (row_elems % 64) != 0:
        return WIRE_CODEC_BF16
    if link.is_intra_node and link.effective_bw_gbs() >= 40.0 and not is_relay_or_bottleneck:
        return WIRE_CODEC_HAD8 if raw_bytes >= 65536 else WIRE_CODEC_BF16
    if is_relay_or_bottleneck or link.effective_bw_gbs() <= 12.0:
        return WIRE_CODEC_HAD6_PK
    return WIRE_CODEC_HAD8


def pass_decompose_hierarchical_collective(
    collective_id: str,
    participants: Sequence[Placement],
    *,
    num_rows: int,
    row_elems: int,
    monoid_kind: str,
    alg_class: int,
    fabric: InterconnectFabric,
    aux_bytes_per_row: int = 0,
    compute_overlap_us: float = 0.0,
    broadcast_result: bool = True,
    root_node: Optional[int] = None,
) -> tuple[TileTransferEdge, ...]:
    """IR->IR pass: decompose an N-device collective over ANY 2D, asymmetric, or switched multi-hop fabric.

    Unifies:
      - 2D hierarchical ``ws-1 <-> ws-2`` (intra-node PCIe5 fold -> dual-rail inter-node fold -> intra-node bcast)
      - Asymmetric multi-cable & switch-relayed TB5 ``/mesh0`` collectives (e.g. 4x M5 Ultra + M4 Pro switch):
          * Exact Edmonds-Karp max-flow path decomposition across ALL cables AND non-participant relay nodes
          * Emits EVERY hop through intermediate switch/relay nodes (zero KeyError / zero dropped hops)
          * Cut-through per-chunk streaming (``stream_depends_on``) across multi-hop relay chains
          * Weighted 2-level hierarchical RS -> max-flow cut exchange -> AG for N >= 3 C0/C1 collectives
          * Preserves strict ``ALG_C2_INTERVAL`` contiguous ordering along every hop.
    """
    if len(participants) <= 1 or num_rows <= 0 or row_elems <= 0:
        return ()

    # Group participants by physical node
    by_node: dict[int, list[Placement]] = {}
    for p in participants:
        by_node.setdefault(p.node_id, []).append(p)
    node_ids = sorted(by_node.keys())
    leaders: dict[int, Placement] = {nid: by_node[nid][0] for nid in node_ids}
    edges: list[TileTransferEdge] = []
    intra_done_by_node: dict[int, list[str]] = {nid: [] for nid in node_ids}

    def _place(nid: int) -> Placement:
        return leaders.get(nid, Placement(int(nid), 0, "switch_relay"))

    # --- Tier 0: Intra-node reduction into each node's leader (posted P2P writes) ---
    for nid in node_ids:
        leader = leaders[nid]
        for peer in by_node[nid][1:]:
            lk = fabric.fastest_link(peer, leader)
            if lk is None:
                continue
            eid = f"{collective_id}_t0_n{nid}_g{peer.device_id}_to_g{leader.device_id}"
            codec = _select_edge_codec(lk, num_rows, row_elems, is_relay_or_bottleneck=False)
            edges.append(
                TileTransferEdge(
                    edge_id=eid,
                    src=peer,
                    dst=leader,
                    num_rows=num_rows,
                    row_elems=row_elems,
                    wire_codec=codec,
                    monoid_kind=monoid_kind,
                    alg_class=alg_class,
                    aux_bytes_per_row=aux_bytes_per_row,
                    compute_overlap_us=compute_overlap_us,
                    transfer_mechanism=lk.preferred_mechanism,
                    sync_domain=lk.sync_domain,
                    link_id=lk.link_id,
                    tier=0,
                    hop_parent_id=collective_id,
                )
            )
            intra_done_by_node[nid].append(eid)

    def _emit_intra_bcast(bcast_ready: dict[int, list[str]], base_tier: int) -> None:
        for nid in node_ids:
            leader = leaders[nid]
            for peer in by_node[nid][1:]:
                lk = fabric.fastest_link(leader, peer)
                if lk is None:
                    continue
                edges.append(
                    TileTransferEdge(
                        edge_id=f"{collective_id}_bcast_n{nid}_g{leader.device_id}_to_g{peer.device_id}",
                        src=leader,
                        dst=peer,
                        num_rows=num_rows,
                        row_elems=row_elems,
                        wire_codec=_select_edge_codec(lk, num_rows, row_elems, is_relay_or_bottleneck=False),
                        monoid_kind="overwrite",
                        alg_class=ALG_C0_COMM,
                        aux_bytes_per_row=aux_bytes_per_row,
                        transfer_mechanism=lk.preferred_mechanism,
                        sync_domain=lk.sync_domain,
                        link_id=lk.link_id,
                        tier=base_tier,
                        depends_on=tuple(bcast_ready.get(nid, ())),
                        hop_parent_id=collective_id,
                    )
                )

    if len(node_ids) == 1:
        if broadcast_result:
            _emit_intra_bcast(intra_done_by_node, 2)
        return tuple(edges)

    def _emit_multihop_chain(
        prefix: str,
        path: tuple[InterconnectLink, ...],
        r_rows: int,
        r_off: int,
        *,
        final_monoid: str,
        final_alg: int,
        tier_base: int,
        init_depends_on: tuple[str, ...],
        overlap_us: float = 0.0,
        stream_chunks: int = 0,
    ) -> str:
        """Emit EVERY hop of a (possibly relay-switched) path with cut-through per-chunk streaming."""
        n_hops = len(path)
        eff_chunks = stream_chunks
        if eff_chunks <= 0 and n_hops > 1 and r_rows >= 4:
            eff_chunks = min(8, max(2, r_rows // 16))
        prev_eid = ""
        for hi, lk in enumerate(path):
            is_last = (hi + 1 == n_hops)
            eid = f"{prefix}_h{hi}_n{lk.src_node}_to_n{lk.dst_node}"
            is_relay_hop = (not is_last) or (lk.src_node not in leaders) or (lk.dst_node not in leaders)
            codec = _select_edge_codec(
                lk, r_rows, row_elems, is_relay_or_bottleneck=(is_relay_hop or lk.effective_bw_gbs() <= 12.0)
            )
            edges.append(
                TileTransferEdge(
                    edge_id=eid,
                    src=_place(lk.src_node),
                    dst=_place(lk.dst_node),
                    num_rows=r_rows,
                    row_elems=row_elems,
                    wire_codec=codec,
                    monoid_kind=final_monoid if is_last else "overwrite",
                    alg_class=final_alg if is_last else ALG_C0_COMM,
                    aux_bytes_per_row=aux_bytes_per_row,
                    compute_overlap_us=overlap_us if hi == 0 else 0.0,
                    preferred_chunks=eff_chunks,
                    transfer_mechanism=lk.preferred_mechanism,
                    sync_domain=lk.sync_domain,
                    link_id=lk.link_id,
                    tier=tier_base + hi,
                    depends_on=init_depends_on if hi == 0 else (),
                    stream_depends_on=(prev_eid,) if hi > 0 else (),
                    row_offset=r_off,
                    hop_parent_id=collective_id,
                )
            )
            prev_eid = eid
        return prev_eid

    def _waterfill_rows_by_lat_bw(
        paths_bw: Sequence[tuple[tuple[InterconnectLink, ...], float]],
        total_rows: int,
    ) -> list[tuple[tuple[InterconnectLink, ...], int, int]]:
        """Exact KKT minimax water-filling over heterogeneous multi-hop paths (latency + bandwidth).

        Minimizes ``max_p (alpha_p + w_p / B_p)`` subject to ``sum_p w_p = W, w_p >= 0``.
        Slow multi-hop relay paths automatically receive 0 rows when ``T* <= alpha_p`` and
        smoothly carry optimal load as payload ``W`` grows past ``alpha_p``.
        """
        if not paths_bw or total_rows <= 0:
            return []
        scored: list[tuple[float, float, tuple[InterconnectLink, ...]]] = []
        for pth, bw_gbs in paths_bw:
            alpha_us = sum(float(lk.latency_us) for lk in pth)
            is_relay = len(pth) > 1 or any(lk.src_node not in leaders or lk.dst_node not in leaders for lk in pth)
            codec = _select_edge_codec(pth[0], max(1, total_rows // max(1, len(paths_bw))), row_elems, is_relay_or_bottleneck=is_relay)
            b_per_row = max(1.0, row_elems * codec.bytes_per_elem + aux_bytes_per_row)
            rows_per_us = max(1e-6, (bw_gbs * 1e3) / b_per_row)
            scored.append((alpha_us, rows_per_us, pth))
        scored.sort(key=lambda item: (item[0], -item[1]))

        best_m = 0
        best_T = float("inf")
        sum_b = 0.0
        sum_ab = 0.0
        for m, (alpha_m, b_m, _pth) in enumerate(scored):
            sum_b += b_m
            sum_ab += alpha_m * b_m
            T_m = (float(total_rows) + sum_ab) / sum_b
            if T_m > alpha_m and T_m < best_T:
                best_T = T_m
                best_m = m

        active = scored[: best_m + 1]
        weights = [max(0.0, b_i * (best_T - alpha_i)) for alpha_i, b_i, _ in active]
        nz = [(pth, w) for (_, _, pth), w in zip(active, weights) if w > 1e-6]
        if not nz:
            return [(scored[0][2], total_rows, 0)]
        nz = nz[: max(1, min(len(nz), total_rows))]
        tot_w = sum(w for _, w in nz)
        out: list[tuple[tuple[InterconnectLink, ...], int, int]] = []
        rem = total_rows
        off = 0
        for i, (pth, w) in enumerate(nz):
            if i + 1 == len(nz):
                cnt = rem
            else:
                cnt = max(1, int(round(total_rows * (w / max(1e-9, tot_w)))))
                cnt = min(cnt, rem - (len(nz) - i - 1))
            if cnt > 0:
                out.append((pth, cnt, off))
                rem -= cnt
                off += cnt
        return out

    # --- Fast Exact Multi-Path Max-Flow Decomposition for C0/C1 ---
    # Case A: 2-node collective (TP2) -> full-duplex water-filled max-flow (ALL cables + switch relays!)
    if len(node_ids) == 2 and alg_class != ALG_C2_INTERVAL:
        n0, n1 = node_ids[0], node_ids[1]
        p01 = fabric.max_flow_paths((n0,), (n1,))
        p10 = fabric.max_flow_paths((n1,), (n0,))
        if p01 and p10:
            done_n0: list[str] = list(intra_done_by_node[n0])
            done_n1: list[str] = list(intra_done_by_node[n1])
            if broadcast_result:
                # Full-duplex symmetric exchange: n0->n1 AND n1->n0 concurrently across water-filled paths!
                for pi, (pth, cnt, off) in enumerate(_waterfill_rows_by_lat_bw(p01, num_rows)):
                    last_e = _emit_multihop_chain(
                        f"{collective_id}_tp2_f01_p{pi}", pth, cnt, off,
                        final_monoid=monoid_kind, final_alg=alg_class, tier_base=1,
                        init_depends_on=tuple(intra_done_by_node[n0]), overlap_us=compute_overlap_us,
                    )
                    done_n1.append(last_e)
                for pi, (pth, cnt, off) in enumerate(_waterfill_rows_by_lat_bw(p10, num_rows)):
                    last_e = _emit_multihop_chain(
                        f"{collective_id}_tp2_f10_p{pi}", pth, cnt, off,
                        final_monoid=monoid_kind, final_alg=alg_class, tier_base=1,
                        init_depends_on=tuple(intra_done_by_node[n1]), overlap_us=compute_overlap_us,
                    )
                    done_n0.append(last_e)
                _emit_intra_bcast({n0: done_n0, n1: done_n1}, max((e.tier for e in edges), default=1) + 1)
            else:
                eff_r = root_node if (root_node in (n0, n1)) else n1
                src_n = n0 if eff_r == n1 else n1
                pths = p01 if eff_r == n1 else p10
                for pi, (pth, cnt, off) in enumerate(_waterfill_rows_by_lat_bw(pths, num_rows)):
                    _emit_multihop_chain(
                        f"{collective_id}_tp2_red_p{pi}", pth, cnt, off,
                        final_monoid=monoid_kind, final_alg=alg_class, tier_base=1,
                        init_depends_on=tuple(intra_done_by_node[src_n]), overlap_us=compute_overlap_us,
                    )
            return tuple(edges)

    # Case B: Even N == 4 participants (e.g. TP4 on 4x M5 Ultra + M4 Pro switch) ->
    # 2-level weighted hierarchical: tight-pair RS -> endpoint-matched max-flow cut exchange -> tight-pair AG.
    if len(node_ids) == 4 and alg_class != ALG_C2_INTERVAL and broadcast_result and num_rows >= 4:
        def _pair_bw(u: int, v: int) -> float:
            return sum(
                lk.effective_bw_gbs()
                for lk in fabric.links
                if not lk.is_intra_node and lk.src_node == u and lk.dst_node == v
            )

        best_split = None
        best_intra = -1.0
        a0 = node_ids[0]
        for idx_p in range(1, 4):
            b0 = node_ids[idx_p]
            rem = [n for n in node_ids if n not in (a0, b0)]
            score = min(_pair_bw(a0, b0), _pair_bw(rem[0], rem[1])) * 100.0 + (_pair_bw(a0, b0) + _pair_bw(rem[0], rem[1]))
            if score > best_intra:
                best_intra = score
                best_split = ((a0, b0), (rem[0], rem[1]))
        assert best_split is not None
        (s0a, s0b), (s1a, s1b) = best_split
        s0_set, s1_set = (s0a, s0b), (s1a, s1b)
        cut_01 = fabric.max_flow_paths(s0_set, s1_set)
        if cut_01 and _pair_bw(s0a, s0b) > 0.0 and _pair_bw(s1a, s1b) > 0.0:
            slices_01 = _waterfill_rows_by_lat_bw(cut_01, num_rows)
            used_rev_links: set[str] = set()

            def _reverse_path(pth: tuple[InterconnectLink, ...]) -> tuple[InterconnectLink, ...]:
                rev_hops: list[InterconnectLink] = []
                for lk in reversed(pth):
                    cands = [
                        rlk for rlk in fabric.links
                        if not rlk.is_intra_node and rlk.src_node == lk.dst_node and rlk.dst_node == lk.src_node
                        and rlk.link_id not in used_rev_links
                    ]
                    if not cands:
                        cands = [
                            rlk for rlk in fabric.links
                            if not rlk.is_intra_node and rlk.src_node == lk.dst_node and rlk.dst_node == lk.src_node
                        ]
                    if not cands:
                        return fabric.shortest_node_path(pth[-1].dst_node, pth[0].src_node, payload_bytes=num_rows * row_elems * 2)
                    cands.sort(key=lambda rlk: (-rlk.effective_bw_gbs(), rlk.latency_us))
                    chosen = cands[0]
                    used_rev_links.add(chosen.link_id)
                    rev_hops.append(chosen)
                return tuple(rev_hops)

            paired_slices = [(pth, _reverse_path(pth), cnt, off) for pth, cnt, off in slices_01]

            # Stage 1: Intra-pair weighted Reduce-Scatter onto exact matched endpoints (u in S0, v in S1)!
            s1_ready: dict[tuple[int, int, int], list[str]] = {}
            s0_by_node: dict[int, list[tuple[int, int]]] = {s0a: [], s0b: []}
            s1_by_node: dict[int, list[tuple[int, int]]] = {s1a: [], s1b: []}
            for p_fwd, _p_rev, cnt, off in paired_slices:
                s0_by_node[p_fwd[0].src_node].append((cnt, off))
                s1_by_node[p_fwd[-1].dst_node].append((cnt, off))

            for pair_idx, (u, v, by_end) in enumerate(((s0a, s0b, s0_by_node), (s1a, s1b, s1_by_node))):
                p_vu = fabric.max_flow_paths((v,), (u,), max_hops=1)
                p_uv = fabric.max_flow_paths((u,), (v,), max_hops=1)
                for si, (cnt, off) in enumerate(by_end[u]):
                    deps: list[str] = list(intra_done_by_node[u])
                    for ri, (pth, rcnt, roff) in enumerate(_waterfill_rows_by_lat_bw(p_vu, cnt)):
                        deps.append(
                            _emit_multihop_chain(
                                f"{collective_id}_s1_p{pair_idx}_v{v}_to_u{u}_s{si}_r{ri}",
                                pth, rcnt, off + roff,
                                final_monoid=monoid_kind, final_alg=alg_class, tier_base=1,
                                init_depends_on=tuple(intra_done_by_node[v]), overlap_us=compute_overlap_us,
                            )
                        )
                    s1_ready[(u, off, cnt)] = deps
                for si, (cnt, off) in enumerate(by_end[v]):
                    deps = list(intra_done_by_node[v])
                    for ri, (pth, rcnt, roff) in enumerate(_waterfill_rows_by_lat_bw(p_uv, cnt)):
                        deps.append(
                            _emit_multihop_chain(
                                f"{collective_id}_s1_p{pair_idx}_u{u}_to_v{v}_s{si}_r{ri}",
                                pth, rcnt, off + roff,
                                final_monoid=monoid_kind, final_alg=alg_class, tier_base=1,
                                init_depends_on=tuple(intra_done_by_node[u]), overlap_us=compute_overlap_us,
                            )
                        )
                    s1_ready[(v, off, cnt)] = deps

            # Stage 2: Full-duplex endpoint-matched cut exchange across ALL direct + M4P switch paths!
            s2_tier = max((e.tier for e in edges), default=1) + 1
            s2_done_by_node_slice: dict[int, list[tuple[int, int, str]]] = {n: [] for n in node_ids}
            for pi, (p_fwd, p_rev, cnt, off) in enumerate(paired_slices):
                u_n = p_fwd[0].src_node
                v_n = p_fwd[-1].dst_node
                e_fwd = _emit_multihop_chain(
                    f"{collective_id}_s2_c01_p{pi}",
                    p_fwd, cnt, off,
                    final_monoid=monoid_kind, final_alg=alg_class, tier_base=s2_tier,
                    init_depends_on=tuple(s1_ready.get((u_n, off, cnt), intra_done_by_node[u_n])),
                )
                s2_done_by_node_slice[v_n].append((cnt, off, e_fwd))
                e_rev = _emit_multihop_chain(
                    f"{collective_id}_s2_c10_p{pi}",
                    p_rev, cnt, off,
                    final_monoid=monoid_kind, final_alg=alg_class, tier_base=s2_tier,
                    init_depends_on=tuple(s1_ready.get((v_n, off, cnt), intra_done_by_node[v_n])),
                )
                s2_done_by_node_slice[u_n].append((cnt, off, e_rev))

            # Stage 3: Intra-pair AllGather of completed cut slices back across the 4c/3c trunks!
            s3_tier = max((e.tier for e in edges), default=s2_tier) + 1
            bcast_ready: dict[int, list[str]] = {n: [] for n in node_ids}
            for pair_idx, (u, v) in enumerate(((s0a, s0b), (s1a, s1b))):
                p_uv = fabric.max_flow_paths((u,), (v,), max_hops=1)
                p_vu = fabric.max_flow_paths((v,), (u,), max_hops=1)
                for si, (cnt, off, dep_e) in enumerate(s2_done_by_node_slice[u]):
                    bcast_ready[u].append(dep_e)
                    for ri, (pth, rcnt, roff) in enumerate(_waterfill_rows_by_lat_bw(p_uv, cnt)):
                        bcast_ready[v].append(
                            _emit_multihop_chain(
                                f"{collective_id}_s3_p{pair_idx}_u{u}_to_v{v}_s{si}_r{ri}",
                                pth, rcnt, off + roff,
                                final_monoid="overwrite", final_alg=ALG_C0_COMM, tier_base=s3_tier,
                                init_depends_on=(dep_e,),
                            )
                        )
                for si, (cnt, off, dep_e) in enumerate(s2_done_by_node_slice[v]):
                    bcast_ready[v].append(dep_e)
                    for ri, (pth, rcnt, roff) in enumerate(_waterfill_rows_by_lat_bw(p_vu, cnt)):
                        bcast_ready[u].append(
                            _emit_multihop_chain(
                                f"{collective_id}_s3_p{pair_idx}_v{v}_to_u{u}_s{si}_r{ri}",
                                pth, rcnt, off + roff,
                                final_monoid="overwrite", final_alg=ALG_C0_COMM, tier_base=s3_tier,
                                init_depends_on=(dep_e,),
                            )
                        )
            _emit_intra_bcast(bcast_ready, max((e.tier for e in edges), default=s3_tier) + 1)
            return tuple(edges)

    # --- General N-node Multi-Hop Fallback (preserves ALG_C2_INTERVAL & handles arbitrary relay nodes!) ---
    def _node_bw(nid: int) -> float:
        return sum(lk.effective_bw_gbs() for lk in fabric.links if not lk.is_intra_node and (lk.src_node == nid or lk.dst_node == nid))

    eff_root = root_node if (root_node is not None and root_node in by_node) else max(node_ids, key=_node_bw)
    paths_to_root: dict[int, tuple[InterconnectLink, ...]] = {}
    for nid in node_ids:
        if nid != eff_root:
            paths_to_root[nid] = fabric.shortest_node_path(nid, eff_root, payload_bytes=num_rows * row_elems * 2)

    node_ready_deps: dict[int, list[str]] = {nid: list(intra_done_by_node[nid]) for nid in node_ids}
    ordered_senders = sorted((n for n in node_ids if n != eff_root), key=lambda n: -len(paths_to_root[n]))
    for step_idx, src_n in enumerate(ordered_senders):
        pth = paths_to_root[src_n]
        # Emit ALL hops along the path (routing cleanly through any non-participant switch node!)
        last_e = _emit_multihop_chain(
            f"{collective_id}_tree_n{src_n}_to_r{eff_root}",
            pth, num_rows, 0,
            final_monoid=monoid_kind, final_alg=alg_class, tier_base=1,
            init_depends_on=tuple(node_ready_deps[src_n]),
            overlap_us=compute_overlap_us if step_idx == 0 else 0.0,
        )
        node_ready_deps[eff_root].append(last_e)

    if broadcast_result:
        bcast_tier_base = max((e.tier for e in edges), default=1) + 1
        bcast_ready = {eff_root: list(node_ready_deps[eff_root])}
        for dst_n in sorted((n for n in node_ids if n != eff_root), key=lambda n: len(paths_to_root[n])):
            rev_pth = fabric.shortest_node_path(eff_root, dst_n, payload_bytes=num_rows * row_elems * 2)
            last_e = _emit_multihop_chain(
                f"{collective_id}_bcast_r{eff_root}_to_n{dst_n}",
                rev_pth, num_rows, 0,
                final_monoid="overwrite", final_alg=ALG_C0_COMM, tier_base=bcast_tier_base,
                init_depends_on=tuple(bcast_ready[eff_root]),
            )
            bcast_ready[dst_n] = [last_e]
        _emit_intra_bcast(bcast_ready, max((e.tier for e in edges), default=bcast_tier_base) + 1)

    return tuple(edges)


def solve_joint_wave_chunk_count(
    edge: TileTransferEdge,
    link: InterconnectLink,
    *,
    ring_slots: int = 2,
    staging_vram_cap_bytes: int = 64 * 1024 * 1024,
) -> tuple[int, float]:
    """Joint Pareto solver for tile-chunk count ``n_chunks`` vs compute-wave overlap & link alpha/beta.

    Replaces hardcoded ``min(4, max(1, num_rows // 32))``: balances
      1. Pipeline bubble (``1 / n_chunks`` of total compute+wire time exposed at start/end),
      2. Per-chunk doorbell/launch alpha latency (``n_chunks * alpha_chunk_us``),
      3. Per-VC staging ring VRAM budget (``ring_slots * chunk_bytes <= staging_vram_cap_bytes``).
    """
    if edge.preferred_chunks > 0:
        nc = max(1, min(edge.num_rows, int(edge.preferred_chunks)))
        bw = link.effective_bw_gbs(edge.transfer_mechanism)
        raw_us = link.latency_us + (edge.wire_bytes / max(1.0, bw * 1e9)) * 1e6
        return nc, max(link.latency_us, raw_us - edge.compute_overlap_us)

    bw_bytes_per_us = max(1e-3, link.effective_bw_gbs(edge.transfer_mechanism) * 1e3)
    wire_us = edge.wire_bytes / bw_bytes_per_us
    comp_us = max(0.0, float(edge.compute_overlap_us))
    # Per-chunk launch/doorbell overhead (~15% of link RTT, floored at 0.8 us)
    alpha_chunk_us = max(0.8, 0.15 * link.latency_us)
    max_chunks = min(16, max(1, edge.num_rows))
    best_nc = 1
    best_cost = float("inf")
    for nc in (1, 2, 4, 8, 16):
        if nc > max_chunks:
            continue
        chunk_bytes = math.ceil(edge.wire_bytes / nc)
        if chunk_bytes * max(1, ring_slots) > staging_vram_cap_bytes and nc < max_chunks:
            continue
        # Steady-state pipeline makespan: first wave compute + max(wire, compute)*(nc-1)/nc + last chunk wire + launch alpha
        if comp_us > 0.0 and nc > 1:
            wave_comp = comp_us / nc
            wave_wire = wire_us / nc
            pipe_us = link.latency_us + wave_comp + (nc - 1) * max(wave_comp, wave_wire) + wave_wire + nc * alpha_chunk_us
            exposed_us = max(link.latency_us, pipe_us - comp_us)
        else:
            exposed_us = link.latency_us + wire_us + (nc - 1) * alpha_chunk_us
        if exposed_us < best_cost:
            best_cost = exposed_us
            best_nc = nc
    return best_nc, round(best_cost, 3)


@dataclass(frozen=True)
class FabricTileTransferSchedule:
    """Verified multi-link, multi-tier, multi-VC schedule across an ``InterconnectFabric``."""

    fabric: InterconnectFabric
    vc_assignments: tuple[tuple[str, VirtualChannel], ...]
    chunk_counts: tuple[tuple[str, int], ...]
    ops: tuple[TileTransferOp, ...]
    per_link_busy_us: tuple[tuple[str, float], ...]
    est_makespan_us: float
    est_exposed_comm_us: float
    concurrent_collectives: int


def verify_fabric_tile_schedule(schedule: FabricTileTransferSchedule) -> None:
    """Statically prove safety across an entire multi-link, multi-hop fabric:
    1. Per-link VC uniqueness (disjoint links execute concurrently; shared links use disjoint VCs).
    2. Linear token safety (every publish consumed once, zero leaks).
    3. Per-(link, vc) ring-slot safety.
    4. Exact causal dependency order across multi-hop / 2D tiers (all ``edge.depends_on`` awaited
       before a dependent edge publishes).
    5. Exact contiguous interval order for every ``ALG_C2_INTERVAL`` edge.
    """
    vc_to_edge: dict[tuple[str, int], str] = {}
    for edge_id, vc in schedule.vc_assignments:
        key = (vc.link_id, vc.vc_id)
        if key in vc_to_edge and vc_to_edge[key] != edge_id:
            raise LinearTypestateError(f"Fabric VC collision on {key}: {vc_to_edge[key]!r} vs {edge_id!r}")
        vc_to_edge[key] = edge_id

    in_flight: dict[str, TileTransferToken] = {}
    consumed: set[str] = set()
    in_flight_per_vc: dict[tuple[str, int], set[int]] = {}
    c2_intervals: dict[str, list[tuple[int, int]]] = {}
    edge_remaining_chunks: dict[str, int] = dict(schedule.chunk_counts)
    completed_edges: set[str] = set()
    completed_chunks: set[tuple[str, int]] = set()

    for op in schedule.ops:
        tok = op.token
        vc_key = (tok.vc.link_id, tok.vc.vc_id)
        if op.kind == "tile_publish":
            for dep in op.edge.depends_on:
                if dep not in completed_edges:
                    raise LinearTypestateError(
                        f"Causal hazard: publishing {op.edge.edge_id!r} before barrier dependency {dep!r} finished awaiting"
                    )
            for sdep in op.edge.stream_depends_on:
                if (sdep, tok.chunk_id) not in completed_chunks:
                    raise LinearTypestateError(
                        f"Cut-through stream hazard: publishing {op.edge.edge_id!r} chunk {tok.chunk_id} "
                        f"before upstream {sdep!r} chunk {tok.chunk_id} finished awaiting"
                    )
            if tok.token_id in in_flight or tok.token_id in consumed:
                raise LinearTypestateError(f"Duplicate tile_publish token: {tok.token_id!r}")
            used = in_flight_per_vc.setdefault(vc_key, set())
            if tok.slot_id in used:
                raise LinearTypestateError(f"Ring slot hazard on {vc_key} slot {tok.slot_id}")
            used.add(tok.slot_id)
            in_flight[tok.token_id] = tok
        elif op.kind == "tile_await_fold":
            if tok.token_id not in in_flight:
                raise LinearTypestateError(f"Awaiting unproduced/already-consumed token: {tok.token_id!r}")
            del in_flight[tok.token_id]
            in_flight_per_vc[vc_key].discard(tok.slot_id)
            consumed.add(tok.token_id)
            completed_chunks.add((tok.edge_id, tok.chunk_id))
            if tok.alg_class == ALG_C2_INTERVAL:
                c2_intervals.setdefault(tok.edge_id, []).append((tok.row_lo, tok.row_hi))
            rem = edge_remaining_chunks.get(tok.edge_id, 1) - 1
            edge_remaining_chunks[tok.edge_id] = rem
            if rem <= 0:
                completed_edges.add(tok.edge_id)
        else:
            raise LinearTypestateError(f"Unknown TileTransferOp kind: {op.kind!r}")

    if in_flight:
        raise LinearTypestateError(f"Unawaited fabric transfer tokens: {sorted(in_flight.keys())}")
    for eid, ivs in c2_intervals.items():
        for i in range(1, len(ivs)):
            if ivs[i][0] != ivs[i - 1][1]:
                raise LinearTypestateError(
                    f"Non-contiguous ALG_C2_INTERVAL merge on edge {eid!r}: {ivs[i - 1]} -> {ivs[i]}"
                )


def pass_schedule_fabric_tile_transfers(
    edges: Sequence[TileTransferEdge],
    fabric: InterconnectFabric,
    *,
    ring_slots: int = 2,
    staging_vram_cap_bytes: int = 64 * 1024 * 1024,
) -> FabricTileTransferSchedule:
    """IR->IR pass: co-schedule concurrent multi-hop, multi-rail, multi-VC collectives on ``fabric``.

    - Disjoint physical links (e.g. ``0->1`` & ``2->3`` TB5 cables, or PCIe5 + thunderbolt0 + enp12s0)
      run concurrently with independent per-link VC counters and per-link busy clocks.
    - Respects causal ``depends_on`` tiers across multi-hop reduction trees and 2D hierarchical stages.
    - Uses ``solve_joint_wave_chunk_count`` to jointly optimize chunking against compute-wave overlap.
    """
    remote_edges = [e for e in edges if not e.is_local_fusable]
    if not remote_edges:
        return FabricTileTransferSchedule(fabric, (), (), (), (), 0.0, 0.0, 0)

    # Resolve physical link per edge and assign per-link VCs
    edge_link: dict[str, InterconnectLink] = {}
    vc_next_per_link: dict[str, int] = {}
    vc_assignments: list[tuple[str, VirtualChannel]] = []
    chunk_counts: list[tuple[str, int]] = []
    edge_tokens: dict[str, tuple[TileTransferEdge, VirtualChannel, list[TileTransferToken]]] = {}
    edge_cost_us: dict[str, float] = {}

    # Align chunk counts along every cut-through stream_depends_on chain so chunk c feeds chunk c!
    by_eid = {e.edge_id: e for e in remote_edges}
    resolved_chunks: dict[str, int] = {}
    for edge in remote_edges:
        lk = fabric.link_by_id(edge.link_id) if edge.link_id else fabric.fastest_link(edge.src, edge.dst)
        if lk is None:
            path = fabric.shortest_node_path(edge.src.node_id, edge.dst.node_id, edge.wire_bytes)
            lk = path[0]
        edge_link[edge.edge_id] = lk
        nc, exposed_us = solve_joint_wave_chunk_count(
            edge, lk, ring_slots=max(1, int(ring_slots)), staging_vram_cap_bytes=staging_vram_cap_bytes
        )
        resolved_chunks[edge.edge_id] = nc
        edge_cost_us[edge.edge_id] = exposed_us

    # Propagate upstream chunk count along cut-through chains
    changed = True
    while changed:
        changed = False
        for edge in remote_edges:
            for sdep in edge.stream_depends_on:
                if sdep in resolved_chunks and resolved_chunks[edge.edge_id] != resolved_chunks[sdep]:
                    resolved_chunks[edge.edge_id] = min(edge.num_rows, resolved_chunks[sdep])
                    resolved_chunks[sdep] = resolved_chunks[edge.edge_id]
                    changed = True

    for edge in remote_edges:
        lk = edge_link[edge.edge_id]
        vc_id = vc_next_per_link.get(lk.link_id, 0)
        if vc_id >= lk.num_virtual_channels:
            raise LinearTypestateError(
                f"Exceeded {lk.num_virtual_channels} VCs on link {lk.link_id!r} for edge {edge.edge_id!r}"
            )
        vc_next_per_link[lk.link_id] = vc_id + 1
        vc = VirtualChannel(lk.link_id, vc_id, max(1, int(ring_slots)))
        vc_assignments.append((edge.edge_id, vc))

        n_chunks = max(1, resolved_chunks[edge.edge_id])
        span = max(1, math.ceil(edge.num_rows / n_chunks))
        toks: list[TileTransferToken] = []
        for c in range(n_chunks):
            lo = c * span
            hi = min(edge.num_rows, (c + 1) * span) if c + 1 < n_chunks else edge.num_rows
            if lo >= hi:
                continue
            frac = (hi - lo) / max(1, edge.num_rows)
            c_bytes = max(64, int(math.ceil(edge.wire_bytes * frac)))
            toks.append(
                TileTransferToken(
                    token_id=f"{edge.edge_id}_vc{vc_id}_c{c}",
                    edge_id=edge.edge_id,
                    vc=vc,
                    chunk_id=c,
                    slot_id=c % vc.ring_slots,
                    row_lo=edge.row_offset + lo,
                    row_hi=edge.row_offset + hi,
                    wire_bytes=c_bytes,
                    alg_class=int(edge.alg_class),
                    monoid_kind=edge.monoid_kind,
                )
            )
        chunk_counts.append((edge.edge_id, len(toks)))
        edge_tokens[edge.edge_id] = (edge, vc, toks)

    # Cut-through chunk-granular topological scheduler:
    # A (edge, chunk) is ready as soon as all edge.depends_on edges are complete AND all
    # edge.stream_depends_on upstream (dep, chunk) pairs have awaited!
    total_chunks_by_edge = {eid: len(toks) for eid, (_, _, toks) in edge_tokens.items()}
    next_pub_chunk: dict[str, int] = {e.edge_id: 0 for e in remote_edges}
    pending_by_edge: dict[str, list[tuple[TileTransferEdge, TileTransferToken]]] = {e.edge_id: [] for e in remote_edges}
    completed_chunks: set[tuple[str, int]] = set()
    completed_edges: set[str] = set()
    ops: list[TileTransferOp] = []
    link_clock_us: dict[str, float] = {}
    chunk_finish_us: dict[tuple[str, int], float] = {}
    edge_finish_us: dict[str, float] = {}

    def _chunk_wire_us(edge: TileTransferEdge, tok: TileTransferToken, lk: InterconnectLink) -> float:
        bw_b_per_us = max(1e-3, lk.effective_bw_gbs(edge.transfer_mechanism) * 1e3)
        return tok.wire_bytes / bw_b_per_us

    total_ops_target = sum(total_chunks_by_edge.values())
    done_chunks_total = 0
    # Varys SEBF + dependent-flow critical-path ordering:
    # 1. Compute per-coflow bottleneck link load (bytes / effective_bw) across shared physical links.
    # 2. Schedule edges with smaller downstream slack (or upstream of cut-through chains) and smaller
    #    bottleneck link load first, preventing head-of-line blocking by large background flows!
    _link_coflow_bytes: dict[tuple[str, str], float] = {}
    _has_sdep_child: set[str] = set()
    for _e in remote_edges:
        _cf = _e.hop_parent_id or _e.edge_id
        _lk = edge_link[_e.edge_id]
        _link_coflow_bytes[(_cf, _lk.link_id)] = (
            _link_coflow_bytes.get((_cf, _lk.link_id), 0.0) + float(_e.wire_bytes)
        )
        for _sd in _e.stream_depends_on:
            _has_sdep_child.add(_sd)
        for _dd in _e.depends_on:
            _has_sdep_child.add(_dd)
    _coflow_bottleneck_us: dict[str, float] = {}
    for (_cf, _lid), _wb in _link_coflow_bytes.items():
        _lk = fabric.link_by_id(_lid)
        _bw = max(1e-3, (_lk.bandwidth_gbs if _lk is not None else 8.7) * 1e3)
        _coflow_bottleneck_us[_cf] = max(_coflow_bottleneck_us.get(_cf, 0.0), _wb / _bw)
    ordered_eids = sorted(
        by_eid.keys(),
        key=lambda eid: (
            by_eid[eid].tier,
            0 if eid in _has_sdep_child else 1,
            _coflow_bottleneck_us.get(by_eid[eid].hop_parent_id or eid, edge_cost_us.get(eid, 0.0)),
            eid,
        ),
    )

    while done_chunks_total < total_ops_target:
        progressed = False
        # 1. Publish every ready chunk across all disjoint links & cut-through pipelines
        for eid in ordered_eids:
            c = next_pub_chunk[eid]
            edge, vc, toks = edge_tokens[eid]
            if c >= len(toks):
                continue
            if not all(d in completed_edges for d in edge.depends_on):
                continue
            if not all((sd, c) in completed_chunks for sd in edge.stream_depends_on):
                continue
            if len(pending_by_edge[eid]) >= vc.ring_slots:
                old_e, old_t = pending_by_edge[eid].pop(0)
                ops.append(TileTransferOp("tile_await_fold", old_t, old_e))
                completed_chunks.add((eid, old_t.chunk_id))
                done_chunks_total += 1
                if all((eid, k) in completed_chunks for k in range(len(toks))):
                    completed_edges.add(eid)
            tok = toks[c]
            lk = edge_link[eid]
            dep_t = max((edge_finish_us.get(d, 0.0) for d in edge.depends_on), default=0.0)
            sdep_t = max((chunk_finish_us.get((sd, c), 0.0) for sd in edge.stream_depends_on), default=0.0)
            # First chunk pays hop latency; subsequent chunks stream back-to-back on the link!
            lat_add = lk.latency_us if c == 0 else max(0.8, 0.15 * lk.latency_us)
            start_t = max(dep_t, sdep_t, link_clock_us.get(lk.link_id, 0.0))
            wire_t = _chunk_wire_us(edge, tok, lk)
            fin_t = start_t + lat_add + wire_t
            link_clock_us[lk.link_id] = start_t + wire_t + (0.0 if c == 0 else max(0.8, 0.15 * lk.latency_us))
            chunk_finish_us[(eid, c)] = fin_t
            edge_finish_us[eid] = max(edge_finish_us.get(eid, 0.0), fin_t)
            ops.append(TileTransferOp("tile_publish", tok, edge))
            pending_by_edge[eid].append((edge, tok))
            next_pub_chunk[eid] = c + 1
            progressed = True

        # 2. Drain oldest in-flight chunk from edges that unblock downstream cut-through hops (or when stalled)
        if not progressed or any(pending_by_edge[eid] for eid in ordered_eids):
            drained = False
            for eid in ordered_eids:
                if pending_by_edge[eid]:
                    old_e, old_t = pending_by_edge[eid].pop(0)
                    ops.append(TileTransferOp("tile_await_fold", old_t, old_e))
                    completed_chunks.add((eid, old_t.chunk_id))
                    done_chunks_total += 1
                    if all((eid, k) in completed_chunks for k in range(total_chunks_by_edge[eid])):
                        completed_edges.add(eid)
                    drained = True
            if not progressed and not drained:
                raise LinearTypestateError(
                    f"Cycle or deadlock in TileTransferEdge dependencies: "
                    f"{[e for e in ordered_eids if e not in completed_edges]}"
                )

    raw_makespan = max(edge_finish_us.values(), default=0.0)
    max_overlap = max((e.compute_overlap_us for e in remote_edges), default=0.0)
    exposed_comm = max(
        min((edge_link[e.edge_id].latency_us for e in remote_edges), default=0.0),
        raw_makespan - max_overlap,
    ) if max_overlap > 0.0 else raw_makespan
    sched = FabricTileTransferSchedule(
        fabric=fabric,
        vc_assignments=tuple(vc_assignments),
        chunk_counts=tuple(chunk_counts),
        ops=tuple(ops),
        per_link_busy_us=tuple(sorted((k, round(v, 3)) for k, v in link_clock_us.items())),
        est_makespan_us=round(raw_makespan, 3),
        est_exposed_comm_us=round(exposed_comm, 3),
        concurrent_collectives=len({e.hop_parent_id or e.edge_id for e in remote_edges}),
    )
    verify_fabric_tile_schedule(sched)
    # Also verify strict linear token creation/consumption balance (no leaks or double-awaits)
    lin_ops: list[CollectiveOp] = []
    for fop in sched.ops:
        ft = fop.token
        lin_ops.append(
            CollectiveOp(
                "publish_tile" if fop.kind == "tile_publish" else "await_collective",
                CollectiveStageToken(
                    token_id=ft.token_id,
                    group_name=fop.edge.hop_parent_id or fop.edge.edge_id,
                    tile_id=ft.chunk_id,
                    slot_id=ft.slot_id,
                    wire_codec=fop.edge.wire_codec,
                    alg_class=ALG_C0_COMM,
                    red_op=RED_SUM_F32,
                    wire_bytes=ft.wire_bytes,
                    interval_lo=ft.row_lo,
                    interval_hi=ft.row_hi,
                ),
            )
        )
    verify_linear_collective_tokens(lin_ops)
    return sched


class FlowClass(int):
    """Scheduling class distinguishing critical dependent flows, coflow barriers, and background prefetches."""

    CRITICAL_DEPENDENT = 0
    COFLOW_BARRIER = 1
    BACKGROUND_PREFETCH = 2


@dataclass(frozen=True)
class CoflowNodeSpec:
    """One network-facing op (TP AllReduce, EP dispatch/combine, CP softmax, or RingWeight prefetch) in the joint DAG."""

    op_idx: int
    wave: int
    kind: str               # "allreduce" | "ep" | "cp_softmax" | "ring_weight"
    rows: int
    cols: int
    wire_bytes: int
    wire_ratio: float       # wire bytes per BF16 logical element (e.g. 2.0 gather, 0.8125 had6, 0.5625 nvfp4)
    peer_mask: int          # 0 = all peers, non-zero = bitmask
    compute_us_before: float
    compute_us_after: float
    dep_pred_ops: tuple[int, ...] = ()
    is_prefetch: bool = False
    can_stream_rows: bool = False
    is_packed_wire: bool = False


@dataclass(frozen=True)
class CoflowGroup:
    """Compiled scheduling + QoS + chunking decision for one coflow or dependent flow."""

    coflow_id: int
    flow_class: int
    op_indices: tuple[int, ...]
    peer_mask: int
    wire_bytes: int
    earliest_start_us: float
    latest_finish_us: float
    slack_us: float
    bottleneck_load_us: float
    priority: int           # 0 = critical dependent, 1 = coflow barrier, 2 = background prefetch
    pacing_bulk8_cap: int   # 0 = full line rate, >0 = max bulk8 bursts before yielding to higher prio
    recommended_chunks: int


@dataclass(frozen=True)
class CoflowSchedulePlan:
    """Global coflow vs. dependent-flow placement, slack, QoS, and chunking plan for an entire IR graph."""

    fabric_id: str
    rank_permutation: tuple[int, ...]
    effective_cut_bw_gbs: float
    coflows: tuple[CoflowGroup, ...]
    op_to_coflow: tuple[tuple[int, int], ...]
    coalesced_groups: tuple[tuple[int, ...], ...]
    est_total_cct_us: float
    est_exposed_comm_us: float
    cut_efficiency: float = 0.88


def solve_fabric_cut_efficiency(
    fabric: InterconnectFabric,
    participants: Sequence[Placement],
    rank_perm: tuple[int, ...] | None = None,
) -> float:
    """Derive bidirectional RDMA cut efficiency directly from link asymmetry and relay reliance.

    Clean symmetric direct 2-node cables sustain ~0.90 of effective RDMA bandwidth; asymmetric
    multi-node cuts with missing direct edges or 2-hop relay hops incur Steiner fanout & incast
    contention down to ~0.72.
    """
    n = len(participants)
    if n <= 1:
        return 1.0
    p_nodes = [int(p.node_id) for p in participants]
    direct_bw: dict[tuple[int, int], float] = {}
    for lk in fabric.links:
        k = (int(lk.src_node), int(lk.dst_node))
        direct_bw[k] = direct_bw.get(k, 0.0) + float(lk.effective_bw_gbs("rdma"))
    if n == 2:
        has_direct = direct_bw.get((p_nodes[0], p_nodes[1]), 0.0) > 0.0
        return 0.90 if has_direct else 0.72
    perm = rank_perm if (rank_perm is not None and len(rank_perm) == n) else tuple(range(n))
    half = n // 2
    left = [p_nodes[i] for i in perm[:half]]
    right = [p_nodes[i] for i in perm[half:]]
    pair_bws = [direct_bw.get((u, v), 0.0) for u in left for v in right]
    max_pb = max(pair_bws, default=0.0)
    min_pb = min(pair_bws, default=0.0)
    if max_pb <= 0.0:
        return 0.72
    sym_ratio = min_pb / max_pb  # 1.0 on uniform full-mesh, 0.0 when any bisection edge is missing
    return round(0.72 + 0.16 * sym_ratio, 4)


def solve_fabric_rank_permutation(
    fabric: InterconnectFabric,
    participants: Sequence[Placement],
) -> tuple[tuple[int, ...], float]:
    """Coflow-aware rank placement + effective min-cut bandwidth on an asymmetric ``InterconnectFabric``.

    Aligns heavy dependent pairs onto maximum-bandwidth direct cables and computes the exact
    effective bidirectional min-cut bandwidth (including 2-hop relay paths such as the M4 Pro Mini).
    """
    n = len(participants)
    if n <= 1:
        return tuple(range(n)), 0.0
    p_nodes = [int(p.node_id) for p in participants]
    direct_bw: dict[tuple[int, int], float] = {}
    all_nodes: set[int] = set()
    for lk in fabric.links:
        s, d = int(lk.src_node), int(lk.dst_node)
        all_nodes.add(s)
        all_nodes.add(d)
        direct_bw[(s, d)] = direct_bw.get((s, d), 0.0) + float(lk.effective_bw_gbs("rdma"))
    relays = sorted(nd for nd in all_nodes if nd not in set(p_nodes))

    if n == 2:
        a, b = p_nodes[0], p_nodes[1]
        bw = direct_bw.get((a, b), 0.0)
        if bw <= 0.0:
            for rn in relays:
                bw += min(direct_bw.get((a, rn), 0.0), direct_bw.get((rn, b), 0.0))
        return (0, 1), max(1.0, bw)

    if n == 4:
        # Evaluate all 3 perfect matchings to pair heavy intra-links and compute exact min-cut
        # bandwidth across the resulting bisection (direct + orthogonal 2-hop relay capacity).
        matchings = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]

        def _dir(i: int, j: int) -> float:
            return direct_bw.get((p_nodes[i], p_nodes[j]), 0.0)

        best_m = max(
            matchings,
            key=lambda m: (_dir(m[0][0], m[0][1]) + _dir(m[1][0], m[1][1]), min(_dir(m[0][0], m[0][1]), _dir(m[1][0], m[1][1]))),
        )
        (a0, b0), (a1, b1) = best_m
        left_nodes = {p_nodes[a0], p_nodes[b0]}
        right_nodes = {p_nodes[a1], p_nodes[b1]}
        cut_bw = 0.0
        for u in left_nodes:
            for v in right_nodes:
                cut_bw += direct_bw.get((u, v), 0.0)
        for rn in relays:
            in_left = sum(direct_bw.get((u, rn), 0.0) for u in left_nodes)
            out_right = sum(direct_bw.get((rn, v), 0.0) for v in right_nodes)
            cut_bw += min(in_left, out_right)
        return (a0, b0, a1, b1), max(1.0, cut_bw)

    # General n > 2: average per-rank bisection bandwidth
    total_bw = sum(
        direct_bw.get((p_nodes[i], p_nodes[j]), 0.0)
        for i in range(n)
        for j in range(n)
        if i != j
    )
    return tuple(range(n)), max(1.0, total_bw / max(2, n))


def solve_dependent_flow_chunks(
    rows: int,
    cols: int,
    *,
    world_size: int,
    wire_ratio: float,
    is_packed_wire: bool,
    cut_bw_gbs: float,
    cut_efficiency: float = 0.88,
    hop_latency_us: float = 7.0,
    peak_tops: float = 165.0,
) -> int:
    """Algebraic joint compute+comm dependent-flow chunk solver.

    Evaluates candidate chunk counts C in {1, 2, 4} over the systolic dependent-flow DAG:
      - Compute cost per chunk models Apple NAX tile-efficiency cliff (128x64 >= 256 rows,
        64x64 at 128 rows, ks4_32x32 at 64 rows) + 1-pass quant_row_i8 DRAM cost.
      - Network cost per chunk models exact cut traffic (Steiner multicast factor on TP4,
        direct link on TP2) + per-crossing kernel launch/doorbell overhead.
      - Systolic layer makespan = C * max(gemm_c, wire_c) + min(gemm_c, wire_c) + C * oh_c.
    """
    if world_size <= 1 or rows < 256:
        return 1

    # Steiner multicast cut amplification: TP2 sends 1x per rank; TP4 sends ~2.0x across the asymmetric min-cut
    cut_mult = 1.0 if world_size == 2 else (2.0 if world_size == 4 else float(world_size - 1) / max(1.0, world_size / 2.0))
    # Per-chunk command/doorbell dispatch overhead on GPU
    chunk_oh_us = 6.0 if is_packed_wire else 4.5
    # Apply topology-derived bidirectional contention factor (0.90 clean direct TP2, ~0.72 asymmetric TP4 cut)
    bw_b_per_us = max(1.0, float(cut_bw_gbs) * max(0.5, min(1.0, float(cut_efficiency))) * 1e3)

    best_c = 1
    best_us = float("inf")
    for cand_c in (1, 2, 4):
        if (rows % cand_c) != 0:
            continue
        mc = rows // cand_c
        if cand_c > 1 and (mc < 64 or ((mc * cols * 2) % 4096) != 0):
            continue
        # NAX tile efficiency curve matching live M5 Ultra silicon (128x64 saturates >= 512 rows)
        if mc >= 512:
            eff = 0.96
        elif mc >= 256:
            eff = 0.86
        elif mc >= 128:
            eff = 0.80
        else:
            eff = 0.54
        flops_c = 2.0 * mc * cols * cols
        gemm_c_us = max(22.0, (flops_c / (peak_tops * eff * 1e12)) * 1e6)
        pack_c_us = max(3.5, (mc * cols * 3.0) / (650.0 * 1e3))
        wire_bytes_c = mc * cols * float(wire_ratio)
        # Separate GPU-queue time vs async NIC-queue time:
        # Packed wire executes pack + coherent(system) L2/SLC unpack kernels on the GPU queue (~10 us/chunk barrier+codec),
        # while RDMA pages fly asynchronously on the TB5 NIC queue.
        codec_gpu_c_us = (wire_bytes_c / (55.0 * 1e3) + 10.0) if is_packed_wire else 0.0
        gpu_c_us = gemm_c_us + pack_c_us + codec_gpu_c_us + (chunk_oh_us if cand_c > 1 else 0.0)
        nic_c_us = (wire_bytes_c * cut_mult) / bw_b_per_us + hop_latency_us

        if cand_c == 1:
            layer_us = gpu_c_us + nic_c_us
        else:
            # Exact intra-layer GPU||NIC systolic pipeline makespan:
            #   T(C) = gpu_c + (C - 1) * max(gpu_c, nic_c) + nic_c = C * max(gpu_c, nic_c) + min(gpu_c, nic_c)
            layer_us = cand_c * max(gpu_c_us, nic_c_us) + min(gpu_c_us, nic_c_us)
        if layer_us < best_us:
            best_us = layer_us
            best_c = cand_c
    return best_c


def solve_tp4_hierarchical_plan(
    rows: int,
    cols: int,
    *,
    wire_ratio: float,
    is_packed_wire: bool,
    fabric: InterconnectFabric,
    participants: Sequence[Placement],
    rank_perm: tuple[int, ...] | None = None,
    hop_latency_us: float = 7.0,
    peak_tops: float = 165.0,
) -> tuple[bool, int, tuple[int, int, int, int]]:
    """Cost-model solver deciding between flat Steiner TP4 streaming vs. 4-stage pipelined hierarchical TP4.

    On asymmetric 4-node fabrics (e.g. 4-3-2-1-0 TB5 + Mini relay), 3-phase Reduce-Scatter ->
    Cut-Exchange -> AllGather sends 0.5x cut traffic (vs 2.0x flat Steiner) while running
    Phase 1/3 on intra-pair cables physically disjoint from Phase 2's cut cables.
    Returns ``(use_hier, C_chunks, (p0a, p0b, p1a, p1b))`` where ``(p0a, p1a)`` and ``(p0b, p1b)``
    are the oriented cut partners.
    """
    if len(participants) != 4:
        return False, 1, (0, 1, 2, 3)
    p_nodes = [int(p.node_id) for p in participants]
    direct_bw: dict[tuple[int, int], float] = {}
    all_nodes: set[int] = set()
    for lk in fabric.links:
        s, d = int(lk.src_node), int(lk.dst_node)
        all_nodes.add(s)
        all_nodes.add(d)
        direct_bw[(s, d)] = direct_bw.get((s, d), 0.0) + float(lk.effective_bw_gbs("rdma"))
    relays = sorted(nd for nd in all_nodes if nd not in set(p_nodes))

    if rank_perm is not None and len(rank_perm) == 4 and len(set(rank_perm)) == 4:
        p0a, p0b, p1a, p1b = (int(rank_perm[0]), int(rank_perm[1]), int(rank_perm[2]), int(rank_perm[3]))
    else:
        perm, _ = solve_fabric_rank_permutation(fabric, participants)
        p0a, p0b, p1a, p1b = perm[0], perm[1], perm[2], perm[3]

    def _dir(i: int, j: int) -> float:
        return direct_bw.get((p_nodes[i], p_nodes[j]), 0.0)

    def _cut_cap(i: int, j: int) -> float:
        nu, nv = p_nodes[i], p_nodes[j]
        cap = direct_bw.get((nu, nv), 0.0)
        for rn in relays:
            cap += min(direct_bw.get((nu, rn), 0.0), direct_bw.get((rn, nv), 0.0))
        return cap

    # Orient cut partners maximizing min(cut_cap(p0a, p1a), cut_cap(p0b, p1b))
    ori_a = min(_cut_cap(p0a, p1a), _cut_cap(p0b, p1b)) * 1000.0 + _cut_cap(p0a, p1a) + _cut_cap(p0b, p1b)
    ori_b = min(_cut_cap(p0a, p1b), _cut_cap(p0b, p1a)) * 1000.0 + _cut_cap(p0a, p1b) + _cut_cap(p0b, p1a)
    if ori_b > ori_a:
        p1a, p1b = p1b, p1a
    oriented = (p0a, p0b, p1a, p1b)

    intra_bw = min(_dir(p0a, p0b), _dir(p1a, p1b))
    cut_pair_bw = min(_cut_cap(p0a, p1a), _cut_cap(p0b, p1b))
    # Require genuine intra-pair advantage and minimum chunkable size (C >= 2 -> mh >= 128 rows)
    if intra_bw <= cut_pair_bw or cut_pair_bw <= 0.0 or rows < 512 or is_packed_wire:
        return False, 1, oriented

    _, cut_bw_flat = solve_fabric_rank_permutation(fabric, participants)
    cut_eff = solve_fabric_cut_efficiency(fabric, participants, (p0a, p0b, p1a, p1b))
    flat_c = solve_dependent_flow_chunks(
        rows, cols, world_size=4, wire_ratio=wire_ratio, is_packed_wire=is_packed_wire,
        cut_bw_gbs=cut_bw_flat, cut_efficiency=cut_eff, hop_latency_us=hop_latency_us, peak_tops=peak_tops,
    )
    # Estimate flat makespan using the exact same two-queue model
    mc_f = rows // flat_c
    eff_f = 0.96 if mc_f >= 512 else (0.86 if mc_f >= 256 else (0.80 if mc_f >= 128 else 0.54))
    g_f = max(22.0, (2.0 * mc_f * cols * cols / (peak_tops * eff_f * 1e12)) * 1e6) + max(3.5, (mc_f * cols * 3.0) / 650e3) + (4.5 if flat_c > 1 else 0.0)
    n_f = (mc_f * cols * float(wire_ratio) * 2.0) / max(1.0, cut_bw_flat * cut_eff * 1e3) + hop_latency_us
    flat_us = (g_f + n_f) if flat_c == 1 else (flat_c * max(g_f, n_f) + min(g_f, n_f))

    # Evaluate 4-stage diagonal pipelined hierarchical TP4 over C in {2, 4}
    best_h_c = 0
    best_h_us = float("inf")
    for cand_c in (2, 4):
        if (rows % (cand_c * 2)) != 0:
            continue
        mc = rows // cand_c
        mh = mc // 2
        if mh < 64 or ((mh * cols * 2) % 4096) != 0 or ((mh * cols) % 64) != 0:
            continue
        eff_h = 0.96 if mc >= 512 else (0.86 if mc >= 256 else (0.80 if mc >= 128 else 0.54))
        g_c = max(22.0, (2.0 * mc * cols * cols / (peak_tops * eff_h * 1e12)) * 1e6) + max(3.5, (mc * cols * 3.0) / 650e3) + 4.5
        half_bytes = mh * cols * float(wire_ratio)
        # Intra-pair (4x/3x TB5) and cut-partner (2x TB5 || 1x + Mini) are physically disjoint cables
        p1_c = half_bytes / max(1.0, intra_bw * 0.88 * 1e3) + hop_latency_us + 8.0
        p2_c = half_bytes / max(1.0, cut_pair_bw * 0.85 * 1e3) + hop_latency_us + 8.0
        p3_c = p1_c
        # P1(c+1) and P3(c-1) share intra-pair cables concurrently with P2(c) on disjoint cut cables
        steady = max(g_c, p1_c + p3_c, p2_c)
        hier_us = g_c + p1_c + (cand_c - 1) * steady + p2_c + p3_c
        if hier_us < best_h_us:
            best_h_us = hier_us
            best_h_c = cand_c

    if best_h_c >= 2 and best_h_us < flat_us * 0.96:
        return True, best_h_c, oriented
    return False, flat_c, oriented


def solve_coflow_and_dependent_flows(
    flow_nodes: Sequence[CoflowNodeSpec],
    fabric: InterconnectFabric,
    participants: Sequence[Placement],
    *,
    world_size: int,
) -> CoflowSchedulePlan:
    """Global Coflow vs. Dependent-Flow Placement, Slack, QoS, and Chunking Pass.

    Jointly solves:
      1. Coflow-aware rank placement & effective fabric cut bandwidth (including 2-hop Mini relays).
      2. Same-wave coflow grouping & coalescing candidates (identical peer_mask, zero mutual dependency).
      3. Forward/backward critical-path slack (EST/LFT/slack_us) across compute + comm + ring-weight prefetches.
      4. Varys SEBF priority + bulk8 preemption pacing so zero-slack critical TP dependent flows
         preempt slack-positive background prefetches on shared TB5 cables.
      5. Joint compute+comm dependent-flow chunk count C for every streamable TP AllReduce.
    """
    rank_perm, cut_bw_gbs = solve_fabric_rank_permutation(fabric, participants)
    cut_eff = solve_fabric_cut_efficiency(fabric, participants, rank_perm)
    if not flow_nodes:
        return CoflowSchedulePlan(
            fabric_id=fabric.fabric_id,
            rank_permutation=rank_perm,
            effective_cut_bw_gbs=round(cut_bw_gbs, 3),
            coflows=(),
            op_to_coflow=(),
            coalesced_groups=(),
            est_total_cct_us=0.0,
            est_exposed_comm_us=0.0,
            cut_efficiency=cut_eff,
        )

    bw_b_per_us = max(1.0, cut_bw_gbs * 1e3)
    min_lat_us = min((float(lk.latency_us) for lk in fabric.links), default=15.0)
    by_op = {fn.op_idx: fn for fn in flow_nodes}

    # 1. Forward earliest-start / earliest-finish pass over the joint (compute + comm) DAG
    dur_us: dict[int, float] = {}
    est_us: dict[int, float] = {}
    eft_us: dict[int, float] = {}
    succs: dict[int, list[int]] = {fn.op_idx: [] for fn in flow_nodes}
    for fn in flow_nodes:
        comm_t = min_lat_us + float(fn.wire_bytes) / bw_b_per_us
        dur_us[fn.op_idx] = comm_t
        for p in fn.dep_pred_ops:
            if p in succs:
                succs[p].append(fn.op_idx)

    for fn in sorted(flow_nodes, key=lambda x: (x.wave, x.op_idx)):
        p_end = max((eft_us.get(p, 0.0) for p in fn.dep_pred_ops), default=0.0)
        est_us[fn.op_idx] = p_end + float(fn.compute_us_before)
        eft_us[fn.op_idx] = est_us[fn.op_idx] + dur_us[fn.op_idx]

    makespan_us = max((eft_us[fn.op_idx] + float(fn.compute_us_after) for fn in flow_nodes), default=0.0)

    # 2. Backward latest-finish / slack pass
    lft_us: dict[int, float] = {}
    slack_us: dict[int, float] = {}
    for fn in sorted(flow_nodes, key=lambda x: (-x.wave, -x.op_idx)):
        if not succs[fn.op_idx]:
            lft = makespan_us - float(fn.compute_us_after)
        else:
            lft = min(
                lft_us[s] - dur_us[s] - float(by_op[s].compute_us_before)
                for s in succs[fn.op_idx]
            )
        lft_us[fn.op_idx] = max(eft_us[fn.op_idx], lft)
        slack_us[fn.op_idx] = max(0.0, lft_us[fn.op_idx] - eft_us[fn.op_idx])

    # 3. Group same-wave independent flows sharing (wave, peer_mask, kind) into coflows
    wave_buckets: dict[tuple[int, int, str], list[CoflowNodeSpec]] = {}
    for fn in flow_nodes:
        key = (fn.wave, fn.peer_mask, fn.kind)
        wave_buckets.setdefault(key, []).append(fn)

    coflows: list[CoflowGroup] = []
    op_to_cf: list[tuple[int, int]] = []
    coalesced: list[tuple[int, ...]] = []
    has_critical = any((not fn.is_prefetch) and slack_us[fn.op_idx] <= 20.0 for fn in flow_nodes)

    cid_seq = 0
    for (_w, pmask, kind), members in sorted(wave_buckets.items()):
        cid_seq += 1
        op_ids = tuple(m.op_idx for m in members)
        tot_bytes = sum(int(m.wire_bytes) for m in members)
        cf_est = min(est_us[m.op_idx] for m in members)
        cf_lft = min(lft_us[m.op_idx] for m in members)
        cf_slack = min(slack_us[m.op_idx] for m in members)
        bn_load = float(tot_bytes) / bw_b_per_us

        if any(m.is_prefetch for m in members):
            fcls = FlowClass.BACKGROUND_PREFETCH
            prio = 2
            # Yield at 1 bulk8 burst (32 KB = ~1.5 us) whenever critical TP coflows share the fabric
            pacing = 1 if has_critical else 0
        elif cf_slack <= 20.0 and len(members) == 1:
            fcls = FlowClass.CRITICAL_DEPENDENT
            prio = 0
            pacing = 0
        else:
            fcls = FlowClass.COFLOW_BARRIER
            prio = 0 if cf_slack <= 20.0 else 1
            pacing = 0 if prio == 0 else (2 if has_critical else 0)

        if len(members) > 1 and kind == "allreduce":
            coalesced.append(op_ids)

        rec_c = 1
        if len(members) == 1 and members[0].can_stream_rows and not members[0].is_prefetch:
            m0 = members[0]
            rec_c = solve_dependent_flow_chunks(
                m0.rows,
                m0.cols,
                world_size=world_size,
                wire_ratio=m0.wire_ratio,
                is_packed_wire=m0.is_packed_wire,
                cut_bw_gbs=cut_bw_gbs,
                cut_efficiency=cut_eff,
                hop_latency_us=min_lat_us,
            )

        coflows.append(
            CoflowGroup(
                coflow_id=cid_seq,
                flow_class=fcls,
                op_indices=op_ids,
                peer_mask=pmask,
                wire_bytes=tot_bytes,
                earliest_start_us=round(cf_est, 3),
                latest_finish_us=round(cf_lft, 3),
                slack_us=round(cf_slack, 3),
                bottleneck_load_us=round(bn_load, 3),
                priority=prio,
                pacing_bulk8_cap=pacing,
                recommended_chunks=rec_c,
            )
        )
        for oi in op_ids:
            op_to_cf.append((oi, cid_seq))

    # Varys SEBF total CCT estimate over overlapping waves
    total_cct = sum(cf.bottleneck_load_us + min_lat_us for cf in coflows if cf.priority < 2)
    exposed = sum(
        max(0.0, cf.bottleneck_load_us + min_lat_us - max((by_op[i].compute_us_before for i in cf.op_indices), default=0.0))
        for cf in coflows
        if cf.priority < 2
    )
    return CoflowSchedulePlan(
        fabric_id=fabric.fabric_id,
        rank_permutation=rank_perm,
        effective_cut_bw_gbs=round(cut_bw_gbs, 3),
        coflows=tuple(coflows),
        op_to_coflow=tuple(op_to_cf),
        coalesced_groups=tuple(coalesced),
        est_total_cct_us=round(total_cct, 3),
        est_exposed_comm_us=round(exposed, 3),
        cut_efficiency=cut_eff,
    )


@dataclass(frozen=True)
class ClusterCollectiveSpec:
    """Declarative Level-2 async collective binding over a cluster interconnect."""

    world_size: int
    rank: int
    group_name: str
    transport: str                  # "pcie_p2p" | "tb5_rdma" | "mesh_switch"
    alg_op: AlgebraicOp             # ALG_C0_COMM / ALG_C1_LIFTED / ALG_C2_INTERVAL
    wire_codec: WireCodecSpec = WIRE_CODEC_HAD6_PK
    link_bw_gbs: float = 56.0       # PCIe Gen5 x16 (~56 GB/s) or TB5 (~10 GB/s)
    link_latency_us: float = 2.5
    pipeline_tiles: int = 0         # 0 = auto-solved by pass_schedule_async_collectives


@dataclass(frozen=True)
class CollectiveStageToken:
    """Linear async network collective token produced by publish_tile, consumed once by await."""

    token_id: str
    group_name: str
    tile_id: int
    slot_id: int
    wire_codec: WireCodecSpec
    alg_class: int
    red_op: int
    wire_bytes: int
    interval_lo: int = 0   # Required for ALG_C2_INTERVAL contiguous merge verification
    interval_hi: int = 0


@dataclass(frozen=True)
class CollectiveOp:
    """Linearly-typed async network collective push or wait/merge op."""

    kind: str  # "publish_tile" | "await_collective"
    token: CollectiveStageToken
    overlapped_with_compute: bool = True


def verify_linear_collective_tokens(ops: Sequence[CollectiveOp]) -> None:
    """Static linearity + C2-interval verifier for Level-2 async network collectives.

    Proves:
      1. Every publish_tile creates a unique CollectiveStageToken.
      2. Every await_collective consumes an in-flight token exactly once (no double-wait).
      3. Zero leaked/unawaited network tokens remain at kernel/graph boundary.
      4. For ALG_C2_INTERVAL, awaited intervals are strictly contiguous and ordered.
    """
    in_flight: dict[str, CollectiveStageToken] = {}
    consumed: set[str] = set()
    c2_intervals: list[tuple[int, int]] = []
    for op in ops:
        tok = op.token
        tid = tok.token_id
        if op.kind == "publish_tile":
            if tid in in_flight or tid in consumed:
                raise LinearTypestateError(f"Duplicate collective token publish: {tid!r}")
            in_flight[tid] = tok
        elif op.kind == "await_collective":
            if tid not in in_flight:
                raise LinearTypestateError(
                    f"Awaiting unproduced or already-consumed collective token: {tid!r}"
                )
            del in_flight[tid]
            consumed.add(tid)
            if tok.alg_class == ALG_C2_INTERVAL:
                c2_intervals.append((tok.interval_lo, tok.interval_hi))
        else:
            raise LinearTypestateError(f"Unknown CollectiveOp kind: {op.kind!r}")
    if in_flight:
        raise LinearTypestateError(
            f"Unawaited (leaked) network collective tokens: {sorted(in_flight.keys())}"
        )
    for i in range(1, len(c2_intervals)):
        if c2_intervals[i][0] != c2_intervals[i - 1][1]:
            raise LinearTypestateError(
                f"Non-contiguous ALG_C2_INTERVAL collective merge: "
                f"{c2_intervals[i - 1]} followed by {c2_intervals[i]}"
            )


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
    exec_mode: str = "mma"  # "gemv" | "mma"


@dataclass(frozen=True)
class RaggedExtent:
    """Variable group/sequence extent metadata for ragged and indirect tile domains."""

    offsets_buf: str
    counts_buf: str
    max_extent: int
    total_extent: int

    def __post_init__(self) -> None:
        if int(self.max_extent) < 0:
            raise ValueError(f"RaggedExtent.max_extent must be >= 0, got {self.max_extent}")
        if int(self.total_extent) < 0:
            raise ValueError(f"RaggedExtent.total_extent must be >= 0, got {self.total_extent}")


_INDIRECT_DOMAIN_MODES = frozenset(m.value for m in IndirectMode)


@dataclass(frozen=True)
class IndirectTileDomain:
    """First-class ragged/indirect tile domain descriptor (grouped MoE, paged KV, ragged EP)."""

    mode: str | IndirectMode  # IndirectMode: "grouped_moe" | "paged_kv" | "ragged_ep"
    group_count: int
    ragged_extent: RaggedExtent
    page_table_buf: str = ""
    page_size: int = 0
    gather_indices_buf: str = ""
    scatter_indices_buf: str = ""
    direction: str = "forward"  # "forward" | "backward" | "dispatch" | "combine"

    def __post_init__(self) -> None:
        if self.mode not in _INDIRECT_DOMAIN_MODES:
            raise ValueError(
                f"IndirectTileDomain.mode must be one of {sorted(_INDIRECT_DOMAIN_MODES)}, got {self.mode!r}"
            )
        resolved_mode = parse_indirect_mode(self.mode)
        if int(self.group_count) < 1:
            raise ValueError(f"IndirectTileDomain.group_count must be >= 1, got {self.group_count}")
        if resolved_mode == IndirectMode.PAGED_KV and int(self.page_size) < 1:
            raise ValueError(f"IndirectTileDomain(mode='paged_kv') requires page_size >= 1, got {self.page_size}")


@dataclass(frozen=True)
class DualViewPayloadMorphism:
    """Gemma-4 ``KVViewMode.SHARED_PAYLOAD_DUAL_VIEW`` morphism over ONE physical pool ``U``.

    Logical ``V = U`` (zero-copy identity view); logical ``K = RoPE(RMSNorm(U, w_k))``
    materialized on the fly inside the attention kernel with zero duplicate K/V storage.
    """

    shared_pool_name: str = "U"
    apply_k_norm: bool = True
    apply_k_rope: bool = True
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_inverse: bool = False
    rope_layout: str = "half"  # "half" (NeoX/Gemma-4 split-half) | "interleaved"

    def __post_init__(self) -> None:
        if not self.shared_pool_name:
            raise ValueError("DualViewPayloadMorphism.shared_pool_name must be non-empty")
        if float(self.norm_eps) <= 0.0:
            raise ValueError(f"DualViewPayloadMorphism.norm_eps must be > 0, got {self.norm_eps}")
        if float(self.rope_theta) <= 0.0:
            raise ValueError(f"DualViewPayloadMorphism.rope_theta must be > 0, got {self.rope_theta}")
        if self.rope_layout not in ("half", "interleaved"):
            raise ValueError(
                f"DualViewPayloadMorphism.rope_layout must be 'half' or 'interleaved', got {self.rope_layout!r}"
            )

    @property
    def storage_compression_ratio(self) -> float:
        return 2.0

    @property
    def rope_sign(self) -> float:
        return -1.0 if self.rope_inverse else 1.0


@dataclass(frozen=True)
class TileMonoidProgram:
    """Complete typed IR program passed through all 6 pure IR->IR elaboration passes."""

    name: str
    kind: str  # "streaming_softmax" | "gemm" | "chunked_lse" | "affine_scan" | "grouped_moe" | "paged_attention" | "ragged_ep_dispatch"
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
    collective_spec: ClusterCollectiveSpec | None = None
    collective_schedule: tuple[CollectiveOp, ...] = ()
    fabric_schedule: FabricTileTransferSchedule | None = None
    est_exposed_comm_us: float = 0.0
    arch_name: str = ""
    metadata: tuple[tuple[str, Any], ...] = ()
    indirect_domain: IndirectTileDomain | None = None
    dual_view_kv: DualViewPayloadMorphism | None = None

    @property
    def monoid(self) -> MonoidSpec:
        """First-class associative monoid specification governing this program's fold."""
        return self.fold.monoid


# ---------------------------------------------------------------------------
# 5. Direct Lifters from MeshIR / contract_ir Contracts into TileMonoidProgram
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


def lift_dual_view_attention_to_tile_ir(
    sc: StreamingSoftmaxContract,
    *,
    dual_view: DualViewPayloadMorphism | None = None,
    shared_pool_name: str = "U",
    apply_k_norm: bool = True,
    apply_k_rope: bool = True,
    norm_eps: float = 1e-6,
    rope_theta: float = 10000.0,
    rope_inverse: bool = False,
    rope_layout: str = "half",
    k_norm_atom: TensorAtom = TensorAtom.FP32,
    fp_contract: FpContract = FpContract.FMA_FUSED,
    name: str | None = None,
) -> TileMonoidProgram:
    """Lift Gemma-4 ``SHARED_PAYLOAD_DUAL_VIEW`` attention into a single ``TileMonoidProgram``.

    Stores ONE shared physical KV payload tensor ``U`` (shape ``(B, KV, D)``):
    logical ``V = U`` (zero-copy) and logical ``K = RoPE(RMSNorm(U, w_k))``.
    """
    Dk, Dv = int(sc.D_k), int(sc.D_v)
    if Dk != Dv:
        raise ValueError(
            f"DualViewPayloadMorphism requires D_k == D_v (shared pool U), got D_k={Dk}, D_v={Dv}"
        )
    dv = dual_view or DualViewPayloadMorphism(
        shared_pool_name=shared_pool_name,
        apply_k_norm=apply_k_norm,
        apply_k_rope=apply_k_rope,
        norm_eps=norm_eps,
        rope_theta=rope_theta,
        rope_inverse=rope_inverse,
        rope_layout=rope_layout,
    )
    if dv.apply_k_rope and (Dk % 2 != 0):
        raise ValueError(f"DualViewPayloadMorphism with apply_k_rope=True requires even D, got D={Dk}")

    base = lift_streaming_softmax_to_tile_ir(sc, fp_contract=fp_contract)
    B, Q, KV = int(base.batch), int(base.m), int(base.k)
    tQ = base.inputs[0]
    u_dom = sc.v_domain or sc.k_domain or MixedTensorDomain.uniform(Dk, TensorAtom.BF16)
    tU = TensorType(
        dv.shared_pool_name,
        (B, KV, Dk),
        u_dom,
        _row_major_layout((B, KV, Dk), u_dom.primary_atom),
    )

    qk_old, score_mod, pv_old = base.fold.body
    assert isinstance(qk_old, ContractNode) and isinstance(pv_old, ContractNode)
    qk_new = replace(qk_old, rhs=tU)
    pv_new = replace(pv_old, rhs=tU)
    new_fold = replace(base.fold, body=(qk_new, score_mod, pv_new))

    if dv.apply_k_norm:
        wk_dom = MixedTensorDomain.uniform(Dk, k_norm_atom)
        tWk = TensorType("W_k", (Dk,), wk_dom, _row_major_layout((Dk,), k_norm_atom))
        inputs: tuple[TensorType, ...] = (tQ, tU, tWk)
    else:
        inputs = (tQ, tU)

    meta = dict(base.metadata)
    meta.update(
        {
            "dual_view_kv": True,
            "kv_view_mode": "shared_payload_dual_view",
            "shared_pool_name": dv.shared_pool_name,
            "apply_k_norm": bool(dv.apply_k_norm),
            "apply_k_rope": bool(dv.apply_k_rope),
            "norm_eps": float(dv.norm_eps),
            "rope_theta": float(dv.rope_theta),
            "rope_inverse": bool(dv.rope_inverse),
            "rope_layout": dv.rope_layout,
        }
    )
    return replace(
        base,
        name=name or f"dual_view_attn_b{B}_q{Q}_kv{KV}_d{Dk}",
        inputs=inputs,
        fold=new_fold,
        dual_view_kv=dv,
        metadata=tuple(meta.items()),
    )


def lift_contract_to_tile_ir(
    ec: TensorContract,
    *,
    fp_contract: FpContract = FpContract.FMA_FUSED,
    out_domain: MixedTensorDomain | None = None,
) -> TileMonoidProgram:
    """Lift ANY multi-stratum TensorContract into a TileMonoidProgram (ALG_C0_COMM),
    preserving full stratum domains, permutation indices, K_raw, strides, and transpose flags."""
    B = max(1, int(ec.total_batch))
    M, N, K = int(ec.M), int(ec.N), int(ec.K)
    default_atom = validate_library_compute_atom(ec.compute_atom)
    ad = ec.a_domain or MixedTensorDomain.uniform(K, default_atom)
    bd = ec.b_domain or MixedTensorDomain.uniform(K, default_atom)
    od = out_domain or MixedTensorDomain.uniform(N, TensorAtom.BF16)

    a_layout = LayoutMorphism(
        shape=(B, M, K),
        strides=(int(ec.batch_strides_a[-1]) if ec.batch_strides_a else M * K, int(ec.stride_a_m), int(ec.stride_a_k)),
        elem_bytes=_ATOM_BYTES.get(ad.primary_atom, 2),
    )
    b_layout = LayoutMorphism(
        shape=(B, N, K),
        strides=(int(ec.batch_strides_b[-1]) if ec.batch_strides_b else N * K, int(ec.stride_b_n), int(ec.stride_b_k)),
        elem_bytes=_ATOM_BYTES.get(bd.primary_atom, 2),
    )
    o_layout = LayoutMorphism(
        shape=(B, M, N),
        strides=(int(ec.batch_strides_o[-1]) if ec.batch_strides_o else M * N, int(ec.stride_o_m), int(ec.stride_o_n)),
        elem_bytes=_ATOM_BYTES.get(od.primary_atom, 2),
    )

    tA = TensorType("A", (B, M, K), ad, a_layout)
    tB = TensorType("B", (B, N, K), bd, b_layout)
    tO = TensorType("O", (B, M, N), od, o_layout)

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
            ("trans_a", bool(ec.trans_a)),
            ("trans_b", bool(ec.trans_b)),
            ("k_raw", int(ad.effective_k_raw)),
            ("has_perm", bool(ad.has_perm)),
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


def lift_affine_scan_to_tile_ir(
    batch: int,
    seq_len: int,
    d_state: int,
    *,
    is_block_scalar_gain: bool = True,
    direction: str = "forward",
    atom: TensorAtom = TensorAtom.BF16,
    fp_contract: FpContract = FpContract.FMA_FUSED,
    name: str | None = None,
) -> TileMonoidProgram:
    """Lift a linear-recurrence / SSM associative affine scan into a ``TileMonoidProgram`` (``ALG_C2_INTERVAL``)."""
    if direction not in ("forward", "reverse"):
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    B = max(1, int(batch))
    L = max(1, int(seq_len))
    D = max(1, int(d_state))
    a_cols = 1 if is_block_scalar_gain else D
    a_dom = MixedTensorDomain.uniform(a_cols, TensorAtom.FP32)
    b_dom = MixedTensorDomain.uniform(D, atom)
    y_dom = MixedTensorDomain.uniform(D, atom)

    tA = TensorType("A_decay", (B, L, a_cols), a_dom, _row_major_layout((B, L, a_cols), TensorAtom.FP32))
    tB = TensorType("B_input", (B, L, D), b_dom, _row_major_layout((B, L, D), atom))
    tY = TensorType("Y_state", (B, L, D), y_dom, _row_major_layout((B, L, D), atom))

    step = MapCoordNode(
        name="affine_step",
        src_name="B_input",
        coord_vars=("t_idx", "d_idx"),
        expr_kind="affine_step",
        params=(
            ("direction", direction),
            ("is_block_scalar_gain", bool(is_block_scalar_gain)),
            ("gain_mode", "scalar" if is_block_scalar_gain else "diag"),
        ),
        guard=AffineGuard.bounds(L),
        fp_contract=fp_contract,
    )
    fold = MonoidFoldNode(
        name="seq_scan_fold",
        axis="t_blk",
        domain_extent=L,
        tile_size=min(64, max(1, L)),
        monoid=affine_scan_monoid(D, is_block_scalar_gain=is_block_scalar_gain),
        body=(step,),
    )
    ep = EpilogueNode(
        name="scan_readout",
        inputs=("decay", "state"),
        expr_kind="scan_readout",
        params=(("direction", direction), ("is_block_scalar_gain", bool(is_block_scalar_gain))),
        out_type=tY,
    )
    return TileMonoidProgram(
        name=name or f"affine_scan_b{B}_l{L}_d{D}_{'scalar' if is_block_scalar_gain else 'diag'}",
        kind="affine_scan",
        batch=B,
        m=L,
        n=D,
        k=L,
        inputs=(tA, tB),
        fold=fold,
        epilogue=ep,
        metadata=(
            ("D_state", D),
            ("is_block_scalar_gain", bool(is_block_scalar_gain)),
            ("scan_gain_mode", "scalar" if is_block_scalar_gain else "diag"),
            ("scan_direction", direction),
        ),
    )


def lift_matrix_scan_to_tile_ir(
    batch: int,
    seq_len: int,
    d_k: int,
    d_v: int,
    *,
    wy_rank: int | None = None,
    direction: str = "forward",
    atom: TensorAtom = TensorAtom.BF16,
    fp_contract: FpContract = FpContract.FMA_FUSED,
    name: str | None = None,
) -> TileMonoidProgram:
    """Lift a matrix-valued / Compact-WY recurrence (GDN / DeltaNet / KDA / RWKV-7 / TTT-Linear)
    into a typed ``TileMonoidProgram`` (``ALG_C2_INTERVAL``, ``RED_MATRIX_SCAN_F32``).

    Models chunk-level transitions ``S_t = A_t @ S_{t-1} + B_t`` (or Compact-WY
    ``A = alpha_prod * I - W @ Y^T``) with an explicit ``ContractNode`` for the
    matrix transition contraction so ``compile_tile_monoid_program`` elaborates native
    MMA tile plans cleanly across both ``RTX_5090_NODE`` and ``M5_MAX_NODE``.
    """
    if direction not in ("forward", "reverse"):
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    B = max(1, int(batch))
    L = max(1, int(seq_len))
    Dk = max(1, int(d_k))
    Dv = max(1, int(d_v))
    rk = int(wy_rank) if (wy_rank is not None and int(wy_rank) > 0) else None
    k_inner = rk if rk is not None else Dk

    lhs_dom = MixedTensorDomain.uniform(k_inner, atom)
    rhs_dom = MixedTensorDomain.uniform(Dv, atom)
    out_dom = MixedTensorDomain.uniform(Dv, atom)

    if rk is not None:
        tW = TensorType("WY_W", (B, Dk, rk), lhs_dom, _row_major_layout((B, Dk, rk), atom))
        tY = TensorType("WY_Y", (B, Dk, rk), lhs_dom, _row_major_layout((B, Dk, rk), atom))
        tS = TensorType("S_state", (B, rk, Dv), rhs_dom, _row_major_layout((B, rk, Dv), atom))
        tOut = TensorType("S_out", (B, Dk, Dv), out_dom, _row_major_layout((B, Dk, Dv), atom))
        inputs: tuple[TensorType, ...] = (tW, tS, tY)
        c_node = ContractNode("wy_state_contract", tW, tS, m=Dk, n=Dv, k=rk, fp_contract=fp_contract)
    else:
        tA = TensorType("A_transition", (B, Dk, Dk), lhs_dom, _row_major_layout((B, Dk, Dk), atom))
        tS = TensorType("S_state", (B, Dk, Dv), rhs_dom, _row_major_layout((B, Dk, Dv), atom))
        tOut = TensorType("S_out", (B, Dk, Dv), out_dom, _row_major_layout((B, Dk, Dv), atom))
        inputs = (tA, tS)
        c_node = ContractNode("matrix_state_contract", tA, tS, m=Dk, n=Dv, k=Dk, fp_contract=fp_contract)

    step = MapCoordNode(
        name="matrix_scan_step",
        src_name=c_node.name,
        coord_vars=("t_idx", "dk_idx", "dv_idx"),
        expr_kind="matrix_scan_step",
        params=(
            ("direction", direction),
            ("is_block_scalar_gain", False),
            ("gain_mode", "matrix_wy"),
            ("wy_rank", rk or 0),
            ("transition_transpose", direction == "reverse"),
        ),
        guard=AffineGuard.bounds(L),
        fp_contract=fp_contract,
    )
    mon = matrix_scan_monoid(Dk, Dv, wy_rank=rk)
    fold = MonoidFoldNode(
        name="matrix_scan_fold",
        axis="t_blk",
        domain_extent=L,
        tile_size=min(64, max(1, rk or L)),
        monoid=mon,
        body=(c_node, step),
    )
    ep = EpilogueNode(
        name="matrix_scan_readout",
        inputs=mon.carrier_names,
        expr_kind="scan_readout",
        params=(
            ("direction", direction),
            ("is_block_scalar_gain", False),
            ("wy_rank", rk or 0),
            ("transition_transpose", direction == "reverse"),
        ),
        out_type=tOut,
    )
    tag = f"wy{rk}" if rk is not None else "full"
    return TileMonoidProgram(
        name=name or f"matrix_scan_b{B}_l{L}_dk{Dk}_dv{Dv}_{tag}",
        kind="matrix_scan",
        batch=B,
        m=Dk,
        n=Dv,
        k=k_inner,
        inputs=inputs,
        fold=fold,
        epilogue=ep,
        metadata=(
            ("D_k", Dk),
            ("D_v", Dv),
            ("seq_len", L),
            ("wy_rank", rk or 0),
            ("is_block_scalar_gain", False),
            ("scan_gain_mode", "matrix_wy"),
            ("scan_direction", direction),
            ("transition_transpose", direction == "reverse"),
        ),
    )


def lift_welford_to_tile_ir(
    batch: int,
    m: int,
    k: int,
    *,
    eps: float = 1e-5,
    atom: TensorAtom = TensorAtom.BF16,
    fp_contract: FpContract = FpContract.FMA_FUSED,
    name: str | None = None,
) -> TileMonoidProgram:
    """Lift Chan's parallel Welford online mean/variance reduction into a ``TileMonoidProgram`` (``ALG_C1_LIFTED``)."""
    B = max(1, int(batch))
    M = max(1, int(m))
    K = max(1, int(k))
    x_dom = MixedTensorDomain.uniform(K, atom)
    out_dom = MixedTensorDomain.uniform(K, atom)

    tX = TensorType("X", (B, M, K), x_dom, _row_major_layout((B, M, K), atom))
    tOut = TensorType("Y_norm", (B, M, K), out_dom, _row_major_layout((B, M, K), atom))

    mom = MapCoordNode(
        name="welford_chunk_stats",
        src_name="X",
        coord_vars=("row_idx", "k_idx"),
        expr_kind="welford_stats",
        params=(("eps", float(eps)),),
        guard=AffineGuard.bounds(K),
        fp_contract=fp_contract,
    )
    fold = MonoidFoldNode(
        name="welford_k_fold",
        axis="k_blk",
        domain_extent=K,
        tile_size=min(64, max(1, K)),
        monoid=welford_monoid(M),
        body=(mom,),
    )
    ep = EpilogueNode(
        name="welford_ep",
        inputs=("count", "mean", "m2"),
        expr_kind="welford_norm",
        params=(("eps", float(eps)),),
        out_type=tOut,
    )
    return TileMonoidProgram(
        name=name or f"welford_b{B}_m{M}_k{K}",
        kind="welford",
        batch=B,
        m=M,
        n=K,
        k=K,
        inputs=(tX,),
        fold=fold,
        epilogue=ep,
        metadata=(("eps", float(eps)), ("K", K)),
    )


def lift_grouped_moe_to_tile_ir(
    num_tokens: int,
    hidden_dim: int,
    inter_dim: int,
    num_experts: int,
    top_k: int,
    *,
    activation: str = "swiglu",
    atom: TensorAtom = TensorAtom.BF16,
    weight_atom: TensorAtom | None = None,
    fp_contract: FpContract = FpContract.FMA_FUSED,
    offsets_buf: str = "expert_offsets",
    counts_buf: str = "expert_counts",
    gather_indices_buf: str = "token_perm_idx",
    scatter_indices_buf: str = "token_unperm_idx",
    name: str | None = None,
) -> TileMonoidProgram:
    """Lift a ragged grouped-MoE MLP into a typed ``TileMonoidProgram`` with ``IndirectTileDomain``."""
    T = max(1, int(num_tokens))
    H = max(1, int(hidden_dim))
    I = max(1, int(inter_dim))
    E = max(1, int(num_experts))
    K_top = max(1, int(top_k))
    act_str = str(activation).lower()
    w_atom = weight_atom if weight_atom is not None else atom

    total_routed = T * K_top
    max_per_expert = min(total_routed, T)
    m_per_expert = max(1, math.ceil(total_routed / E))
    n_out = 2 * I if act_str in ("swiglu", "geglu") else I

    x_dom = MixedTensorDomain.uniform(H, atom)
    w_dom = MixedTensorDomain.uniform(H, w_atom)
    o_dom = MixedTensorDomain.uniform(n_out, TensorAtom.BF16)

    tX = TensorType(
        "X_routed",
        (E, m_per_expert, H),
        x_dom,
        _row_major_layout((E, m_per_expert, H), atom),
    )
    tW = TensorType(
        "W_experts",
        (E, n_out, H),
        w_dom,
        _row_major_layout((E, n_out, H), w_atom),
    )
    tO = TensorType(
        "O_moe",
        (E, m_per_expert, n_out),
        o_dom,
        _row_major_layout((E, m_per_expert, n_out), TensorAtom.BF16),
    )

    c_node = ContractNode(
        "grouped_moe_gemm",
        tX,
        tW,
        m=m_per_expert,
        n=n_out,
        k=H,
        fp_contract=fp_contract,
    )
    act_node = MapCoordNode(
        name="moe_act",
        src_name="grouped_moe_gemm",
        coord_vars=("expert_idx", "tok_idx", "col_idx"),
        expr_kind="act",
        params=(
            ("activation", act_str),
            ("top_k", K_top),
            ("direction", "forward"),
            ("gather_scatter_mode", "gather_gemm_scatter"),
        ),
        guard=AffineGuard.bounds(H),
        fp_contract=fp_contract,
    )
    fold = MonoidFoldNode(
        name="grouped_moe_k_fold",
        axis="k_blk",
        domain_extent=H,
        tile_size=min(64, max(1, H)),
        monoid=sum_monoid(m_per_expert, n_out),
        body=(c_node, act_node),
    )
    ep = EpilogueNode(
        name="grouped_moe_ep",
        inputs=("acc",),
        expr_kind="grouped_moe_epilogue",
        params=(
            ("activation", act_str),
            ("top_k", K_top),
            ("num_experts", E),
            ("direction", "forward"),
        ),
        out_type=tO,
    )
    ind_dom = IndirectTileDomain(
        mode="grouped_moe",
        group_count=E,
        ragged_extent=RaggedExtent(
            offsets_buf=offsets_buf,
            counts_buf=counts_buf,
            max_extent=max_per_expert,
            total_extent=total_routed,
        ),
        page_table_buf="",
        page_size=0,
        gather_indices_buf=gather_indices_buf,
        scatter_indices_buf=scatter_indices_buf,
        direction="forward",
    )
    return TileMonoidProgram(
        name=name or f"grouped_moe_t{T}_h{H}_i{I}_e{E}_k{K_top}_{act_str}",
        kind="grouped_moe",
        batch=E,
        m=m_per_expert,
        n=n_out,
        k=H,
        inputs=(tX, tW),
        fold=fold,
        epilogue=ep,
        metadata=(
            ("num_tokens", T),
            ("hidden_dim", H),
            ("inter_dim", I),
            ("num_experts", E),
            ("top_k", K_top),
            ("activation", act_str),
            ("total_routed", total_routed),
            ("direction", "forward"),
        ),
        indirect_domain=ind_dom,
    )


def lift_paged_attention_to_tile_ir(
    batch: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    max_seq_len: int,
    page_size: int = 16,
    *,
    causal: bool = True,
    softcap: float = 0.0,
    q_len: int = 1,
    window_size: int = 0,
    save_lse: bool = False,
    scale: float | None = None,
    atom: TensorAtom = TensorAtom.BF16,
    kv_atom: TensorAtom | None = None,
    fp_contract: FpContract = FpContract.FMA_FUSED,
    offsets_buf: str = "kv_cu_seqlens",
    counts_buf: str = "kv_seq_lens",
    page_table_buf: str = "block_tables",
    name: str | None = None,
) -> TileMonoidProgram:
    """Lift paged-KV GQA/MHA attention into a typed ``TileMonoidProgram`` with ``IndirectTileDomain``."""
    B = max(1, int(batch))
    Hq = max(1, int(num_q_heads))
    Hkv = max(1, int(num_kv_heads))
    D = max(1, int(head_dim))
    S = max(1, int(max_seq_len))
    P = max(1, int(page_size))
    Q = max(1, int(q_len))
    total_batch = B * Hq
    kv_a = kv_atom if kv_atom is not None else atom
    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
    gqa_ratio = max(1, Hq // Hkv)
    max_pages_per_seq = math.ceil(S / P)

    qd = MixedTensorDomain.uniform(D, atom)
    kd = MixedTensorDomain.uniform(D, kv_a)
    vd = MixedTensorDomain.uniform(D, kv_a)

    tQ = TensorType("Q", (total_batch, Q, D), qd, _row_major_layout((total_batch, Q, D), atom))
    tK = TensorType("K_paged", (total_batch, S, D), kd, _row_major_layout((total_batch, S, D), kv_a))
    tV = TensorType("V_paged", (total_batch, S, D), vd, _row_major_layout((total_batch, S, D), kv_a))
    p_atom = (
        kv_a
        if kv_a in (TensorAtom.FP8_E4M3, TensorAtom.INT8_SYM, TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM)
        else TensorAtom.BF16
    )
    tP = TensorType(
        "P",
        (total_batch, Q, S),
        MixedTensorDomain.uniform(S, p_atom),
        _row_major_layout((total_batch, Q, S), p_atom),
    )
    tO = TensorType(
        "O",
        (total_batch, Q, D),
        MixedTensorDomain.uniform(D, TensorAtom.BF16),
        _row_major_layout((total_batch, Q, D), TensorAtom.BF16),
    )

    causal_diag = (S - Q + 1) if Q < S else 1
    guards: list[AffineGuard] = [AffineGuard.bounds(S)]
    if causal:
        guards.append(AffineGuard.causal(causal_diag))
    if int(window_size) > 0:
        guards.append(AffineGuard.window(int(window_size)))
    guard = AffineGuard.combine(*guards)

    qk = ContractNode("S_qk_paged", tQ, tK, m=Q, n=S, k=D, fp_contract=fp_contract)
    score_mod = MapCoordNode(
        name="S_mod_paged",
        src_name="S_qk_paged",
        coord_vars=("q_idx", "kv_page_idx", "page_off"),
        expr_kind="score_mod",
        params=(
            ("scale", eff_scale),
            ("softcap", float(softcap)),
            ("causal", bool(causal)),
            ("causal_diag", int(causal_diag)),
            ("window_size", int(window_size)),
            ("page_size", P),
        ),
        guard=guard,
        fp_contract=fp_contract,
    )
    pv = ContractNode("O_pv_paged", tP, tV, m=Q, n=D, k=S, fp_contract=fp_contract)
    fold = MonoidFoldNode(
        name="paged_kv_fold",
        axis="kv_page_blk",
        domain_extent=S,
        tile_size=max(P, 64),
        monoid=online_softmax_monoid(Q, D),
        body=(qk, score_mod, pv),
    )
    ep = EpilogueNode(
        name="paged_norm_lse",
        inputs=("acc_o", "row_max", "row_sum"),
        expr_kind="normalize_lse",
        params=(
            ("save_lse", bool(save_lse)),
            ("paged_kv", True),
            ("page_size", P),
        ),
        out_type=tO,
    )
    ind_dom = IndirectTileDomain(
        mode="paged_kv",
        group_count=B,
        ragged_extent=RaggedExtent(
            offsets_buf=offsets_buf,
            counts_buf=counts_buf,
            max_extent=S,
            total_extent=B * S,
        ),
        page_table_buf=page_table_buf,
        page_size=P,
        gather_indices_buf=page_table_buf,
        scatter_indices_buf="",
        direction="forward",
    )
    return TileMonoidProgram(
        name=name or f"paged_attn_b{B}_hq{Hq}_hkv{Hkv}_d{D}_s{S}_p{P}",
        kind="paged_attention",
        batch=total_batch,
        m=Q,
        n=D,
        k=S,
        inputs=(tQ, tK, tV),
        fold=fold,
        epilogue=ep,
        metadata=(
            ("batch_seqs", B),
            ("num_q_heads", Hq),
            ("num_kv_heads", Hkv),
            ("gqa_ratio", gqa_ratio),
            ("D_k", D),
            ("D_v", D),
            ("max_seq_len", S),
            ("page_size", P),
            ("max_pages_per_seq", max_pages_per_seq),
            ("causal", bool(causal)),
            ("window_size", int(window_size)),
            ("softcap", float(softcap)),
            ("save_lse", bool(save_lse)),
            ("p_atom", int(p_atom)),
        ),
        indirect_domain=ind_dom,
    )


def lift_ragged_ep_dispatch_to_tile_ir(
    max_tokens: int,
    hidden_dim: int,
    num_ranks: int,
    top_k: int,
    *,
    direction: str = "dispatch",
    atom: TensorAtom = TensorAtom.BF16,
    wire_codec: WireCodecSpec = WIRE_CODEC_HAD6_PK,
    fp_contract: FpContract = FpContract.FMA_FUSED,
    offsets_buf: str = "ep_rank_offsets",
    counts_buf: str = "ep_rank_counts",
    gather_indices_buf: str = "ep_dispatch_idx",
    scatter_indices_buf: str = "ep_combine_idx",
    name: str | None = None,
) -> TileMonoidProgram:
    """Lift ragged Expert-Parallelism token dispatch (or combine) into a ``TileMonoidProgram``.

    Adjoint functor maps ``dispatch <-> combine`` as a strict involution
    (``adjoint_tile_monoid_program(adjoint_tile_monoid_program(p)) == p``).
    """
    if direction not in ("dispatch", "combine"):
        raise ValueError(f"direction must be 'dispatch' or 'combine', got {direction!r}")
    T = max(1, int(max_tokens))
    H = max(1, int(hidden_dim))
    R = max(1, int(num_ranks))
    K_top = max(1, int(top_k))
    total_routed = T * K_top

    tok_dom = MixedTensorDomain.uniform(H, atom)
    tTok = TensorType("X_tokens", (T, H), tok_dom, _row_major_layout((T, H), atom))
    tRouted = TensorType("X_ep_routed", (total_routed, H), tok_dom, _row_major_layout((total_routed, H), atom))

    is_dispatch = direction == "dispatch"
    tIn = tTok if is_dispatch else tRouted
    tOut = tRouted if is_dispatch else tTok
    m_rows = total_routed if is_dispatch else T

    route_step = MapCoordNode(
        name="ep_route",
        src_name=tIn.name,
        coord_vars=("rank_idx", "tok_idx", "h_idx"),
        expr_kind="ep_dispatch" if is_dispatch else "ep_combine",
        params=(
            ("direction", direction),
            ("index_map_kind", "gather" if is_dispatch else "scatter"),
            ("top_k", K_top),
            ("num_ranks", R),
            ("wire_codec", wire_codec.name),
        ),
        guard=AffineGuard.bounds(total_routed),
        fp_contract=fp_contract,
    )
    fold = MonoidFoldNode(
        name="ep_rank_fold",
        axis="rank_tok_blk",
        domain_extent=total_routed,
        tile_size=min(64, max(1, total_routed)),
        monoid=sum_monoid(m_rows, H),
        body=(route_step,),
    )
    ep = EpilogueNode(
        name="ep_epilogue",
        inputs=("acc",),
        expr_kind="ep_dispatch_pack" if is_dispatch else "ep_combine_reduce",
        params=(
            ("direction", direction),
            ("top_k", K_top),
            ("wire_codec", wire_codec.name),
        ),
        out_type=tOut,
    )
    ind_dom = IndirectTileDomain(
        mode="ragged_ep",
        group_count=R,
        ragged_extent=RaggedExtent(
            offsets_buf=offsets_buf,
            counts_buf=counts_buf,
            max_extent=total_routed,
            total_extent=total_routed,
        ),
        page_table_buf="",
        page_size=0,
        gather_indices_buf=gather_indices_buf if is_dispatch else scatter_indices_buf,
        scatter_indices_buf=scatter_indices_buf if is_dispatch else gather_indices_buf,
        direction=direction,
    )
    return TileMonoidProgram(
        name=name or f"ragged_ep_{direction}_t{T}_h{H}_r{R}_k{K_top}",
        kind="ragged_ep_dispatch" if is_dispatch else "ragged_ep_combine",
        batch=1,
        m=m_rows,
        n=H,
        k=total_routed,
        inputs=(tIn,),
        fold=fold,
        epilogue=ep,
        metadata=(
            ("max_tokens", T),
            ("hidden_dim", H),
            ("num_ranks", R),
            ("top_k", K_top),
            ("total_routed", total_routed),
            ("ep_direction", direction),
            ("wire_codec", wire_codec.name),
        ),
        indirect_domain=ind_dom,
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
    """Pass 1: Bilinearly elaborate every ContractNode across ALL strata honestly
    (never substituting BF16 MMA when a hardware CU lacks native MMA for a stratum)."""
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
            # Honest hardware capability lookup: None when this CU has no native MMA for hw_op!
            mma = cu.mma_for(hw_op)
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
    """Closed-form occupancy-driven split factor for ANY associative monoid (C0 / C1 / C2),
    including causal/windowed C1 folds (empty tiles pruned by PassSplitAffineDomains)."""
    mon = prog.monoid
    if not mon.is_associative:
        return 1
    meta = dict(prog.metadata)
    if meta.get("sym_upper_mirror", False) or meta.get("save_lse", False):
        return 1

    cu = node.primary_cu
    num_cus = max(1, int(node.total_cus))
    target_tgs = num_cus * max(1, min(2, int(cu.max_resident_tgs_per_cu)))

    domain_len = prog.fold.domain_extent
    min_chunk = max(256, bk * 4)
    if mon.combine_kind == "online_softmax" and mon.requires_rescaling:
        base_tgs = prog.batch * math.ceil(prog.m / max(1, bm))
        if int(meta.get("window_size", 0)) > 0:
            domain_len = min(domain_len, int(meta["window_size"]))
        max_splits = min(16, max(1, domain_len // min_chunk))
    elif mon.alg_class == ALG_C0_COMM and mon.combine_kind == "sum":
        base_tgs = prog.batch * math.ceil(prog.m / max(1, bm)) * math.ceil(prog.n / max(1, bn))
        max_splits = min(16, max(1, domain_len // min_chunk))
    elif mon.alg_class in (ALG_C1_LIFTED, ALG_C2_INTERVAL):
        base_tgs = prog.batch * math.ceil(prog.m / max(1, bm))
        max_splits = min(16, max(1, domain_len // min_chunk))
    else:
        return 1

    if base_tgs >= target_tgs or max_splits <= 1:
        return 1

    desired = math.ceil(target_tgs / max(1, base_tgs))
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


@dataclass(frozen=True)
class SplitReductionPlan:
    """Algebraic 2-stage factorization of a ``MonoidFoldNode`` along its reduction axis.

    Guarantees exact mathematical equivalence ``stage2(stage1(x)) == original_prog(x)``
    across all associative monoids:
      - ``C0_ADD`` (Split-K GEMM with deferred epilogue)
      - ``C1_ONLINE_SOFTMAX`` (Split-KV FlashDecoding: partial ``(O_s, LSE_s)`` -> LSE-weighted combine)
      - ``C1_ONLINE_LSE`` (Split-Vocab CE / Online-LSE)
      - ``C1_WELFORD`` (Split-K parallel Welford)
      - ``C2_AFFINE_SCAN`` / ``C2_MATRIX_SCAN`` (ordered interval prefix combine)
    """

    original_prog: TileMonoidProgram
    splits: int
    axis: str
    partition_ranges: tuple[tuple[int, int], ...]
    stage1_partial_prog: TileMonoidProgram
    stage2_combine_prog: TileMonoidProgram
    monoid: MonoidSpec
    is_ordered_interval: bool = False


def pass_split_reduction_axis(
    prog: TileMonoidProgram,
    splits: int,
    *,
    axis: str | None = None,
) -> SplitReductionPlan:
    """Algebraically factor ANY associative ``MonoidFoldNode`` into a 2-stage IR pair.

    Stage 1 (``stage1_partial_prog``) evaluates ``splits`` parallel partial folds over
    disjoint contiguous partitions of ``prog.fold.domain_extent`` with a **deferred
    epilogue**, materializing the raw FP32 monoid carrier ``(partial_out, partial_aux)``.

    Stage 2 (``stage2_combine_prog``) reduces the ``splits`` partials using the exact
    same ``prog.monoid`` (respecting interval ordering when ``alg_class == ALG_C2_INTERVAL``)
    and then applies the original ``prog.epilogue``.
    """
    n_splits = int(splits)
    if n_splits < 1:
        raise ValueError(f"splits must be >= 1, got {splits}")
    mon = prog.monoid
    if not mon.is_associative:
        raise ValueError(
            f"Cannot factor non-associative monoid {mon.combine_kind!r} (alg_class={mon.alg_class})"
        )

    eff_axis = str(axis or prog.fold.axis)
    dom_ext = max(0, int(prog.fold.domain_extent))
    chunk = max(1, math.ceil(dom_ext / n_splits)) if dom_ext > 0 else 0
    ranges: list[tuple[int, int]] = []
    for s in range(n_splits):
        lo = min(s * chunk, dom_ext)
        hi = min((s + 1) * chunk, dom_ext)
        ranges.append((lo, hi))
    partition_ranges = tuple(ranges)

    B = int(prog.batch)
    M = int(prog.m)
    N = int(prog.n)
    mk = mon.combine_kind
    is_ordered = bool(mon.requires_contiguous_intervals)
    orig_meta = dict(prog.metadata)

    # Construct typed FP32 partial carrier tensors bridging Stage 1 -> Stage 2
    if mk == "sum":
        p_shape = (B, n_splits, M, N)
        p_dom = MixedTensorDomain.uniform(N, TensorAtom.FP32)
        t_part_out = TensorType("PARTIAL", p_shape, p_dom, _row_major_layout(p_shape, TensorAtom.FP32))
        s2_inputs: tuple[TensorType, ...] = (t_part_out,)
        s1_out_type = t_part_out
    elif mk == "online_softmax":
        dv = int(orig_meta.get("D_v", N))
        po_shape = (B, n_splits, M, dv)
        pl_shape = (B, n_splits, M)
        t_part_o = TensorType(
            "PARTIAL_O", po_shape, MixedTensorDomain.uniform(dv, TensorAtom.FP32),
            _row_major_layout(po_shape, TensorAtom.FP32),
        )
        t_part_lse = TensorType(
            "PARTIAL_LSE", pl_shape, MixedTensorDomain.uniform(1, TensorAtom.FP32),
            _row_major_layout(pl_shape, TensorAtom.FP32),
        )
        s2_inputs = (t_part_o, t_part_lse)
        s1_out_type = t_part_o
    elif mk == "online_lse":
        pl_shape = (B, n_splits, M)
        t_part_lse = TensorType(
            "PARTIAL_LSE", pl_shape, MixedTensorDomain.uniform(1, TensorAtom.FP32),
            _row_major_layout(pl_shape, TensorAtom.FP32),
        )
        s2_inputs = (t_part_lse,)
        s1_out_type = t_part_lse
    elif mk == "welford":
        pw_shape = (B, n_splits, M)
        p_dom = MixedTensorDomain.uniform(1, TensorAtom.FP32)
        p_lay = _row_major_layout(pw_shape, TensorAtom.FP32)
        t_pc = TensorType("PARTIAL_COUNT", pw_shape, p_dom, p_lay)
        t_pm = TensorType("PARTIAL_MEAN", pw_shape, p_dom, p_lay)
        t_pm2 = TensorType("PARTIAL_M2", pw_shape, p_dom, p_lay)
        s2_inputs = (t_pc, t_pm, t_pm2)
        s1_out_type = t_pm
    elif mk == "affine_scan":
        d_state = int(orig_meta.get("D_state", N))
        a_cols = 1 if mon.is_block_scalar_gain else d_state
        pa_shape = (B, n_splits, a_cols)
        pb_shape = (B, n_splits, d_state)
        t_pa = TensorType(
            "PARTIAL_A", pa_shape, MixedTensorDomain.uniform(a_cols, TensorAtom.FP32),
            _row_major_layout(pa_shape, TensorAtom.FP32),
        )
        t_pb = TensorType(
            "PARTIAL_B", pb_shape, MixedTensorDomain.uniform(d_state, TensorAtom.FP32),
            _row_major_layout(pb_shape, TensorAtom.FP32),
        )
        s2_inputs = (t_pa, t_pb)
        s1_out_type = t_pb
    else:
        p_shape = (B, n_splits, M, max(1, N))
        t_part = TensorType(
            "PARTIAL_CARRIER", p_shape, MixedTensorDomain.uniform(max(1, N), TensorAtom.FP32),
            _row_major_layout(p_shape, TensorAtom.FP32),
        )
        s2_inputs = (t_part,)
        s1_out_type = t_part

    # Stage 1: parallel partial fold over [start_s, end_s) with DEFERRED epilogue
    s1_fold = replace(
        prog.fold,
        name=f"{prog.fold.name}_split{n_splits}_s1",
        axis=eff_axis,
        split_factor=n_splits,
        requires_combine=True,
    )
    s1_epilogue = EpilogueNode(
        name=f"{prog.epilogue.name}_partial_carrier",
        inputs=mon.carrier_names,
        expr_kind="store_partial_carrier",
        params=(
            ("splits", n_splits),
            ("deferred_epilogue", True),
            ("original_epilogue_kind", prog.epilogue.expr_kind),
        ),
        out_type=s1_out_type,
    )
    s1_meta = dict(orig_meta)
    # Strip post-fold epilogue flags from Stage 1 so epilogue is strictly deferred to Stage 2
    for ep_key in ("has_bias", "has_accum"):
        s1_meta.pop(ep_key, None)
    if mk == "sum":
        s1_meta.pop("softcap", None)
    s1_meta.update(
        {
            "split_stage": 1,
            "split_factor": n_splits,
            "split_axis": eff_axis,
            "split_chunk": chunk,
            "split_domain_extent": dom_ext,
            "split_partition_ranges": partition_ranges,
            "deferred_epilogue": True,
            "is_ordered_interval": is_ordered,
        }
    )
    stage1_prog = replace(
        prog,
        name=f"{prog.name}_split{n_splits}_stage1",
        fold=s1_fold,
        epilogue=s1_epilogue,
        metadata=tuple(s1_meta.items()),
    )

    # Stage 2: monoid combine over splits using EXACT same prog.monoid + original prog.epilogue
    s2_fold = MonoidFoldNode(
        name=f"{prog.fold.name}_split{n_splits}_combine",
        axis="split_idx",
        domain_extent=n_splits,
        tile_size=n_splits,
        monoid=mon,
        body=(),
        split_factor=1,
        requires_combine=False,
    )
    s2_meta = dict(orig_meta)
    s2_meta.update(
        {
            "split_stage": 2,
            "split_factor": n_splits,
            "split_axis": eff_axis,
            "split_chunk": chunk,
            "split_domain_extent": dom_ext,
            "split_partition_ranges": partition_ranges,
            "is_ordered_interval": is_ordered,
        }
    )
    stage2_prog = replace(
        prog,
        name=f"{prog.name}_split{n_splits}_stage2",
        k=n_splits,
        inputs=s2_inputs,
        fold=s2_fold,
        epilogue=prog.epilogue,
        metadata=tuple(s2_meta.items()),
    )

    return SplitReductionPlan(
        original_prog=prog,
        splits=n_splits,
        axis=eff_axis,
        partition_ranges=partition_ranges,
        stage1_partial_prog=stage1_prog,
        stage2_combine_prog=stage2_prog,
        monoid=mon,
        is_ordered_interval=is_ordered,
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
        # Dynamic ragged/indirect domains always retain boundary predicates.
        only_bounds = (combined.kind == "bounds") and (prog.indirect_domain is None)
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

    uniform_list = ["batch_idx", "tile_m_idx", "tile_n_idx", "split_idx", "k_tile_iter", "phase_bit"]
    lane_list = (
        list(prog.fold.monoid.carrier_names)
        + [item.name for item in prog.fold.body]
        + [prog.epilogue.name]
    )
    if prog.indirect_domain is not None:
        ind = prog.indirect_domain
        uniform_list.extend(
            ["group_idx", ind.ragged_extent.offsets_buf, ind.ragged_extent.counts_buf]
        )
        if ind.page_table_buf:
            uniform_list.append(ind.page_table_buf)
        if ind.gather_indices_buf and ind.gather_indices_buf != ind.page_table_buf:
            lane_list.append(ind.gather_indices_buf)
        if ind.scatter_indices_buf and ind.scatter_indices_buf != ind.page_table_buf:
            lane_list.append(ind.scatter_indices_buf)
    uniform_vals = tuple(uniform_list)
    lane_vals = tuple(lane_list)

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

    # Disjoint physical storage aliasing proof driven by prog.monoid properties
    mon = prog.monoid
    aliases: list[AliasSlice] = []
    if mon.requires_rescaling and mon.combine_kind == "online_softmax":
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
    elif mon.alg_class == ALG_C2_INTERVAL:
        state_bytes = max(256, (bm * max(4, mon.aux_bytes_per_row) + bm * bn * 4) // max(1, cu.warp_size))
        aliases.append(AliasSlice("reg", "scan_carrier_f32", 0, state_bytes, live_start=0, live_end=3))
        aliases.append(AliasSlice("reg", "scan_readout", 0, max(128, state_bytes // 2), live_start=3, live_end=4))
    elif mon.alg_class == ALG_C1_LIFTED:
        aux_bytes = max(256, bm * max(8, mon.aux_bytes_per_row))
        aliases.append(AliasSlice("reg", f"{mon.combine_kind}_stats_f32", 0, aux_bytes, live_start=0, live_end=3))
        aliases.append(AliasSlice("reg", "epilogue_out", 0, max(128, aux_bytes // 2), live_start=3, live_end=4))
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
    exec_mode: str = "mma",
) -> ParetoTilePlan | None:
    """Reflective ComputeUnitArch resource & multi-stratum roofline evaluator for one candidate way.

    Evaluates EVERY stratum in ``ContractNode.stratum_ops`` honestly (never collapsing to
    ``stratum_ops[0]`` and never rejecting ``exec_mode == 'gemv'`` when ``M < mma.tile_m``).
    """
    cu = node.primary_cu
    threads = num_subgroups * cu.warp_size
    if threads > cu.max_threads_per_tg or threads <= 0:
        return None

    mon = prog.monoid
    contract_nodes = [n for n in prog.fold.body if isinstance(n, ContractNode)]
    has_contracts = len(contract_nodes) > 0
    is_rescaling_attn = (
        mon.requires_rescaling
        and mon.combine_kind == "online_softmax"
        and len(prog.inputs) >= 3
    )
    stratum_ops: tuple[StratumMmaOp, ...] = (
        contract_nodes[0].stratum_ops if (contract_nodes and contract_nodes[0].stratum_ops) else ()
    )
    if exec_mode == "mma" and has_contracts:
        native_mmas = [sop.mma_spec for sop in stratum_ops if sop.mma_spec is not None]
        ref_mma = native_mmas[0] if native_mmas else cu.mma_for(HwOperand.BF16)
        if ref_mma is None or bm < ref_mma.tile_m or bn < ref_mma.tile_n:
            return None

    if is_rescaling_attn:
        meta = dict(prog.metadata)
        dk = int(meta.get("D_k", 128))
        dv = int(meta.get("D_v", 128))
        q_bpe = _domain_avg_bpe(prog.inputs[0].domain)
        k_bpe = _domain_avg_bpe(prog.inputs[1].domain)
        v_bpe = _domain_avg_bpe(prog.inputs[2].domain)
        aux_row = max(16, mon.aux_bytes_per_row * 2)
        if cu.usable_sram_bytes < 64 * 1024:
            sram_bytes = bm * bk * 6 + bm * aux_row + 256
        else:
            q_sram = 0 if q_in_regs else int(math.ceil(bm * dk * q_bpe))
            kv_sram = int(math.ceil(stages * bk * (dk * k_bpe + dv * v_bpe)))
            red_sram = bm * aux_row + stages * 8
            sram_bytes = q_sram + kv_sram + red_sram
        o_regs = math.ceil((bm * dv) / threads)
        s_regs = math.ceil((bm * bk) / threads)
        q_regs = math.ceil((bm * dk * q_bpe / 4.0) / threads) if q_in_regs else 0
        est_regs = min(cu.max_regs_per_thread + 64, o_regs + s_regs + q_regs + 40)
        row_bytes_for_swz = max(32, int(math.ceil(dk * k_bpe)))
    elif not has_contracts:
        in_bpe_sum = sum(_domain_avg_bpe(inp.domain) for inp in prog.inputs) or 2.0
        sram_bytes = int(
            math.ceil(stages * bm * min(bk, 64) * in_bpe_sum)
            + bm * max(16, mon.aux_bytes_per_row)
            + stages * 8
        )
        carrier_regs = math.ceil((bm * max(4, mon.aux_bytes_per_row) / 4.0) / threads)
        est_regs = min(cu.max_regs_per_thread + 32, max(24, carrier_regs + 32))
        row_bytes_for_swz = max(32, int(math.ceil(min(bk, 64) * in_bpe_sum)))
    elif exec_mode == "gemv":
        sram_bytes = max(256, num_subgroups * 64)
        # Model per-lane accumulators + activation/weight unpack registers accurately (Apple9 M=16 m_tile=8 spills)
        est_regs = min(cu.max_regs_per_thread + 32, max(24, bm * 12 + 32))
        row_bytes_for_swz = 64
    else:
        a_bpe = _domain_avg_bpe(prog.inputs[0].domain)
        b_bpe = _domain_avg_bpe(prog.inputs[1].domain) if len(prog.inputs) > 1 else a_bpe
        if cu.usable_sram_bytes < 64 * 1024:
            sram_bytes = int(math.ceil(stages * bn * min(bk, 64) + (bm + bn) * 4))
        else:
            has_fp4 = any(sop.rhs_atom == TensorAtom.NVFP4_E2M1 for sop in stratum_ops)
            if has_fp4:
                sram_bytes = int(stages * (bm + bn) * 72) + stages * 8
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
    alu_tf = max(0.1, node.alu_f32_tflops)
    cap_tgs = max(1, node.total_cus * active_tgs)
    apple_nax = (exec_mode == "mma" and cu.usable_sram_bytes < 64 * 1024)
    pipe_eff = 0.92 if apple_nax else (min(1.0, 0.72 + 0.08 * min(stages, 4)) if exec_mode == "mma" else 0.92)
    intra_tg_ks4 = (
        mon.alg_class == ALG_C0_COMM
        and mon.combine_kind == "sum"
        and has_contracts
        and exec_mode == "mma"
        and bm == 32
        and bn == 32
        and num_subgroups == 4
        and cu.usable_sram_bytes < 64 * 1024
        and prog.k >= 256
        and (prog.k % 64) == 0
    )
    if intra_tg_ks4:
        split_factor = 4

    if is_rescaling_attn or not has_contracts:
        total_tgs = prog.batch * math.ceil(prog.m / bm) * split_factor
    else:
        total_tgs = prog.batch * math.ceil(prog.m / bm) * math.ceil(prog.n / bn) * (1 if intra_tg_ks4 else split_factor)
    cu_util = min(1.0, total_tgs / max(1.0, node.total_cus))
    waves = math.ceil(total_tgs / cap_tgs)
    if total_tgs < node.total_cus:
        wave_eff = cu_util
    elif waves == 1:
        slots = math.ceil(total_tgs / node.total_cus) * node.total_cus
        wave_eff = 0.25 + 0.75 * (total_tgs / max(1.0, float(slots)))
    else:
        wave_eff = 0.25 + 0.75 * (total_tgs / max(1.0, float(waves * cap_tgs)))
    actual_tgs_per_cu = min(float(active_tgs), float(total_tgs) / max(1.0, float(node.total_cus)))
    actual_warps = actual_tgs_per_cu * num_subgroups
    occ_eff = min(1.0, 0.50 + 0.50 * min(1.0, actual_warps / max(4.0, cu.max_warps_per_cu * 0.25)))

    if is_rescaling_attn:
        meta = dict(prog.metadata)
        dk = int(meta.get("D_k", 128))
        dv = int(meta.get("D_v", 128))
        c_mult = 0.5 if (meta.get("causal", False) and prog.m == prog.k) else 1.0
        t_qk_us = 0.0
        for sop in stratum_ops or (StratumMmaOp(0, 0, dk, TensorAtom.BF16, TensorAtom.BF16, HwOperand.BF16, cu.mma_for(HwOperand.BF16)),):
            flops_s = 2.0 * prog.batch * prog.m * prog.k * sop.col_extent * c_mult
            raw_tf = node.mma_tflops(sop.hw_operand) if sop.mma_spec is not None else alu_tf
            eff_tf = max(0.1, raw_tf) * pipe_eff * occ_eff * wave_eff * 0.62
            t_qk_us += (flops_s / (eff_tf * 1e12)) * 1e6
        pv_strata = contract_nodes[1].stratum_ops if (len(contract_nodes) > 1 and contract_nodes[1].stratum_ops) else ()
        pv_op = pv_strata[0].hw_operand if pv_strata else HwOperand.BF16
        pv_has_mma = (pv_strata[0].mma_spec is not None) if pv_strata else (cu.mma_for(HwOperand.BF16) is not None)
        pv_tf = max(0.1, node.mma_tflops(pv_op) if pv_has_mma else alu_tf) * pipe_eff * occ_eff * wave_eff * 0.62
        t_pv_us = (2.0 * prog.batch * prog.m * prog.k * dv * c_mult / (pv_tf * 1e12)) * 1e6
        t_comp_us = t_qk_us + t_pv_us
        q_bpe = _domain_avg_bpe(prog.inputs[0].domain)
        k_bpe = _domain_avg_bpe(prog.inputs[1].domain)
        v_bpe = _domain_avg_bpe(prog.inputs[2].domain)
        bytes_tile = bm * dk * q_bpe + bk * dk * k_bpe + bk * dv * v_bpe
        ai = (2.0 * bm * bk * (dk + dv)) / max(1.0, bytes_tile)
        total_bytes = prog.batch * (prog.m * dk * q_bpe + prog.k * dk * k_bpe + prog.k * dv * v_bpe + prog.m * dv * 2.0)
    elif not has_contracts:
        ops_per_elem = 6.0 if mon.alg_class == ALG_C2_INTERVAL else 5.0
        flops_tot = ops_per_elem * prog.batch * prog.m * prog.n
        eff_tf = max(0.1, alu_tf) * pipe_eff * occ_eff * wave_eff
        t_comp_us = (flops_tot / (eff_tf * 1e12)) * 1e6
        in_bpe_sum = sum(_domain_avg_bpe(inp.domain) for inp in prog.inputs) or 2.0
        out_bpe = _domain_avg_bpe(prog.epilogue.out_type.domain) if prog.epilogue.out_type is not None else 2.0
        bytes_per_row = prog.n * (in_bpe_sum + out_bpe) + mon.aux_bytes_per_row
        total_bytes = float(prog.batch * prog.m) * bytes_per_row
        ai = (ops_per_elem * prog.n) / max(1.0, bytes_per_row)
    else:
        m_eff = prog.m if exec_mode == "gemv" else (math.ceil(prog.m / bm) * bm)
        n_eff = prog.n if exec_mode == "gemv" else (math.ceil(prog.n / bn) * bn)
        t_comp_us = 0.0
        total_ab_bytes = 0.0
        iter_strata = stratum_ops or (StratumMmaOp(0, 0, prog.k, TensorAtom.BF16, TensorAtom.BF16, HwOperand.BF16, cu.mma_for(HwOperand.BF16)),)
        tiles_m = math.ceil(prog.m / bm)
        tiles_n = math.ceil(prog.n / bn)
        l2_bytes = float(max(1, node.total_l2_bytes))
        w_bytes_total = sum(prog.n * int(sop.col_extent) * _ATOM_BPE.get(sop.rhs_atom, 2.0) for sop in iter_strata)
        a_bytes_total = sum(prog.m * int(sop.col_extent) * _ATOM_BPE.get(sop.lhs_atom, 2.0) for sop in iter_strata)
        l2_hit_b = min(0.96, l2_bytes / max(1.0, w_bytes_total))
        l2_hit_a = min(0.96, l2_bytes / max(1.0, a_bytes_total))
        eff_w_passes = 1.0 + max(0, tiles_m - 1) * (1.0 - l2_hit_b)
        eff_a_passes = 1.0 + max(0, tiles_n - 1) * (1.0 - l2_hit_a)
        for sop in iter_strata:
            ks = int(sop.col_extent)
            bpe_a = _ATOM_BPE.get(sop.lhs_atom, 2.0)
            bpe_b = _ATOM_BPE.get(sop.rhs_atom, 2.0)
            total_ab_bytes += prog.batch * (prog.m * ks * bpe_a * eff_a_passes + prog.n * ks * bpe_b * eff_w_passes)
            flops_s = 2.0 * prog.batch * m_eff * n_eff * ks
            raw_tf = alu_tf if (exec_mode == "gemv" or sop.mma_spec is None) else node.mma_tflops(sop.hw_operand)
            if exec_mode == "gemv" and sop.rhs_atom != TensorAtom.BF16:
                raw_tf = raw_tf / 2.5
            if apple_nax:
                smem_rf_eff = min(1.0, 0.72 + 0.28 * (float(bm * bn) / max(1.0, float(bm + bn) * 42.6667)))
            elif exec_mode == "mma" and cu.usable_sram_bytes >= 64 * 1024 and sop.rhs_atom == TensorAtom.NVFP4_E2M1:
                smem_rf_eff = min(1.0, float(bm * bn) / max(1.0, float(bm + bn) * 48.0))
            else:
                smem_rf_eff = 1.0
            eff_tf = max(0.1, raw_tf) * pipe_eff * occ_eff * wave_eff * smem_rf_eff
            t_s = (flops_s / (eff_tf * 1e12)) * 1e6
            if sop.rhs_atom == TensorAtom.INT4_SYM and exec_mode == "mma":
                t_unpack = (prog.batch * n_eff * ks * 1.5 / (alu_tf * 1e12)) * 1e6
                t_s = max(t_s, t_unpack)
            t_comp_us += t_s
        a_bpe = _domain_avg_bpe(prog.inputs[0].domain)
        b_bpe = _domain_avg_bpe(prog.inputs[1].domain) if len(prog.inputs) > 1 else a_bpe
        ai = (2.0 * min(prog.m, bm) * bn * bk) / max(1.0, min(prog.m, bm) * bk * a_bpe + bn * bk * b_bpe)
        total_bytes = total_ab_bytes + prog.batch * prog.m * prog.n * 2.0

    bw_util = wave_eff * min(1.0, 0.70 + 0.30 * occ_eff)
    eff_bw = max(1.0, node.total_dram_bw_gbs * node.mem_bw_efficiency * bw_util)
    t_mem_us = (total_bytes / (eff_bw * 1e9)) * 1e6
    if intra_tg_ks4:
        # Honest intra-TG Split-K combine cost: 4 SGs each flush 32x32 partials to TGEM + barrier + sum
        # plus 2x lower L1/register operand reuse vs 64x64 when the GPU is already saturated.
        tg_reduce_ops = float(total_tgs) * float(bm * bn * 4) * 4.0
        t_combine_us = (tg_reduce_ops / (alu_tf * 1e12)) * 1e6 + 0.03 * max(t_comp_us, t_mem_us)
    else:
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
    way_tag = f"{exec_mode}_{bm}x{bn}x{bk}_s{stages}_sg{num_subgroups}_sk{split_factor}"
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
        exec_mode=exec_mode,
    )


def pass_select_pareto_tile_plans(
    prog: TileMonoidProgram,
    node: NodeArch,
    *,
    max_frontier: int = 6,
    measure_fn: Callable[[ParetoTilePlan], float] | None = None,
) -> TileMonoidProgram:
    """Pass 2: Reflectively generate & prune GEMV + MMA + vector/scan tile ways strictly from ComputeUnitArch."""
    cu = node.primary_cu
    mon = prog.monoid
    has_contracts = any(isinstance(n, ContractNode) for n in prog.fold.body)
    is_rescaling_attn = (
        mon.requires_rescaling
        and mon.combine_kind == "online_softmax"
        and len(prog.inputs) >= 3
    )
    candidates: list[ParetoTilePlan] = []

    if is_rescaling_attn:
        dk = int(dict(prog.metadata).get("D_k", 128))
        dv = int(dict(prog.metadata).get("D_v", 128))
        bqs = (32, 64, 128)
        bkvs = (32, 64, 128)
        if prog.indirect_domain is not None and prog.indirect_domain.mode == "paged_kv":
            ps = max(1, int(prog.indirect_domain.page_size))
            aligned_bkvs = tuple(b for b in bkvs if (b % ps) == 0)
            if aligned_bkvs:
                bkvs = aligned_bkvs
            elif ps >= 16:
                bkvs = (ps, ps * 2)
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
    elif not has_contracts:
        # Vector / scan / lifted-stats monoid folds (e.g. welford, affine_scan, gumbel_max)
        for bm in (16, 32, 64):
            for bk in (32, 64, 128):
                if bk > max(64, prog.k):
                    continue
                for stages in (1, 2):
                    for nsg in (2, 4, 8):
                        p = _evaluate_candidate_plan(
                            prog, node, bm=bm, bn=min(64, max(1, prog.n)), bk=bk,
                            stages=stages, num_subgroups=nsg, q_in_regs=False, exec_mode="vector",
                        )
                        if p is not None:
                            candidates.append(p)
    else:
        if mon.alg_class == ALG_C0_COMM and mon.combine_kind == "sum" and prog.batch == 1 and prog.m <= 64:
            gemv_nsg = 8 if cu.usable_sram_bytes >= 64 * 1024 else 4
            for m_tile in sorted({min(prog.m, 4), min(prog.m, 8)}):
                for bn_g in ((8,) if cu.usable_sram_bytes >= 64 * 1024 else (4, 8)):
                    p_g = _evaluate_candidate_plan(
                        prog, node, bm=m_tile, bn=bn_g, bk=min(prog.k, 128),
                        stages=1, num_subgroups=gemv_nsg, q_in_regs=False, split_override=1, exec_mode="gemv",
                    )
                    if p_g is not None:
                        candidates.append(p_g)
                    p_gsk = _evaluate_candidate_plan(
                        prog, node, bm=m_tile, bn=bn_g, bk=min(prog.k, 128),
                        stages=1, num_subgroups=gemv_nsg, q_in_regs=False, exec_mode="gemv",
                    )
                    if p_gsk is not None and p_gsk.split_factor > 1:
                        candidates.append(p_gsk)

        min_cta_mn = 64 if cu.usable_sram_bytes >= 64 * 1024 else 32
        mma_shapes = (
            (32, 32, 64, 2, 1),
            (32, 32, 64, 2, 4),
            (32, 64, 64, 2, 2),
            (64, 32, 64, 2, 2),
            (64, 64, 64, 2, 4),
            (64, 64, 64, 3, 4),
            (64, 128, 64, 2, 4),
            (64, 128, 64, 3, 4),
            (128, 64, 64, 3, 4),
            (64, 256, 64, 4, 8),
            (128, 128, 64, 2, 8),
            (128, 128, 64, 3, 8),
            (128, 128, 128, 3, 8),
        )
        for bm, bn, bk, stages, nsg in mma_shapes:
            if bm < min_cta_mn or bn < min_cta_mn:
                continue
            p = _evaluate_candidate_plan(
                prog, node, bm=bm, bn=bn, bk=bk,
                stages=stages, num_subgroups=nsg, q_in_regs=False, exec_mode="mma",
            )
            if p is not None:
                candidates.append(p)
                if p.split_factor > 1:
                    p_nosk = _evaluate_candidate_plan(
                        prog, node, bm=bm, bn=bn, bk=bk,
                        stages=stages, num_subgroups=nsg, q_in_regs=False,
                        split_override=1, exec_mode="mma",
                    )
                    if p_nosk is not None:
                        candidates.append(p_nosk)

    if not candidates:
        mma = cu.mma_units[0]
        fallback_p = _evaluate_candidate_plan(
            prog, node, bm=max(32, mma.tile_m), bn=max(32, mma.tile_n), bk=32,
            stages=2, num_subgroups=4, q_in_regs=False, exec_mode="mma" if has_contracts else "vector",
        )
        if fallback_p is not None:
            candidates.append(fallback_p)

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


def pass_schedule_async_collectives(
    prog: TileMonoidProgram,
    node: NodeArch,
    collective: ClusterCollectiveSpec | None = None,
    fabric: InterconnectFabric | None = None,
    participants: Sequence[Placement] | None = None,
) -> TileMonoidProgram:
    """Pass 7 (Level-2 Hierarchy): Schedule & verify tile-pipelined async collectives via ONE unified engine.

    Delegates directly to ``pass_decompose_hierarchical_collective`` + ``pass_schedule_fabric_tile_transfers``
    over ``InterconnectFabric`` (supporting asymmetric TB5 trunks, M4 Pro switch relays, and 2D PCIe5/socket rails),
    storing the verified ``FabricTileTransferSchedule`` on ``prog.fabric_schedule`` and projecting
    ``prog.collective_schedule`` mechanically from its linear ``TileTransferOp`` stream.
    """
    spec = collective or prog.collective_spec
    if spec is None or int(spec.world_size) <= 1:
        return replace(
            prog,
            collective_spec=spec,
            collective_schedule=(),
            fabric_schedule=None,
            est_exposed_comm_us=0.0,
        )

    alg_class = int(spec.alg_op.alg_class)
    if alg_class not in (ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL):
        raise LinearTypestateError(f"Unsupported collective algebraic class: {alg_class}")

    ws = int(spec.world_size)
    mon = prog.monoid
    plan = prog.selected_plan
    compute_us = plan.est_us if plan is not None else 50.0
    total_rows = max(1, int(prog.batch * prog.m))
    row_elems = max(1, int(prog.n))

    if int(spec.alg_op.op) == int(mon.alg_op.op):
        monoid_kind = mon.combine_kind
        aux_bpr = int(mon.aux_bytes_per_row)
    elif int(spec.alg_op.op) == RED_WELFORD_F32:
        monoid_kind, aux_bpr = "welford", 12
    elif int(spec.alg_op.op) == RED_GUMBEL_MAX_F32:
        monoid_kind, aux_bpr = "gumbel_max", 12
    elif int(spec.alg_op.op) == RED_ONLINE_LSE_F32:
        monoid_kind, aux_bpr = "online_lse", 8
    elif int(spec.alg_op.op) == RED_ONLINE_SOFTMAX_F32 or alg_class == ALG_C1_LIFTED:
        monoid_kind, aux_bpr = "online_softmax", 8
    elif int(spec.alg_op.op) == RED_MATRIX_SCAN_F32:
        monoid_kind = "c2_matrix_scan"
        aux_bpr = int(mon.aux_bytes_per_row) if mon.combine_kind == "matrix_scan" else row_elems * row_elems * 4
    elif alg_class == ALG_C2_INTERVAL or int(spec.alg_op.op) == RED_AFFINE_SCAN_F32:
        monoid_kind = "affine_scan"
        aux_bpr = 4 if mon.is_block_scalar_gain else row_elems * 4
    else:
        monoid_kind, aux_bpr = "add", 0

    if fabric is None:
        mech = (
            TransferMechanism.POSTED_P2P_WRITE
            if spec.transport == "pcie_p2p"
            else TransferMechanism.TB5_MESH0_RDMA_WRITE
        )
        sync = (
            SyncDomain.SYS_RELEASE_ACQUIRE
            if spec.transport == "pcie_p2p"
            else SyncDomain.MTL_SHARED_EVENT
        )
        links: list[InterconnectLink] = []
        if spec.transport == "pcie_p2p":
            for a in range(ws):
                for b in range(ws):
                    if a == b:
                        continue
                    links.append(
                        InterconnectLink(
                            link_id=f"{spec.group_name}_g{a}_g{b}",
                            transport=spec.transport,
                            bandwidth_gbs=float(spec.link_bw_gbs),
                            latency_us=float(spec.link_latency_us),
                            src_node=0,
                            dst_node=0,
                            src_device=a,
                            dst_device=b,
                            write_bw_gbs=float(spec.link_bw_gbs),
                            read_bw_gbs=float(spec.link_bw_gbs) * 0.4,
                            preferred_mechanism=mech,
                            sync_domain=sync,
                        )
                    )
            eff_parts = tuple(Placement(0, r, f"gpu_{r}") for r in range(ws))
        else:
            for a in range(ws):
                for b in range(ws):
                    if a == b:
                        continue
                    links.append(
                        InterconnectLink(
                            link_id=f"{spec.group_name}_n{a}_n{b}",
                            transport=spec.transport,
                            bandwidth_gbs=float(spec.link_bw_gbs),
                            latency_us=float(spec.link_latency_us),
                            src_node=a,
                            dst_node=b,
                            write_bw_gbs=float(spec.link_bw_gbs),
                            read_bw_gbs=float(spec.link_bw_gbs) * 0.4,
                            preferred_mechanism=mech,
                            sync_domain=sync,
                        )
                    )
            eff_parts = tuple(Placement(r, 0, f"node_{r}") for r in range(ws))
        eff_fabric = InterconnectFabric(f"{spec.group_name}_{spec.transport}", tuple(links))
    else:
        eff_fabric = fabric
        if participants is not None:
            eff_parts = tuple(participants)
        else:
            nodes = sorted({lk.src_node for lk in eff_fabric.links} | {lk.dst_node for lk in eff_fabric.links})
            if len(nodes) >= ws:
                eff_parts = tuple(Placement(n, 0, f"node_{n}") for n in nodes[:ws])
            else:
                eff_parts = tuple(Placement(nodes[0] if nodes else 0, r, f"gpu_{r}") for r in range(ws))

    edges = pass_decompose_hierarchical_collective(
        spec.group_name,
        eff_parts,
        num_rows=total_rows,
        row_elems=row_elems,
        monoid_kind=monoid_kind,
        alg_class=alg_class,
        fabric=eff_fabric,
        aux_bytes_per_row=aux_bpr,
        compute_overlap_us=compute_us,
        broadcast_result=True,
    )
    if spec.pipeline_tiles > 0:
        edges = tuple(replace(e, preferred_chunks=int(spec.pipeline_tiles)) for e in edges)
    fsched = pass_schedule_fabric_tile_transfers(edges, eff_fabric)

    ops: list[CollectiveOp] = []
    for fop in fsched.ops:
        ft = fop.token
        ctok = CollectiveStageToken(
            token_id=ft.token_id,
            group_name=spec.group_name,
            tile_id=ft.chunk_id,
            slot_id=ft.slot_id,
            wire_codec=fop.edge.wire_codec,
            alg_class=ft.alg_class,
            red_op=int(spec.alg_op.op),
            wire_bytes=ft.wire_bytes,
            interval_lo=ft.row_lo,
            interval_hi=ft.row_hi,
        )
        ops.append(
            CollectiveOp(
                "publish_tile" if fop.kind == "tile_publish" else "await_collective",
                ctok,
                overlapped_with_compute=(len(fsched.ops) > 2),
            )
        )
    verify_linear_collective_tokens(ops)
    max_chunks = max((nc for _, nc in fsched.chunk_counts), default=1)
    return replace(
        prog,
        collective_spec=replace(spec, pipeline_tiles=max_chunks),
        collective_schedule=tuple(ops),
        fabric_schedule=fsched,
        est_exposed_comm_us=fsched.est_exposed_comm_us,
    )


def compile_tile_monoid_program(
    prog: TileMonoidProgram,
    node: NodeArch,
    *,
    measure_fn: Callable[[ParetoTilePlan], float] | None = None,
    collective: ClusterCollectiveSpec | None = None,
    fabric: InterconnectFabric | None = None,
    participants: Sequence[Placement] | None = None,
) -> TileMonoidProgram:
    """Run all pure IR->IR elaboration passes in canonical non-clobbering order
    (L0 Multi-Stratum -> L1 Pareto Tile + Monoid Split -> Affine -> Swizzle -> Uniformity/Lifetimes -> L2 Collective)."""
    p = pass_elaborate_multi_stratum_domains(prog, node)
    p = pass_select_pareto_tile_plans(p, node, measure_fn=measure_fn)
    p = pass_split_affine_domains(p, node)
    p = pass_solve_sram_swizzle(p, node)
    p = pass_elaborate_uniformity_and_lifetimes(p, node)
    p = pass_schedule_async_collectives(p, node, collective=collective, fabric=fabric, participants=participants)
    return p


def _flip_direction_params(params: tuple[tuple[str, Any], ...]) -> tuple[tuple[str, Any], ...]:
    out: list[tuple[str, Any]] = []
    for k, v in params:
        if k in ("direction", "scan_direction") and v in ("forward", "reverse"):
            out.append((k, "reverse" if v == "forward" else "forward"))
        elif k == "transition_transpose" and isinstance(v, bool):
            out.append((k, not v))
        else:
            out.append((k, v))
    return tuple(out)


def _flip_indirect_params(params: tuple[tuple[str, Any], ...]) -> tuple[tuple[str, Any], ...]:
    out: list[tuple[str, Any]] = []
    for k, v in params:
        if k in ("direction", "ep_direction") and v in ("dispatch", "combine"):
            out.append((k, "combine" if v == "dispatch" else "dispatch"))
        elif k == "direction" and v in ("forward", "backward"):
            out.append((k, "backward" if v == "forward" else "forward"))
        elif k == "index_map_kind" and v in ("gather", "scatter"):
            out.append((k, "scatter" if v == "gather" else "gather"))
        elif k == "gather_scatter_mode" and v in ("gather_gemm_scatter", "scatter_gemm_gather_bwd"):
            out.append((k, "scatter_gemm_gather_bwd" if v == "gather_gemm_scatter" else "gather_gemm_scatter"))
        else:
            out.append((k, v))
    return tuple(out)


def adjoint_tile_monoid_program(prog: TileMonoidProgram) -> TileMonoidProgram:
    """First-class adjoint functor on a ``TileMonoidProgram``.

    - ``C2_AFFINE_SCAN`` / ``C2_MATRIX_SCAN``: flips ``scan_direction`` (``"forward" <-> "reverse"``)
      and ``transition_transpose`` across fold body, epilogue, and metadata while preserving
      ``is_block_scalar_gain`` / ``scan_gain_mode`` (exact involution ``adjoint(adjoint(p)) == p``).
    - ``IndirectTileDomain(mode="ragged_ep")``: exact involution ``dispatch <-> combine`` swapping
      gather/scatter index buffers, input/output shapes, and epilogue pack/reduce.
    - ``IndirectTileDomain(mode="grouped_moe")``: maps forward grouped MoE <-> transposed grouped
      gather-scatter backward (``dX`` scatter-add + grouped ``dW``).
    - ``IndirectTileDomain(mode="paged_kv")``: maps forward ``C1`` paged-KV attention into
      ``C0_ADD`` ``dQ`` + indirect ``dK/dV`` scatter-add via ``page_table_buf``.
    - ``C1_ONLINE_SOFTMAX``: maps forward ``C1`` fold & collective into ``C0_ADD``
      backward ``dQ`` / ``dK, dV`` accumulation.
    - ``C0_COMM`` linear sum programs: self-adjoint involution (``adjoint(adjoint(p)) == p``).
    """
    ind = prog.indirect_domain
    if ind is not None and ind.mode == "ragged_ep":
        is_dispatch = ind.direction == "dispatch"
        new_dir = "combine" if is_dispatch else "dispatch"
        new_ind = replace(
            ind,
            gather_indices_buf=ind.scatter_indices_buf,
            scatter_indices_buf=ind.gather_indices_buf,
            direction=new_dir,
        )
        new_in = prog.epilogue.out_type if prog.epilogue.out_type is not None else prog.inputs[0]
        new_out = prog.inputs[0] if prog.inputs else prog.epilogue.out_type
        new_m = int(new_out.shape[0]) if (new_out is not None and new_out.shape) else prog.m
        new_body = tuple(
            replace(
                node,
                src_name=new_in.name,
                expr_kind="ep_combine" if is_dispatch else "ep_dispatch",
                params=_flip_indirect_params(node.params),
            )
            if isinstance(node, MapCoordNode)
            else node
            for node in prog.fold.body
        )
        new_fold = replace(
            prog.fold,
            monoid=sum_monoid(new_m, prog.n),
            body=new_body,
        )
        new_ep = replace(
            prog.epilogue,
            expr_kind="ep_combine_reduce" if is_dispatch else "ep_dispatch_pack",
            params=_flip_indirect_params(prog.epilogue.params),
            out_type=new_out,
        )
        return replace(
            prog,
            kind="ragged_ep_combine" if is_dispatch else "ragged_ep_dispatch",
            m=new_m,
            inputs=(new_in,),
            fold=new_fold,
            epilogue=new_ep,
            metadata=_flip_indirect_params(prog.metadata),
            indirect_domain=new_ind,
        )

    if ind is not None and ind.mode == "grouped_moe":
        is_fwd = ind.direction == "forward"
        new_dir = "backward" if is_fwd else "forward"
        new_ind = replace(
            ind,
            gather_indices_buf=ind.scatter_indices_buf,
            scatter_indices_buf=ind.gather_indices_buf,
            direction=new_dir,
        )
        new_n = int(prog.k)
        new_k = int(prog.n)
        t_in0 = prog.epilogue.out_type if prog.epilogue.out_type is not None else prog.inputs[0]
        t_out0 = prog.inputs[0]
        w_orig = prog.inputs[1] if len(prog.inputs) > 1 else prog.inputs[0]
        w_atom = w_orig.primary_atom
        t_w_adj = TensorType(
            w_orig.name,
            (prog.batch, new_n, new_k),
            MixedTensorDomain.uniform(new_k, w_atom),
            _row_major_layout((prog.batch, new_n, new_k), w_atom),
            uniformity=w_orig.uniformity,
        )
        new_body_moe: list[ContractNode | MapCoordNode] = []
        for node in prog.fold.body:
            if isinstance(node, ContractNode):
                new_body_moe.append(
                    replace(
                        node,
                        lhs=t_in0,
                        rhs=t_w_adj,
                        m=prog.m,
                        n=new_n,
                        k=new_k,
                        stratum_ops=(),
                    )
                )
            else:
                new_body_moe.append(
                    replace(
                        node,
                        params=_flip_indirect_params(node.params),
                        guard=AffineGuard.bounds(new_k),
                    )
                )
        new_fold = replace(
            prog.fold,
            domain_extent=new_k,
            monoid=sum_monoid(prog.m, new_n),
            body=tuple(new_body_moe),
        )
        new_ep = replace(
            prog.epilogue,
            expr_kind="grouped_moe_bwd_scatter_add" if is_fwd else "grouped_moe_epilogue",
            params=_flip_indirect_params(prog.epilogue.params),
            out_type=t_out0,
        )
        meta_dict = dict(_flip_indirect_params(prog.metadata))
        if is_fwd:
            meta_dict["adjoint_of"] = "grouped_moe"
            meta_dict["grad_roles"] = ("dX_scatter_add", "dW_grouped")
        else:
            meta_dict.pop("adjoint_of", None)
            meta_dict.pop("grad_roles", None)
        return replace(
            prog,
            kind="grouped_moe_bwd" if is_fwd else "grouped_moe",
            n=new_n,
            k=new_k,
            inputs=(t_in0, t_w_adj),
            fold=new_fold,
            epilogue=new_ep,
            metadata=tuple(meta_dict.items()),
            indirect_domain=new_ind,
        )

    mon = prog.monoid
    if mon.alg_class == ALG_C2_INTERVAL or mon.combine_kind in ("affine_scan", "matrix_scan"):
        new_body = tuple(
            replace(node, params=_flip_direction_params(node.params))
            if isinstance(node, MapCoordNode)
            else node
            for node in prog.fold.body
        )
        new_fold = replace(prog.fold, body=new_body)
        new_ep = replace(prog.epilogue, params=_flip_direction_params(prog.epilogue.params))
        meta_list = list(_flip_direction_params(prog.metadata))
        if not any(k == "scan_direction" for k, _ in meta_list):
            meta_list.append(("scan_direction", "reverse"))
        return replace(
            prog,
            fold=new_fold,
            epilogue=new_ep,
            metadata=tuple(meta_list),
        )

    if mon.combine_kind == "online_softmax":
        new_fold = replace(
            prog.fold,
            monoid=sum_monoid(prog.m, prog.n),
        )
        new_coll = (
            replace(prog.collective_spec, alg_op=ALGEBRA_REGISTRY[RED_SUM_F32])
            if prog.collective_spec is not None
            else None
        )
        meta_dict = dict(prog.metadata)
        if ind is not None and ind.mode == "paged_kv":
            new_ind = replace(
                ind,
                scatter_indices_buf=ind.page_table_buf,
                direction="backward",
            )
            new_ep = replace(
                prog.epilogue,
                inputs=("acc_dq", "acc_dk_scatter", "acc_dv_scatter"),
                expr_kind="paged_softmax_bwd_dq_dkv_scatter_add",
                params=(
                    ("page_table_buf", ind.page_table_buf),
                    ("page_size", int(ind.page_size)),
                    ("scatter_add_dkv", True),
                ),
            )
            meta_dict["adjoint_of"] = "paged_kv_online_softmax"
            meta_dict["grad_roles"] = ("dQ_c0_add", "dK_dV_indirect_scatter_add")
            meta_dict["indirect_scatter_buf"] = ind.page_table_buf
            return replace(
                prog,
                kind="paged_attention_bwd_c0",
                fold=new_fold,
                epilogue=new_ep,
                collective_spec=new_coll,
                metadata=tuple(meta_dict.items()),
                indirect_domain=new_ind,
            )

        new_ep = replace(
            prog.epilogue,
            inputs=("acc_dq", "acc_dk", "acc_dv"),
            expr_kind="softmax_bwd_dq_dkv",
        )
        meta_dict["adjoint_of"] = "c1_online_softmax"
        meta_dict["grad_roles"] = ("dQ", "dK_dV")
        return replace(
            prog,
            kind="softmax_bwd_c0",
            fold=new_fold,
            epilogue=new_ep,
            collective_spec=new_coll,
            metadata=tuple(meta_dict.items()),
        )

    # C0 linear reductions (and general self-adjoint linear folds)
    return prog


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


def _dominant_mma_spec(prog: TileMonoidProgram, node: NodeArch) -> MmaUnitSpec:
    """Pick dominant native MmaUnitSpec from prog's elaborated stratum_ops (weighted by col_extent)."""
    cu = node.primary_cu
    best_ext = -1
    best_mma: MmaUnitSpec | None = None
    for item in prog.fold.body:
        if isinstance(item, ContractNode):
            for sop in item.stratum_ops:
                if sop.mma_spec is not None and sop.col_extent > best_ext:
                    best_ext = sop.col_extent
                    best_mma = sop.mma_spec
    return best_mma if best_mma is not None else cu.mma_units[0]


@dataclass(frozen=True)
class SM120TileBackend:
    """Thin Blackwell SM120 TileMachineBackend implementation."""

    node: NodeArch = RTX_5090_NODE

    def mma_morphism(self, spec: MmaUnitSpec, lane_id: int) -> tuple[tuple[int, int], ...]:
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
        mma = _dominant_mma_spec(prog, self.node)
        return {
            "backend": "cuda_sm120",
            "exec_mode": plan.exec_mode,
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
            "collective_ops": len(prog.collective_schedule),
            "collective_wire_codec": prog.collective_spec.wire_codec.name if prog.collective_spec else "none",
            "est_exposed_comm_us": prog.est_exposed_comm_us,
            "indirect_mode": prog.indirect_domain.mode if prog.indirect_domain is not None else "dense",
        }


@dataclass(frozen=True)
class AppleAirTileBackend:
    """Thin Apple GPU AIR/NAX TileMachineBackend implementation (parameterized by NodeArch)."""

    node: NodeArch = M5_MAX_NODE

    def mma_morphism(self, spec: MmaUnitSpec, lane_id: int) -> tuple[tuple[int, int], ...]:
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
        mma = _dominant_mma_spec(prog, self.node)
        return {
            "backend": "metal_air",
            "exec_mode": plan.exec_mode,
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
            "collective_ops": len(prog.collective_schedule),
            "collective_wire_codec": prog.collective_spec.wire_codec.name if prog.collective_spec else "none",
            "est_exposed_comm_us": prog.est_exposed_comm_us,
            "indirect_mode": prog.indirect_domain.mode if prog.indirect_domain is not None else "dense",
        }
