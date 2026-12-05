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
from .abi_schema import (  # noqa: F401
    EDGE_BUFFER_ALIGN_BYTES, MESH_TILE_QUANTUM, ROPE_CODE_TO_LAYOUT, ROPE_LAYOUT_CONTIGUOUS_NEOX,
    ROPE_LAYOUT_INTERLEAVED, ROPE_LAYOUT_PROPORTIONAL_NEOX, ROPE_LAYOUT_TO_CODE,
    TAIL_SCALE_ALIGN_BYTES, TAIL_SCALE_BLOCK_ELEMS, FractionalRoPEGeometry, MatmulTileFactorization,
    align_up_bytes, emit_tail_scale_offset_c_expr, fractional_rope_geometry, is_tile_multiple,
    keqv_bs46_slot_bytes, keqv_had6_slot_bytes, kv_half_bytes, kv_half_data_bytes,
    kv_half_scale_bytes, kv_slot_bytes, normalize_rope_layout, require_tile_multiple,
    sw_had_slot_bytes, tail_scale_offset_bytes, tail_scaled_buffer_nbytes,
)
from .hardware_model import (
    ComputeUnitArch, HwOperand, M5_MAX_NODE, M5_ULTRA_NODE, MmaUnitSpec,
    NODE_REGISTRY, NodeArch, RTX_5090_NODE, get_node_arch,
)
from .fabric_flow_ir import (
    AliasSlice,
    AsyncOp,
    ClusterCollectiveSpec,
    CoflowGroup,
    CoflowNodeSpec,
    CoflowSchedulePlan,
    CollectiveOp,
    CollectiveStageToken,
    ConcurrentTileTransferSchedule,
    FabricTileTransferSchedule,
    FlowClass,
    InterconnectFabric,
    InterconnectLink,
    LinearTypestateError,
    MemorySpace,
    ORTHO_INVARIANT_ENDPOINTS,
    OrthoTransformKind,
    PCIE5_X16_P2P_LINK,
    Placement,
    RowOpKind,
    StratumPackKind,
    SyncDomain,
    TB5_MESH0_RDMA_LINK,
    TileIndexMap,
    TileIndexMapKind,
    TileOpExpr,
    TileStageToken,
    TileTransferEdge,
    TileTransferGraph,
    TileTransferOp,
    TileTransferToken,
    TransferMechanism,
    VirtualChannel,
    WIRE_CODEC_BF16,
    WIRE_CODEC_HAD6_PK,
    WIRE_CODEC_HAD8,
    WIRE_CODEC_HAD8_GATHER,
    WIRE_CODEC_RAW_U8,
    WireCodecSpec,
    adjoint_tile_transfer_edge,
    adjoint_tile_transfer_graph,
    build_tb5_fabric,
    build_ws1_ws2_fabric,
    decompose_row_pipeline,
    ir_ortho,
    ir_pack,
    ir_row_op,
    ir_source,
    pass_cancel_ortho_basis_transfers,
    pass_decompose_hierarchical_collective,
    pass_schedule_concurrent_tile_transfers,
    pass_schedule_fabric_tile_transfers,
    pass_schedule_prefix_scan_c2,
    solve_coflow_and_dependent_flows,
    solve_dependent_flow_chunks,
    solve_fabric_cut_efficiency,
    solve_fabric_rank_permutation,
    solve_joint_wave_chunk_count,
    solve_tp4_hierarchical_plan,
    verify_concurrent_tile_transfers,
    verify_disjoint_aliases,
    verify_fabric_tile_schedule,
    verify_linear_collective_tokens,
    verify_linear_tokens,
    _ALWAYS_HAD64_HOMOMORPHIC_MONOIDS,
    _C2_AFFINE_SCAN_MONOIDS,
    _C2_MATRIX_SCAN_MONOIDS,
    _C2_SCAN_MONOIDS,
    _HAD64_HOMOMORPHIC_MONOIDS,
    _adjoint_index_map,
    _edge_is_had64_homomorphic,
    _resolve_ortho_basis,
    _select_edge_codec,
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
class HardwareTileAlgebra:
    """Hardware MMA, warp, cacheline, and FWHT tile geometry derived from ``NodeArch``."""

    target: str
    mma_m: int
    mma_n: int
    mma_k_bf16: int
    mma_k_fp8: int
    mma_k_nvfp4: int
    warp_size: int
    fwht_quantum: int
    cacheline_bytes: int
    max_grid_y: int

    @classmethod
    def from_node_arch(cls, target: str | NodeArch) -> "HardwareTileAlgebra":
        node = get_node_arch(target)
        cu = node.primary_cu
        m_bf16 = cu.mma_for(HwOperand.BF16) or cu.mma_for(HwOperand.F16)
        m_fp8 = cu.mma_for(HwOperand.FP8) or cu.mma_for(HwOperand.I8) or m_bf16
        m_fp4 = cu.mma_for(HwOperand.FP4) or m_fp8 or m_bf16
        return cls(
            target=node.sku_id, mma_m=m_bf16.tile_m if m_bf16 else 8,
            mma_n=m_bf16.tile_n if m_bf16 else 8, mma_k_bf16=m_bf16.tile_k if m_bf16 else 8,
            mma_k_fp8=m_fp8.tile_k if m_fp8 else 8, mma_k_nvfp4=m_fp4.tile_k if m_fp4 else 8,
            warp_size=cu.warp_size, fwht_quantum=node.fwht_quantum,
            cacheline_bytes=cu.cacheline_bytes, max_grid_y=node.max_grid_dims[1],
        )


SM120_TILE_ALGEBRA: HardwareTileAlgebra = HardwareTileAlgebra.from_node_arch(RTX_5090_NODE)
AS5_METAL4_TILE_ALGEBRA: HardwareTileAlgebra = HardwareTileAlgebra(
    target="as5_metal4", mma_m=8, mma_n=8, mma_k_bf16=8, mma_k_fp8=8, mma_k_nvfp4=8,
    warp_size=M5_ULTRA_NODE.primary_cu.warp_size, fwht_quantum=M5_ULTRA_NODE.fwht_quantum,
    cacheline_bytes=M5_ULTRA_NODE.primary_cu.cacheline_bytes, max_grid_y=M5_ULTRA_NODE.max_grid_dims[1],
)
_FWHT_CODEC_TOKS: tuple[str, ...] = (
    "had", "fwht", "nvfp4", "fp4", "bs46", "block_split", "k6v4", "kalomaze", "sel2", "wcodec", "lt8",
)


def tile_algebra_for_target(target_hint: Any) -> HardwareTileAlgebra:
    """Resolve ``HardwareTileAlgebra`` from a ``NodeArch``, SKU name, registry, or mesh hint."""
    if isinstance(target_hint, HardwareTileAlgebra):
        return target_hint
    if isinstance(target_hint, NodeArch):
        return HardwareTileAlgebra.from_node_arch(target_hint)
    if isinstance(target_hint, str):
        key = target_hint.strip().lower().replace("-", "_")
        if key in NODE_REGISTRY and key != "as5_metal4":
            return HardwareTileAlgebra.from_node_arch(NODE_REGISTRY[key])
    if isinstance(target_hint, (tuple, list)) and target_hint:
        first_name = str(getattr(target_hint[0], "name", target_hint[0])).lower()
        return SM120_TILE_ALGEBRA if any(t in first_name for t in ("sm120", "rtx5090", "cutlass", "cublas")) else AS5_METAL4_TILE_ALGEBRA
    hint = str(target_hint or "").lower()
    if any(t in hint for t in ("sm120", "rtx5090", "cuda", "nvlink", "pcie")):
        return SM120_TILE_ALGEBRA
    if any(t in hint for t in ("as5", "m5", "m4", "metal", "mps", "tb5", "rdma")):
        return AS5_METAL4_TILE_ALGEBRA
    return SM120_TILE_ALGEBRA


def tile_quantum_for_op(
    algebra: HardwareTileAlgebra, *, op_family: str, dtype_or_codec: str | int | None = None,
) -> tuple[int, int, int]:
    """Return ``(tile_m, tile_n, tile_k)`` purely from hardware algebra + codec."""
    fam = op_family.lower()
    codec_s = "" if dtype_or_codec is None else str(dtype_or_codec).lower()
    if (
        fam in ("wcodec_linear", "block_split_linear", "moe_routed", "kv_store")
        or any(tok in codec_s for tok in _FWHT_CODEC_TOKS)
        or (isinstance(dtype_or_codec, int) and dtype_or_codec > 0)
    ):
        return algebra.mma_m, algebra.mma_n, algebra.fwht_quantum
    if fam == "attention":
        k_q = algebra.fwht_quantum if any(t in codec_s for t in ("had", "bs46", "k6v4", "kalomaze")) else algebra.mma_k_bf16
        return algebra.mma_m, algebra.mma_n, k_q
    k_q = algebra.mma_k_fp8 if any(t in codec_s for t in ("fp8", "mxfp8", "e4m3", "int8")) else algebra.mma_k_bf16
    return algebra.mma_m, algebra.mma_n, k_q


def factorize_matmul_dims(
    algebra: HardwareTileAlgebra, *, m: int | str, n: int | str, k: int | str,
    op_family: str = "linear", dtype_or_codec: str | int | None = None,
) -> MatmulTileFactorization:
    """Factorize arbitrary ``(M, N, K)`` onto ``algebra``'s tensor-core tile quanta."""
    tile_m, tile_n, tile_k = tile_quantum_for_op(algebra, op_family=op_family, dtype_or_codec=dtype_or_codec)
    def _al(d: int | str, q: int) -> tuple[int | str, int | None, int]:
        if isinstance(d, int) and not isinstance(d, bool) and d > 0:
            a = align_up_bytes(d, q)
            return a, a // q, a - d
        return d, None, 0
    n_al, nt_n, pad_n = _al(n, tile_n)
    k_al, nt_k, pad_k = _al(k, tile_k)
    return MatmulTileFactorization(
        target=algebra.target, op_family=op_family, m_valid=m, n_valid=n, k_valid=k,
        tile_m=tile_m, tile_n=tile_n, tile_k=tile_k, n_aligned=n_al, k_aligned=k_al,
        n_tiles_n=nt_n, n_tiles_k=nt_k, pad_n=pad_n, pad_k=pad_k,
        is_exact_multiple=(pad_n == 0 and pad_k == 0), zero_pad_bisim_eps_kl=0.0,
    )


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


# ---------------------------------------------------------------------------
# 4. Reflective Pareto Tile Plan & Program Container
# ---------------------------------------------------------------------------


class LoweringISA(str, Enum):
    """Closed sum type of concrete backend lowering ISAs / ABIs solved by LP/DP.

    Satisfies Rule 3 of ``design/SPEC-parametric-aot-solver-closure.md``: every
    lowering dispatch indexes ``EMITTERS[plan.lowering_isa]`` with zero
    imperative numeric threshold branches in emitters.
    """

    APPLE_AIR_NAX_FULLK = "apple_air_nax_fullk"
    APPLE_AIR_NAX_KS4 = "apple_air_nax_ks4"
    APPLE_AIR_NAX_ATTN = "apple_air_nax_attn"
    APPLE_AIR_NAX_MIXED_STRATUM = "apple_air_nax_mixed_stratum"
    APPLE_AIR_NAX_CODEC = "apple_air_nax_codec"
    APPLE_AIR_SG8X8 = "apple_air_sg8x8"
    APPLE_AIR_SPLIT_REDUCE = "apple_air_split_reduce"
    APPLE_AIR_C2_CHUNKED = "apple_air_c2_chunked"
    APPLE_AIR_SIMT = "apple_air_simt"
    SM120_AOT_FA4 = "sm120_aot_fa4"
    SM120_TC_JIT_UNSPLIT = "sm120_tc_jit_unsplit"
    SM120_TC_JIT_SPLITK = "sm120_tc_jit_splitk"
    SM120_TC_FA = "sm120_tc_fa"
    SM120_TC_SPLITKV_FA = "sm120_tc_splitkv_fa"
    SM120_C2_CHUNKED = "sm120_c2_chunked"
    SM120_SIMT_JIT = "sm120_simt_jit"
    SM120_VREG_SASS = "sm120_vreg_sass"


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
    exec_mode: str = "mma"  # "gemv" | "mma" | "vector"
    lowering_isa: LoweringISA = LoweringISA.SM120_TC_JIT_UNSPLIT
    exec_codomain: str = "bf16"  # "fp4" | "fp8" | "bf16" | "i8" | "f32"
    lut_sram_bytes: int = 0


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
    weight_codec: Any = None
    kv_codec: Any = None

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


_CODOMAIN_TO_ATOM: dict[str, TensorAtom] = {
    "bf16": TensorAtom.BF16, "f32": TensorAtom.FP32, "fp32": TensorAtom.FP32,
    "fp8": TensorAtom.FP8_E4M3, "fp8_e4m3": TensorAtom.FP8_E4M3,
    "i8": TensorAtom.INT8_SYM, "int8": TensorAtom.INT8_SYM,
    "i4": TensorAtom.INT4_SYM, "int4": TensorAtom.INT4_SYM,
    "fp4": TensorAtom.NVFP4_E2M1, "nvfp4": TensorAtom.NVFP4_E2M1,
}
_BINARY_POINTWISE_OPS = frozenset({"add", "sub", "mul", "swiglu", "geglu", "add_scale", "res_scale", "mul_slice"})
_NONLIN_POINTWISE_OPS = frozenset({"silu", "gelu", "swiglu", "geglu", "sigmoid", "tanh", "softcap"})
_SIMT_TILE_KINDS = frozenset({"rms_norm", "pointwise", "rope", "repr_convert"})


def _overwrite_monoid(m: int, n: int) -> MonoidSpec:
    return MonoidSpec(ALGEBRA_REGISTRY[RED_SUM_F32], "overwrite", ("out",), ((m, n),), 0, True, False)


def _uniform_tensor(name: str, shape: tuple[int, ...], atom: TensorAtom, basis: str = "id") -> TensorType:
    return TensorType(name, shape, MixedTensorDomain.uniform(shape[-1], atom, basis=basis), _row_major_layout(shape, atom))


def lift_rms_norm_to_tile_ir(
    rows: int,
    dim: int,
    eps: float = 1e-6,
    *,
    gemma_offset: bool = False,
    in_atom: TensorAtom = TensorAtom.BF16,
    out_atom: TensorAtom = TensorAtom.BF16,
    epilogue_ops: tuple[EpilogueNode, ...] = (),
    name: str | None = None,
) -> TileMonoidProgram:
    """Lift RMSNorm into a tile-in/tile-out ``TileMonoidProgram`` (``C0_ADD`` sum-of-squares fold)."""
    R, D = max(1, int(rows)), max(1, int(dim))
    in_a, out_a, ep_ops = validate_library_compute_atom(in_atom), validate_library_compute_atom(out_atom), tuple(epilogue_ops)
    tX, tW, tOut = _uniform_tensor("X", (1, R, D), in_a), _uniform_tensor("W", (D,), in_a), _uniform_tensor("Y", (1, R, D), out_a)
    ep_kinds = tuple(e.expr_kind for e in ep_ops)
    sq_map = MapCoordNode("rms_norm_sq", "X", ("row_idx", "k_idx"), "rms_norm", (("eps", float(eps)), ("gemma_offset", bool(gemma_offset))), AffineGuard.bounds(D))
    fold = MonoidFoldNode("rms_sum_sq_fold", "k_blk", D, min(64, D), sum_monoid(R, 1), (sq_map,))
    ep = EpilogueNode("rms_norm_ep", ("acc", "X", "W"), "rms_norm_scale", (("eps", float(eps)), ("gemma_offset", bool(gemma_offset)), ("epilogue_ops", ep_ops), ("epilogue_op_kinds", ep_kinds)), tOut)
    return TileMonoidProgram(
        name=name or f"rms_norm_r{R}_d{D}", kind="rms_norm", batch=1, m=R, n=D, k=D, inputs=(tX, tW), fold=fold, epilogue=ep,
        metadata=(("map_kind", "rms_norm"), ("eps", float(eps)), ("gemma_offset", bool(gemma_offset)), ("dim", D), ("epilogue_ops", ep_ops), ("epilogue_op_kinds", ep_kinds)),
    )


def lift_pointwise_to_tile_ir(
    numel: int,
    op_kind: str = "add",
    *,
    rows: int = 1,
    cols: int | None = None,
    in_atom: TensorAtom = TensorAtom.BF16,
    out_atom: TensorAtom = TensorAtom.BF16,
    alpha: float = 1.0,
    beta: float = 0.0,
    epilogue_ops: tuple[EpilogueNode, ...] = (),
    name: str | None = None,
) -> TileMonoidProgram:
    """Lift a 0-reduction map-only pointwise op into a ``TileMonoidProgram``."""
    op = str(op_kind).strip().lower() or "add"
    R, C = max(1, int(rows)), max(1, int(cols) if cols is not None else int(numel))
    in_a, out_a, ep_ops = validate_library_compute_atom(in_atom), validate_library_compute_atom(out_atom), tuple(epilogue_ops)
    tX, tOut = _uniform_tensor("X", (1, R, C), in_a), _uniform_tensor("Z", (1, R, C), out_a)
    inputs: tuple[TensorType, ...] = (tX, _uniform_tensor("Y", (1, R, C), in_a)) if op in _BINARY_POINTWISE_OPS else (tX,)
    pw_map = MapCoordNode(f"pointwise_{op}", "X", ("row_idx", "col_idx"), op, (("op_kind", op), ("alpha", float(alpha)), ("beta", float(beta))), AffineGuard.bounds(C))
    fold = MonoidFoldNode("pointwise_map", "elem_blk", 1, 1, _overwrite_monoid(R, C), (pw_map,))
    ep = EpilogueNode("pointwise_ep", ("out",), "pointwise_epilogue", (("op_kind", op), ("alpha", float(alpha)), ("beta", float(beta)), ("epilogue_ops", ep_ops), ("epilogue_op_kinds", tuple(e.expr_kind for e in ep_ops))), tOut)
    return TileMonoidProgram(
        name=name or f"pointwise_{op}_r{R}_c{C}", kind="pointwise", batch=1, m=R, n=C, k=1, inputs=inputs, fold=fold, epilogue=ep,
        metadata=(("op_kind", op), ("numel", max(1, int(numel))), ("alpha", float(alpha)), ("beta", float(beta)), ("epilogue_ops", ep_ops)),
    )


def lift_rope_to_tile_ir(
    rows: int,
    num_heads: int,
    head_dim: int,
    *,
    inverse: bool = False,
    atom: TensorAtom = TensorAtom.BF16,
    name: str | None = None,
) -> TileMonoidProgram:
    """Lift SO(2) pairwise rotary position embedding over ``(rows * num_heads, head_dim)``."""
    R, H, D = max(1, int(rows)), max(1, int(num_heads)), max(1, int(head_dim))
    M, half_d, a = R * H, max(1, D // 2), validate_library_compute_atom(atom)
    tX, tOut = _uniform_tensor("X", (1, M, D), a), _uniform_tensor("Y", (1, M, D), a)
    tCos, tSin = _uniform_tensor("cos", (R, half_d), TensorAtom.FP32), _uniform_tensor("sin", (R, half_d), TensorAtom.FP32)
    sign = -1.0 if inverse else 1.0
    rope_map = MapCoordNode("rope_so2", "X", ("row_head_idx", "pair_idx"), "rope", (("rows", R), ("num_heads", H), ("head_dim", D), ("inverse", bool(inverse)), ("sign", sign)), AffineGuard.bounds(D))
    fold = MonoidFoldNode("rope_map", "pair_blk", 1, 1, _overwrite_monoid(M, D), (rope_map,))
    ep = EpilogueNode("rope_ep", ("out",), "rope_epilogue", (("inverse", bool(inverse)), ("head_dim", D)), tOut)
    return TileMonoidProgram(
        name=name or f"rope_{'inv_' if inverse else ''}r{R}_h{H}_d{D}", kind="rope",
        batch=1, m=M, n=D, k=1, inputs=(tX, tCos, tSin), fold=fold, epilogue=ep,
        metadata=(("rows", R), ("num_heads", H), ("head_dim", D), ("inverse", bool(inverse)), ("rope_sign", sign)),
    )


def lift_repr_convert_to_tile_ir(
    rows: int,
    cols: int,
    *,
    src_basis: str = "identity",
    dst_basis: str = "identity",
    src_codomain: str = "bf16",
    dst_codomain: str = "bf16",
    src_gauge: str = "unit",
    dst_gauge: str = "unit",
    name: str | None = None,
) -> TileMonoidProgram:
    """Lift explicit basis/codomain/gauge tile conversion into a ``TileMonoidProgram``."""
    R, C = max(1, int(rows)), max(1, int(cols))
    sb, db = str(src_basis).strip().lower(), str(dst_basis).strip().lower()
    sc, dc = str(src_codomain).strip().lower(), str(dst_codomain).strip().lower()
    sg, dg = str(src_gauge).strip().lower(), str(dst_gauge).strip().lower()
    src_a, dst_a = _CODOMAIN_TO_ATOM.get(sc, TensorAtom.BF16), _CODOMAIN_TO_ATOM.get(dc, TensorAtom.BF16)
    needs_fwht, needs_gauge, needs_quant = (sb != db) and ("fwht" in sb or "fwht" in db), sg != dg, src_a != dst_a
    tX, tOut = _uniform_tensor("X", (1, R, C), src_a, sb), _uniform_tensor("Y", (1, R, C), dst_a, db)
    meta = (
        ("src_basis", sb), ("dst_basis", db), ("src_codomain", sc), ("dst_codomain", dc),
        ("src_gauge", sg), ("dst_gauge", dg),
        ("needs_fwht", needs_fwht), ("needs_gauge", needs_gauge), ("needs_quant", needs_quant),
    )
    conv_map = MapCoordNode("repr_convert_map", "X", ("row_idx", "col_idx"), "repr_convert", meta, AffineGuard.bounds(C))
    fold = MonoidFoldNode("repr_convert_fold", "tile_blk", 1, 1, _overwrite_monoid(R, C), (conv_map,))
    ep = EpilogueNode("repr_convert_ep", ("out",), "repr_convert_epilogue", (("dst_basis", db), ("dst_codomain", dc), ("dst_gauge", dg)), tOut)
    return TileMonoidProgram(
        name=name or f"repr_convert_{sb}_{sc}_to_{db}_{dc}_r{R}_c{C}", kind="repr_convert",
        batch=1, m=R, n=C, k=1, inputs=(tX,), fold=fold, epilogue=ep, metadata=meta,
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
        weight_codec=None,
        kv_codec=None,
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


_CODOMAIN_TO_HW_OPERAND: dict[str, HwOperand] = {
    "fp4": HwOperand.FP4,
    "fp8": HwOperand.FP8,
    "i8": HwOperand.I8,
    "bf16": HwOperand.BF16,
    "f32": HwOperand.F32,
}


def _codec_physical_profile(codec: Any, node: NodeArch) -> tuple[float, int, float, str]:
    """Derive ``(storage_bpe, lut_sram_bytes, decode_alu_ops_per_elem, best_exec_codomain)``
    for ANY hardware-free ``CodecExpr`` strictly from ``CodecMicroIR`` + ``NodeArch`` capabilities.

    Zero backend dtype allowlists and zero target-name string branches.
    """
    from .codec_micro_ir import (
        CombineStrataOp,
        DequantAtomOp,
        DiagonalGaugeOp,
        LoadBitsOp,
        OrthoTransformOp,
        ScaleApplyOp,
        lower_codec_expr,
    )

    micro = lower_codec_expr(codec, direction="decode")
    if hasattr(codec, "effective_bits_per_weight") and callable(codec.effective_bits_per_weight):
        bits_per_weight = float(codec.effective_bits_per_weight())
    else:
        bits_per_weight = float(micro.effective_bpe)
    storage_bpe = max(0.0, bits_per_weight / 8.0)

    lut_sram_bytes = sum(
        int(sp.block_bytes)
        for sp in micro.inputs
        if sp.role in ("lut", "codebook", "rans_lut")
    )

    decode_ops = 0.0
    deq_ops: list[DequantAtomOp] = []
    for op in micro.ops:
        if isinstance(op, OrthoTransformOp):
            decode_ops += 6.0
        elif isinstance(op, DequantAtomOp):
            ak = op.atom_kind.upper()
            if ak != "ZERO":
                decode_ops += 2.0
                deq_ops.append(op)
        elif isinstance(op, ScaleApplyOp):
            if op.scale_fmt != "none" or op.row_scale_buf is not None:
                decode_ops += 1.0
        elif isinstance(op, CombineStrataOp):
            decode_ops += 1.0
        elif isinstance(op, DiagonalGaugeOp):
            if not op.folded_into_norm:
                decode_ops += 1.0
        elif isinstance(op, LoadBitsOp):
            if op.bitwidth not in (0, 8, 16, 32):
                decode_ops += 0.5

    i8_tf = node.mma_tflops(HwOperand.I8)
    bf16_tf = node.mma_tflops(HwOperand.BF16)
    fp8_tf = node.mma_tflops(HwOperand.FP8)
    fp4_tf = node.mma_tflops(HwOperand.FP4)
    f16_tf = node.mma_tflops(HwOperand.F16)

    int_atoms = frozenset(
        {
            "INT8",
            "INT6",
            "INT4",
            "LUT_I8",
            "LATTICE_E8_I8",
            "LATTICE_D4_I8",
            "MEALY_RANS_I8",
            "RANS_I8",
        }
    )
    all_int_native = bool(deq_ops) and all(
        op.output_codomain == "i8" or op.atom_kind.upper() in int_atoms for op in deq_ops
    )
    all_fp4_native = bool(deq_ops) and all(op.atom_kind.upper() == "NVFP4" for op in deq_ops)
    all_fp8_native = bool(deq_ops) and all(op.atom_kind.upper() == "MXFP8" for op in deq_ops)

    if all_fp4_native and fp4_tf > 0.0 and fp4_tf >= bf16_tf:
        best_exec_codomain = "fp4"
    elif all_fp8_native and fp8_tf > 0.0 and fp8_tf >= bf16_tf:
        best_exec_codomain = "fp8"
    elif all_int_native and i8_tf > 0.0 and i8_tf >= bf16_tf:
        best_exec_codomain = "i8"
    elif bf16_tf > 0.0 or f16_tf > 0.0:
        best_exec_codomain = "bf16"
    else:
        best_exec_codomain = "f32"

    return (storage_bpe, lut_sram_bytes, decode_ops, best_exec_codomain)


def _extract_mixed_stratum_dims(prog: TileMonoidProgram) -> tuple[int, int, int] | None:
    """Extract ``(K_bf16, K_q, q_bits)`` for a 2-stratum BF16 + INT8/INT4 contract, or ``None``."""
    from .codec_algebra import AtomKind, BlockSplitSum, CodecAtom

    if prog.weight_codec is not None:
        if not isinstance(prog.weight_codec, BlockSplitSum):
            return None
        strata = [s for s in prog.weight_codec.strata if int(s.width) > 0]
        if len(strata) < 2:
            return None
        tot_w = sum(int(s.width) for s in strata)
        if tot_w <= 0:
            return None
        w_bf16 = 0
        w_q = 0
        q_bits = 8
        for s in strata:
            leaf = s.codec.unwrap_transforms().core
            if not isinstance(leaf, CodecAtom):
                return None
            if leaf.kind == AtomKind.BF16:
                w_bf16 += int(s.width)
            elif leaf.kind == AtomKind.INT8:
                w_q += int(s.width)
                q_bits = min(q_bits, 8)
            elif leaf.kind == AtomKind.INT4:
                w_q += int(s.width)
                q_bits = 4
            else:
                return None
        if w_bf16 <= 0 or w_q <= 0:
            return None
        k_tot = int(prog.k)
        k_q = (k_tot * w_q) // tot_w
        k_q = (k_q // 64) * 64
        k_bf16 = k_tot - k_q
        if k_bf16 <= 0 or k_q < 64 or (k_q % 64) != 0:
            return None
        return (k_bf16, k_q, q_bits)

    if len(prog.inputs) < 2:
        return None
    b_strata = prog.inputs[1].domain.strata
    if len(b_strata) < 2:
        return None
    k_bf16 = 0
    k_q = 0
    q_bits = 8
    for st in b_strata:
        if st.atom == TensorAtom.BF16:
            k_bf16 += int(st.col_extent)
        elif st.atom == TensorAtom.INT8_SYM:
            k_q += int(st.col_extent)
            q_bits = min(q_bits, 8)
        elif st.atom == TensorAtom.INT4_SYM:
            k_q += int(st.col_extent)
            q_bits = 4
        else:
            return None
    if k_bf16 <= 0 or k_q < 64 or (k_q % 64) != 0:
        return None
    return (k_bf16, k_q, q_bits)


def _is_apple_gpu_node(node: NodeArch) -> bool:
    return node.primary_cu.usable_sram_bytes < 64 * 1024


def _is_nax_contract_eligible(prog: TileMonoidProgram, node: NodeArch) -> bool:
    """Capability-driven check: uniform C0 contract natively supported by CU MMA without codec decode."""
    if not _is_apple_gpu_node(node):
        return False
    if prog.weight_codec is not None:
        return False
    if prog.batch != 1 or prog.indirect_domain is not None:
        return False
    mon = prog.monoid
    if mon.alg_class != ALG_C0_COMM or mon.combine_kind != "sum":
        return False
    contract_nodes = [n for n in prog.fold.body if isinstance(n, ContractNode)]
    if len(contract_nodes) != 1 or len(prog.inputs) < 2:
        return False
    if prog.epilogue.expr_kind not in ("identity", "linear_epilogue"):
        return False
    ep_params = dict(prog.epilogue.params)
    if ep_params.get("ops"):
        return False
    a_dom = prog.inputs[0].domain
    b_dom = prog.inputs[1].domain
    if len(a_dom.strata) != 1 or len(b_dom.strata) != 1:
        return False
    a_atom = a_dom.strata[0].atom
    b_atom = b_dom.strata[0].atom
    hw_op = _stratum_pair_hw_operand(a_atom, b_atom)
    if node.primary_cu.mma_for(hw_op) is None:
        return False
    return (
        _stratum_pair_hw_operand(a_atom, a_atom) == hw_op
        and _stratum_pair_hw_operand(b_atom, b_atom) == hw_op
    )


def _is_apple_nax_mixed_stratum_eligible(prog: TileMonoidProgram, node: NodeArch) -> bool:
    """Capability-driven check: multi-stratum BF16 + INT8/INT4 contract on Apple NAX."""
    if not _is_apple_gpu_node(node):
        return False
    if prog.batch != 1 or prog.indirect_domain is not None:
        return False
    mon = prog.monoid
    if mon.alg_class != ALG_C0_COMM or mon.combine_kind != "sum":
        return False
    contract_nodes = [n for n in prog.fold.body if isinstance(n, ContractNode)]
    if len(contract_nodes) != 1 or len(prog.inputs) < 2:
        return False
    if prog.epilogue.expr_kind not in ("identity", "linear_epilogue"):
        return False
    if dict(prog.epilogue.params).get("ops"):
        return False
    cu = node.primary_cu
    if cu.mma_for(HwOperand.BF16) is None or cu.mma_for(HwOperand.I8) is None:
        return False
    return _extract_mixed_stratum_dims(prog) is not None


def _is_apple_nax_attn_eligible(prog: TileMonoidProgram, node: NodeArch) -> bool:
    """Capability-driven check: ``C1_ONLINE_SOFTMAX`` eligible for Apple Metal 4 NAX streaming softmax."""
    if not _is_apple_gpu_node(node):
        return False
    if prog.indirect_domain is not None or prog.dual_view_kv is not None or prog.kv_codec is not None:
        return False
    meta = dict(prog.metadata)
    dk = int(meta.get("D_k", 128))
    dv = int(meta.get("D_v", dk))
    if dk not in (64, 128) or dv not in (64, 128):
        return False
    if dict(prog.epilogue.params).get("ops"):
        return False
    cu = node.primary_cu
    if len(prog.inputs) < 3:
        return False
    q_op = _stratum_pair_hw_operand(prog.inputs[0].primary_atom, prog.inputs[1].primary_atom)
    return cu.mma_for(q_op) is not None and cu.mma_for(HwOperand.BF16) is not None


def _is_sm120_aot_fa4_eligible(prog: TileMonoidProgram, node: NodeArch) -> bool:
    """True iff ``prog`` can dispatch directly to hand-tuned AOT ``libsm120_fa4_ops.so``."""
    if _is_apple_gpu_node(node):
        return False
    if prog.indirect_domain is not None or prog.dual_view_kv is not None or prog.kv_codec is not None:
        return False
    meta = dict(prog.metadata)
    dk = int(meta.get("D_k", 128))
    dv = int(meta.get("D_v", dk))
    if dk not in (64, 128) or dv != dk:
        return False
    ep_params = dict(prog.epilogue.params)
    if ep_params.get("ops"):
        return False
    return True


def _resolve_default_exec_codomain(
    prog: TileMonoidProgram,
    node: NodeArch,
    stratum_ops: tuple[StratumMmaOp, ...],
    exec_mode: str,
    has_contracts: bool,
) -> str:
    if not has_contracts or exec_mode in ("gemv", "vector"):
        return "f32"
    best_ext = -1
    best_op: HwOperand | None = None
    for sop in stratum_ops:
        if sop.mma_spec is not None and sop.col_extent > best_ext:
            best_ext = sop.col_extent
            best_op = sop.hw_operand
    if best_op is None and len(prog.inputs) >= 2:
        cand = _stratum_pair_hw_operand(prog.inputs[0].primary_atom, prog.inputs[1].primary_atom)
        if node.supports_mma(cand):
            best_op = cand
    if best_op is None:
        return "bf16" if node.supports_mma(HwOperand.BF16) else "f32"
    if best_op is HwOperand.F16:
        return "bf16"
    return best_op.value


def _evaluate_candidate_plan(
    prog: TileMonoidProgram,
    node: NodeArch,
    bm: int,
    bn: int,
    bk: int,
    stages: int,
    num_subgroups: int,
    q_in_regs: bool,
    *,
    split_override: int | None = None,
    exec_mode: str = "mma",
    lowering_isa: LoweringISA,
    codec_profile: tuple[float, int, float, str] | None = None,
) -> ParetoTilePlan | None:
    """Reflective ComputeUnitArch resource & multi-stratum roofline evaluator for one candidate way.

    Evaluates EVERY stratum in ``ContractNode.stratum_ops`` and ANY hardware-free ``CodecExpr``
    profile ``(storage_bpe, lut_sram_bytes, decode_alu_ops_per_elem, best_exec_codomain)``
    strictly from ``NodeArch`` capabilities under a single closed-form hardware cost functional.
    """
    cu = node.primary_cu
    is_apple = _is_apple_gpu_node(node)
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
    is_c2_affine_scan = (
        not has_contracts
        and mon.alg_class == ALG_C2_INTERVAL
        and mon.combine_kind == "affine_scan"
    )
    is_simt_tile_op = (not has_contracts) and (prog.kind in _SIMT_TILE_KINDS)
    stratum_ops: tuple[StratumMmaOp, ...] = (
        contract_nodes[0].stratum_ops if (contract_nodes and contract_nodes[0].stratum_ops) else ()
    )
    if exec_mode == "mma" and has_contracts:
        native_mmas = [sop.mma_spec for sop in stratum_ops if sop.mma_spec is not None]
        ref_mma = native_mmas[0] if native_mmas else cu.mma_for(HwOperand.BF16)
        if ref_mma is None or bm < ref_mma.tile_m or bn < ref_mma.tile_n:
            return None

    active_codec = prog.kv_codec if is_rescaling_attn else prog.weight_codec
    if codec_profile is None and active_codec is not None:
        codec_profile = _codec_physical_profile(active_codec, node)

    if codec_profile is not None:
        codec_storage_bpe, lut_sram_bytes, codec_decode_ops, exec_codomain = codec_profile
    else:
        codec_storage_bpe = 0.0
        lut_sram_bytes = 0
        codec_decode_ops = 0.0
        exec_codomain = _resolve_default_exec_codomain(prog, node, stratum_ops, exec_mode, has_contracts)

    if is_rescaling_attn:
        meta = dict(prog.metadata)
        dk = int(meta.get("D_k", 128))
        dv = int(meta.get("D_v", 128))
        q_bpe = _domain_avg_bpe(prog.inputs[0].domain)
        k_bpe = codec_storage_bpe if codec_profile is not None else _domain_avg_bpe(prog.inputs[1].domain)
        v_bpe = codec_storage_bpe if codec_profile is not None else _domain_avg_bpe(prog.inputs[2].domain)
        aux_row = max(16, mon.aux_bytes_per_row * 2)
        if is_apple:
            sram_bytes = bm * bk * 6 + bm * aux_row + 256 + lut_sram_bytes
        else:
            q_sram = 0 if q_in_regs else int(math.ceil(bm * dk * q_bpe))
            kv_sram = int(math.ceil(stages * bk * (dk * k_bpe + dv * v_bpe)))
            red_sram = bm * aux_row + stages * 8
            sram_bytes = q_sram + kv_sram + red_sram + lut_sram_bytes
        o_regs = math.ceil((bm * dv) / threads)
        s_regs = math.ceil((bm * bk) / threads)
        q_regs = math.ceil((bm * dk * q_bpe / 4.0) / threads) if q_in_regs else 0
        est_regs = min(cu.max_regs_per_thread + 64, o_regs + s_regs + q_regs + 40)
        row_bytes_for_swz = max(32, int(math.ceil(dk * max(0.25, k_bpe))))
    elif is_c2_affine_scan:
        # Streaming chunked C2 affine scan holds state purely in registers (zero TGEMM SRAM!)
        sram_bytes = lut_sram_bytes
        est_regs = 24
        row_bytes_for_swz = 64
    elif is_simt_tile_op:
        needs_fwht = bool(dict(prog.metadata).get("needs_fwht", False))
        sram_bytes = (num_subgroups * 16 if prog.kind == "rms_norm" else (threads * 4 if needs_fwht else 0)) + lut_sram_bytes
        est_regs = 32 if (prog.kind == "rms_norm" or needs_fwht) else 24
        row_bytes_for_swz = 64
    elif not has_contracts:
        in_bpe_sum = sum(_domain_avg_bpe(inp.domain) for inp in prog.inputs) or 2.0
        sram_bytes = (
            int(
                math.ceil(stages * bm * min(bk, 64) * in_bpe_sum)
                + bm * max(16, mon.aux_bytes_per_row)
                + stages * 8
            )
            + lut_sram_bytes
        )
        carrier_regs = math.ceil((bm * max(4, mon.aux_bytes_per_row) / 4.0) / threads)
        est_regs = min(cu.max_regs_per_thread + 32, max(24, carrier_regs + 32))
        row_bytes_for_swz = max(32, int(math.ceil(min(bk, 64) * in_bpe_sum)))
    elif exec_mode == "gemv":
        sram_bytes = max(256, num_subgroups * 64) + lut_sram_bytes
        est_regs = min(cu.max_regs_per_thread + 32, max(24, bm * 12 + 32))
        row_bytes_for_swz = 64
    else:
        a_bpe = _domain_avg_bpe(prog.inputs[0].domain)
        b_bpe = (
            codec_storage_bpe
            if codec_profile is not None
            else (_domain_avg_bpe(prog.inputs[1].domain) if len(prog.inputs) > 1 else a_bpe)
        )
        if is_apple:
            stage_b_bpe = max(1.0, min(2.0, b_bpe)) if codec_profile is not None else 1.0
            sram_bytes = (
                int(math.ceil(stages * bn * min(bk, 64) * stage_b_bpe + (bm + bn) * 4))
                + lut_sram_bytes
            )
        else:
            has_fp4 = (
                exec_codomain == "fp4"
                if codec_profile is not None
                else any(sop.rhs_atom == TensorAtom.NVFP4_E2M1 for sop in stratum_ops)
            )
            if has_fp4:
                sram_bytes = int(stages * (bm + bn) * 72) + stages * 8 + lut_sram_bytes
            else:
                b_stage_bpe = min(2.0, max(0.5, b_bpe)) if codec_profile is not None else b_bpe
                sram_bytes = (
                    int(math.ceil(stages * (bm * bk * a_bpe + bn * bk * b_stage_bpe)))
                    + stages * 8
                    + lut_sram_bytes
                )
        acc_regs = math.ceil((bm * bn) / threads)
        frag_regs = math.ceil(((bm + bn) * min(bk, 32) * max(a_bpe, max(0.5, b_bpe)) / 4.0) / threads)
        est_regs = min(cu.max_regs_per_thread + 64, acc_regs + frag_regs + 36)
        row_bytes_for_swz = max(32, int(math.ceil(bk * max(a_bpe, max(0.5, b_bpe)))))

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

    apple_nax = lowering_isa in (
        LoweringISA.APPLE_AIR_NAX_FULLK,
        LoweringISA.APPLE_AIR_NAX_KS4,
        LoweringISA.APPLE_AIR_NAX_ATTN,
        LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM,
        LoweringISA.APPLE_AIR_NAX_CODEC,
    )
    intra_tg_ks4 = (
        lowering_isa is LoweringISA.APPLE_AIR_NAX_KS4
        or (
            lowering_isa is LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM
            and split_factor == 4
            and bm == 32
            and bn == 32
            and num_subgroups == 4
        )
    )
    if lowering_isa is LoweringISA.APPLE_AIR_NAX_KS4:
        split_factor = 4
    pipe_eff = 0.92 if apple_nax else (min(1.0, 0.72 + 0.08 * min(stages, 4)) if exec_mode == "mma" else 0.92)

    if is_c2_affine_scan:
        # C2 affine scan parallelizes across (batch, ceil(D / tg_threads), split_l)
        tg_d = threads
        total_tgs = prog.batch * math.ceil(max(1, prog.n) / tg_d) * split_factor
    elif is_simt_tile_op:
        tot_elems = prog.batch * prog.m * prog.n
        if prog.kind == "rms_norm":
            total_tgs = prog.batch * math.ceil(prog.m / max(1, bm))
        elif prog.kind == "rope":
            total_tgs = max(prog.batch * math.ceil(prog.m / max(1, bm)), math.ceil(tot_elems / max(1, threads * 2)))
        else:
            total_tgs = math.ceil(tot_elems / max(64, threads * 4))
    elif is_rescaling_attn or not has_contracts:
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

    t_dep_floor_us = 0.0
    if is_rescaling_attn:
        meta = dict(prog.metadata)
        dk = int(meta.get("D_k", 128))
        dv = int(meta.get("D_v", 128))
        c_mult = 0.5 if (meta.get("causal", False) and prog.m == prog.k) else 1.0
        # Honest streaming-softmax MMA efficiency per lowering ISA:
        #   - SM120_AOT_FA4: 0.86 (warp-specialized TMA FA4 + built-in Split-KV on decode)
        #   - APPLE_AIR_NAX_ATTN: 0.72 (~35-40 TFLOP/s on M5 Max NAX cooperative tensors)
        #   - SM120_TC_FA / SM120_TC_SPLITKV_FA: 0.78
        #   - APPLE_AIR_SG8X8 / APPLE_AIR_SPLIT_REDUCE: 0.30 (~15 TFLOP/s SG8x8 ceiling)
        if lowering_isa is LoweringISA.SM120_AOT_FA4:
            attn_mma_eff = 0.86
        elif lowering_isa is LoweringISA.APPLE_AIR_NAX_ATTN:
            attn_mma_eff = 0.72
        elif not is_apple:
            attn_mma_eff = 0.78
        else:
            attn_mma_eff = 0.30
        if lowering_isa is LoweringISA.SM120_AOT_FA4 and total_tgs < node.total_cus and prog.k >= 512:
            # Built-in Split-KV / persistent CTA scheduling saturates all SMs!
            wave_eff = min(1.0, max(wave_eff, 0.94))
            occ_eff = min(1.0, max(occ_eff, 0.92))
        if lowering_isa is LoweringISA.APPLE_AIR_NAX_ATTN:
            # NAX cooperative tensor async prefetch saturates Apple unified memory at >=4 SGs/CU
            occ_eff = min(1.0, max(occ_eff, 0.80 + 0.20 * min(1.0, actual_warps / 6.0)))
        t_qk_us = 0.0
        for sop in stratum_ops or (StratumMmaOp(0, 0, dk, TensorAtom.BF16, TensorAtom.BF16, HwOperand.BF16, cu.mma_for(HwOperand.BF16)),):
            flops_s = 2.0 * prog.batch * prog.m * prog.k * sop.col_extent * c_mult
            raw_tf = node.mma_tflops(sop.hw_operand) if sop.mma_spec is not None else alu_tf
            eff_tf = max(0.1, raw_tf) * pipe_eff * occ_eff * wave_eff * attn_mma_eff
            t_qk_us += (flops_s / (eff_tf * 1e12)) * 1e6
        pv_strata = contract_nodes[1].stratum_ops if (len(contract_nodes) > 1 and contract_nodes[1].stratum_ops) else ()
        pv_op = pv_strata[0].hw_operand if pv_strata else HwOperand.BF16
        pv_has_mma = (pv_strata[0].mma_spec is not None) if pv_strata else (cu.mma_for(HwOperand.BF16) is not None)
        pv_tf = max(0.1, node.mma_tflops(pv_op) if pv_has_mma else alu_tf) * pipe_eff * occ_eff * wave_eff * attn_mma_eff
        t_pv_us = (2.0 * prog.batch * prog.m * prog.k * dv * c_mult / (pv_tf * 1e12)) * 1e6
        t_comp_us = t_qk_us + t_pv_us
        if codec_profile is not None and codec_decode_ops > 0.0:
            t_kv_dec = (prog.batch * prog.k * (dk + dv) * codec_decode_ops / (alu_tf * 1e12)) * 1e6
            t_comp_us = max(t_comp_us, t_kv_dec)
        q_bpe = _domain_avg_bpe(prog.inputs[0].domain)
        k_bpe = codec_storage_bpe if codec_profile is not None else _domain_avg_bpe(prog.inputs[1].domain)
        v_bpe = codec_storage_bpe if codec_profile is not None else _domain_avg_bpe(prog.inputs[2].domain)
        bytes_tile = bm * dk * q_bpe + bk * dk * k_bpe + bk * dv * v_bpe
        ai = (2.0 * bm * bk * (dk + dv)) / max(1.0, bytes_tile)
        total_bytes = prog.batch * (prog.m * dk * q_bpe + prog.k * dk * k_bpe + prog.k * dv * v_bpe + prog.m * dv * 2.0)
    elif is_c2_affine_scan:
        L_ext = max(1, int(prog.fold.domain_extent))
        D_ext = max(1, int(prog.n))
        a_bpe = _domain_avg_bpe(prog.inputs[0].domain) if len(prog.inputs) >= 1 else 4.0
        b_bpe = _domain_avg_bpe(prog.inputs[1].domain) if len(prog.inputs) >= 2 else 2.0
        out_bpe = _domain_avg_bpe(prog.epilogue.out_type.domain) if prog.epilogue.out_type is not None else b_bpe
        in_bpe_eff = (a_bpe / max(1, D_ext) if mon.is_block_scalar_gain else a_bpe) + b_bpe
        # Zero-scratch 2-stage chunked C2 scan reads (A,B) in Stage 1 (writing tiny [B,S,D] summary)
        # and reads (A,B) + writes Y in Stage 2 (skipping chunk 0 in Stage 2 -> (2 - 1/S) input passes).
        if split_factor > 1:
            in_passes = 2.0 - (1.0 / float(split_factor))
            summary_bytes = float(prog.batch * split_factor * D_ext) * 16.0
        else:
            in_passes = 1.0
            summary_bytes = 0.0
        total_bytes = float(prog.batch * L_ext * D_ext) * (in_passes * in_bpe_eff + out_bpe) + summary_bytes
        flops_tot = 4.0 * float(prog.batch * L_ext * D_ext) * (2.0 if split_factor > 1 else 1.0)
        eff_tf = max(0.1, alu_tf) * pipe_eff * occ_eff * wave_eff
        t_comp_us = (flops_tot / (eff_tf * 1e12)) * 1e6
        # Little's Law latency hiding for dependent sequential scan: a single thread's
        # recurrence h_t = a_t * h_{t-1} + b_t has 1 in-flight load chain, so hiding DRAM
        # latency requires >= half of CU max_warps_per_cu resident warps.
        l_chunk = math.ceil(L_ext / max(1, split_factor))
        clk_ghz = max(0.5, float(getattr(cu, "clock_ghz", 1.5)))
        t_dep_floor_us = (float(l_chunk) * 6.0) / (clk_ghz * 1e3)
        lat_hide_warps = max(8.0, cu.max_warps_per_cu * 0.50)
        occ_eff = min(1.0, actual_warps / lat_hide_warps)
        ai = flops_tot / max(1.0, total_bytes)
    elif is_simt_tile_op:
        meta = dict(prog.metadata)
        if prog.kind in ("rms_norm", "rope"):
            ops_per_elem = 6.0
        elif prog.kind == "repr_convert":
            ops_per_elem = 8.0 if meta.get("needs_fwht", False) else 3.0
        else:
            ops_per_elem = 4.0 if str(meta.get("op_kind", "")) in _NONLIN_POINTWISE_OPS else 2.0
        flops_tot = ops_per_elem * prog.batch * prog.m * prog.n
        eff_tf = max(0.1, alu_tf) * pipe_eff * occ_eff * wave_eff
        t_comp_us = (flops_tot / (eff_tf * 1e12)) * 1e6
        in_bytes = sum(math.prod(max(1, int(d)) for d in inp.shape) * _domain_avg_bpe(inp.domain) for inp in prog.inputs)
        out_t = prog.epilogue.out_type
        out_bytes = (
            math.prod(max(1, int(d)) for d in out_t.shape) * _domain_avg_bpe(out_t.domain)
            if out_t is not None
            else float(prog.batch * prog.m * prog.n) * 2.0
        )
        total_bytes = float(in_bytes + out_bytes)
        ai = flops_tot / max(1.0, total_bytes)
    elif not has_contracts:
        ops_per_elem = 5.0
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
        tiles_m = math.ceil(prog.m / bm)
        tiles_n = math.ceil(prog.n / bn)
        l2_bytes = float(max(1, node.total_l2_bytes))
        a_bpe_eff = _domain_avg_bpe(prog.inputs[0].domain)

        if lowering_isa is LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM:
            ms_dims = _extract_mixed_stratum_dims(prog)
            if ms_dims is not None:
                k_bf16, k_q, q_bits = ms_dims
                bpe_q = 0.5 if q_bits == 4 else 1.0
                w_bytes_total = float(prog.n) * (float(k_bf16) * 2.0 + float(k_q) * bpe_q)
                a_bytes_total = float(prog.m) * (float(k_bf16) * 2.0 + float(k_q) * 1.0)
                l2_hit_b = min(0.96, l2_bytes / max(1.0, w_bytes_total))
                l2_hit_a = min(0.96, l2_bytes / max(1.0, a_bytes_total))
                eff_w_passes = 1.0 + max(0, tiles_m - 1) * (1.0 - l2_hit_b)
                eff_a_passes = 1.0 + max(0, tiles_n - 1) * (1.0 - l2_hit_a)
                total_ab_bytes = prog.batch * (a_bytes_total * eff_a_passes + w_bytes_total * eff_w_passes)
                smem_rf_eff = min(1.0, 0.72 + 0.28 * (float(bm * bn) / max(1.0, float(bm + bn) * 42.6667)))
                tf_hi = max(0.1, node.mma_tflops(HwOperand.BF16)) * pipe_eff * occ_eff * wave_eff * smem_rf_eff
                tf_lo = max(0.1, node.mma_tflops(HwOperand.I8)) * pipe_eff * occ_eff * wave_eff * smem_rf_eff
                t_hi = (2.0 * prog.batch * m_eff * n_eff * k_bf16 / (tf_hi * 1e12)) * 1e6
                t_lo = (2.0 * prog.batch * m_eff * n_eff * k_q / (tf_lo * 1e12)) * 1e6
                if q_bits == 4:
                    t_unpack = (prog.batch * n_eff * k_q * 1.5 / (alu_tf * 1e12)) * 1e6
                    t_lo = max(t_lo, t_unpack)
                t_comp_us = t_hi + t_lo
                b_bpe_eff = (k_bf16 * 2.0 + k_q * bpe_q) / max(1, prog.k)
            else:
                b_bpe_eff = codec_storage_bpe if codec_profile is not None else _domain_avg_bpe(prog.inputs[1].domain)
                total_ab_bytes = prog.batch * (prog.m * prog.k * a_bpe_eff + prog.n * prog.k * b_bpe_eff)
                tf_hi = max(0.1, node.mma_tflops(HwOperand.BF16)) * pipe_eff * occ_eff * wave_eff
                t_comp_us = (2.0 * prog.batch * m_eff * n_eff * prog.k / (tf_hi * 1e12)) * 1e6
        elif codec_profile is not None:
            b_bpe_eff = codec_storage_bpe
            w_bytes_total = float(prog.n * prog.k) * b_bpe_eff
            a_bytes_total = float(prog.m * prog.k) * a_bpe_eff
            l2_hit_b = min(0.96, l2_bytes / max(1.0, w_bytes_total))
            l2_hit_a = min(0.96, l2_bytes / max(1.0, a_bytes_total))
            eff_w_passes = 1.0 + max(0, tiles_m - 1) * (1.0 - l2_hit_b)
            eff_a_passes = 1.0 + max(0, tiles_n - 1) * (1.0 - l2_hit_a)
            total_ab_bytes = prog.batch * (a_bytes_total * eff_a_passes + w_bytes_total * eff_w_passes)
            flops_tot = 2.0 * prog.batch * m_eff * n_eff * prog.k
            codomain_hw = _CODOMAIN_TO_HW_OPERAND.get(exec_codomain, HwOperand.BF16)
            if exec_mode == "gemv":
                raw_tf = (alu_tf * 0.48) / 2.2
            elif lowering_isa in (LoweringISA.APPLE_AIR_SG8X8, LoweringISA.APPLE_AIR_SPLIT_REDUCE):
                raw_tf = alu_tf * 0.88
            else:
                raw_tf = (
                    node.mma_tflops(codomain_hw)
                    if node.supports_mma(codomain_hw)
                    else (node.mma_tflops(HwOperand.BF16) or alu_tf)
                )
            if apple_nax:
                smem_rf_eff = min(1.0, 0.72 + 0.28 * (float(bm * bn) / max(1.0, float(bm + bn) * 42.6667)))
            elif exec_mode == "mma" and (not is_apple) and exec_codomain == "fp4":
                smem_rf_eff = min(1.0, float(bm * bn) / max(1.0, float(bm + bn) * 48.0))
            else:
                smem_rf_eff = 1.0
            eff_tf = max(0.1, raw_tf) * pipe_eff * occ_eff * wave_eff * smem_rf_eff
            t_mma = (flops_tot / (eff_tf * 1e12)) * 1e6
            t_decode = (prog.batch * n_eff * prog.k * codec_decode_ops / (alu_tf * 1e12)) * 1e6
            t_comp_us = max(t_mma, t_decode) + 0.15 * t_decode
        else:
            iter_strata = stratum_ops or (StratumMmaOp(0, 0, prog.k, TensorAtom.BF16, TensorAtom.BF16, HwOperand.BF16, cu.mma_for(HwOperand.BF16)),)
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
                if exec_mode == "gemv" or sop.mma_spec is None:
                    # Honest SIMT GEMV throughput (BF16->FP32 unpack + scalar FMA without tensor core)
                    raw_tf = alu_tf * 0.48
                    if sop.rhs_atom != TensorAtom.BF16:
                        raw_tf = raw_tf / 2.2
                elif lowering_isa in (LoweringISA.APPLE_AIR_SG8X8, LoweringISA.APPLE_AIR_SPLIT_REDUCE):
                    # Honest simdgroup_matrix_8x8 ceiling (~0.88 * ALU FP32), NOT NAX 54 TFLOP/s!
                    raw_tf = alu_tf * 0.88
                else:
                    raw_tf = node.mma_tflops(sop.hw_operand)
                if apple_nax:
                    smem_rf_eff = min(1.0, 0.72 + 0.28 * (float(bm * bn) / max(1.0, float(bm + bn) * 42.6667)))
                elif exec_mode == "mma" and (not is_apple) and sop.rhs_atom == TensorAtom.NVFP4_E2M1:
                    smem_rf_eff = min(1.0, float(bm * bn) / max(1.0, float(bm + bn) * 48.0))
                else:
                    smem_rf_eff = 1.0
                eff_tf = max(0.1, raw_tf) * pipe_eff * occ_eff * wave_eff * smem_rf_eff
                t_s = (flops_s / (eff_tf * 1e12)) * 1e6
                if sop.rhs_atom == TensorAtom.INT4_SYM and exec_mode == "mma":
                    t_unpack = (prog.batch * n_eff * ks * 1.5 / (alu_tf * 1e12)) * 1e6
                    t_s = max(t_s, t_unpack)
                t_comp_us += t_s
            b_bpe_eff = _domain_avg_bpe(prog.inputs[1].domain) if len(prog.inputs) > 1 else a_bpe_eff

        ai = (2.0 * min(prog.m, bm) * bn * bk) / max(1.0, min(prog.m, bm) * bk * a_bpe_eff + bn * bk * b_bpe_eff)
        total_bytes = total_ab_bytes + prog.batch * prog.m * prog.n * 2.0

    bw_util = wave_eff * (occ_eff if is_c2_affine_scan else min(1.0, 0.70 + 0.30 * occ_eff))
    eff_bw = max(1.0, node.total_dram_bw_gbs * node.mem_bw_efficiency * bw_util)
    t_mem_us = (total_bytes / (eff_bw * 1e9)) * 1e6
    if intra_tg_ks4:
        tg_reduce_ops = float(total_tgs) * float(bm * bn * 4) * 4.0
        t_combine_us = (tg_reduce_ops / (alu_tf * 1e12)) * 1e6 + 0.03 * max(t_comp_us, t_mem_us)
    elif is_c2_affine_scan:
        # Stage-2 launch overhead for 2-stage zero-scratch chunked scan (traffic already accounted in total_bytes)
        t_combine_us = node.launch_alpha_us if split_factor > 1 else 0.0
    else:
        # Honest 2-stage Split-K/Split-KV combine cost: Stage 1 writes FP32 partials (4B*S) +
        # Stage 2 reads FP32 partials (4B*S) + Stage 2 launch overhead.
        t_combine_us = (
            (node.launch_alpha_us + (prog.batch * prog.m * prog.n * 8.0 * split_factor) / (eff_bw * 1e9) * 1e6)
            if split_factor > 1
            else 0.0
        )
    est_us = node.launch_alpha_us + max(t_comp_us, t_mem_us, t_dep_floor_us) + t_combine_us

    bits, base, shift, deg = solve_zero_conflict_swizzle(
        row_bytes=row_bytes_for_swz,
        sram_banks=cu.sram_banks,
        bank_width_bytes=cu.sram_bank_width_bytes,
    )
    way_tag = f"{lowering_isa.value}_{bm}x{bn}x{bk}_s{stages}_sg{num_subgroups}_sk{split_factor}"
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
        lowering_isa=lowering_isa,
        exec_codomain=exec_codomain,
        lut_sram_bytes=lut_sram_bytes,
    )


def pass_select_pareto_tile_plans(
    prog: TileMonoidProgram,
    node: NodeArch,
    *,
    max_frontier: int = 6,
    measure_fn: Callable[[ParetoTilePlan], float] | None = None,
) -> TileMonoidProgram:
    """Pass 2: Reflectively generate & prune multi-ISA polytope plans strictly from ComputeUnitArch."""
    cu = node.primary_cu
    is_apple = _is_apple_gpu_node(node)
    mon = prog.monoid
    has_contracts = any(isinstance(n, ContractNode) for n in prog.fold.body)
    is_rescaling_attn = (
        mon.requires_rescaling
        and mon.combine_kind == "online_softmax"
        and len(prog.inputs) >= 3
    )
    is_c2_affine_scan = (
        not has_contracts
        and mon.alg_class == ALG_C2_INTERVAL
        and mon.combine_kind == "affine_scan"
    )
    active_codec = prog.kv_codec if is_rescaling_attn else prog.weight_codec
    codec_profile = _codec_physical_profile(active_codec, node) if active_codec is not None else None
    is_fp8_gemm = (
        has_contracts
        and prog.weight_codec is None
        and len(prog.inputs) >= 2
        and prog.inputs[0].primary_atom is TensorAtom.FP8_E4M3
        and prog.inputs[1].primary_atom is TensorAtom.FP8_E4M3
    )
    candidates: list[ParetoTilePlan] = []

    if is_rescaling_attn:
        dv = int(dict(prog.metadata).get("D_v", 128))
        bqs = (32, 64, 128) if is_apple else (64,)
        bkvs = (32, 64, 128) if is_apple else (32, 64)
        if prog.indirect_domain is not None and prog.indirect_domain.mode == "paged_kv":
            ps = max(1, int(prog.indirect_domain.page_size))
            aligned_bkvs = tuple(b for b in bkvs if (b % ps) == 0 or (ps % b) == 0)
            if aligned_bkvs:
                bkvs = aligned_bkvs
            elif ps >= 16:
                bkvs = (ps, ps * 2)
        if _is_sm120_aot_fa4_eligible(prog, node):
            for bq_a, bkv_a, st_a, nsg_a in ((64, 64, 3, 4), (64, 64, 3, 8), (128, 64, 3, 8)):
                p_aot = _evaluate_candidate_plan(
                    prog, node, bm=bq_a, bn=dv, bk=bkv_a,
                    stages=st_a, num_subgroups=nsg_a, q_in_regs=True, split_override=1,
                    exec_mode="mma", lowering_isa=LoweringISA.SM120_AOT_FA4,
                    codec_profile=codec_profile,
                )
                if p_aot is not None:
                    candidates.append(p_aot)
        if _is_apple_nax_attn_eligible(prog, node):
            for bq_n, bkv_n in ((32, 32), (32, 64), (64, 32), (64, 64)):
                if bkv_n > max(64, prog.k):
                    continue
                for sp_k in (1, 2, 4, 8, 16):
                    if sp_k > 1 and (prog.k < sp_k * bkv_n or (prog.k % sp_k) != 0):
                        continue
                    p_nax_attn = _evaluate_candidate_plan(
                        prog, node, bm=bq_n, bn=dv, bk=bkv_n,
                        stages=2, num_subgroups=4, q_in_regs=False, split_override=sp_k,
                        exec_mode="mma", lowering_isa=LoweringISA.APPLE_AIR_NAX_ATTN,
                        codec_profile=codec_profile,
                    )
                    if p_nax_attn is not None:
                        candidates.append(p_nax_attn)
        for bq in bqs:
            for bkv in bkvs:
                if bkv > max(64, prog.k):
                    continue
                for stages in ((2, 3) if is_apple else (1, 2, 3)):
                    for nsg in (4, 8):
                        for q_reg in (False, True):
                            for sp_k in (1, 2, 4, 8):
                                if sp_k > 1 and prog.k < sp_k * bkv:
                                    continue
                                isa_a = (
                                    (LoweringISA.APPLE_AIR_SPLIT_REDUCE if sp_k > 1 else LoweringISA.APPLE_AIR_SG8X8)
                                    if is_apple
                                    else (LoweringISA.SM120_TC_SPLITKV_FA if sp_k > 1 else LoweringISA.SM120_TC_FA)
                                )
                                p = _evaluate_candidate_plan(
                                    prog, node, bm=bq, bn=dv, bk=bkv,
                                    stages=stages, num_subgroups=nsg, q_in_regs=q_reg,
                                    split_override=sp_k, exec_mode="mma", lowering_isa=isa_a,
                                    codec_profile=codec_profile,
                                )
                                if p is not None:
                                    candidates.append(p)
    elif is_c2_affine_scan:
        L_ext = max(1, int(prog.fold.domain_extent))
        nsg_scan = 1 if is_apple else 4  # 32-thread simdgroup on Apple AIR, 128-thread CTA on SM120
        for sp_l in (1, 2, 4, 8, 16, 32):
            if sp_l > 1 and (L_ext // sp_l) < 32:
                continue
            isa_c2 = (
                (LoweringISA.APPLE_AIR_C2_CHUNKED if sp_l > 1 else LoweringISA.APPLE_AIR_SIMT)
                if is_apple
                else (LoweringISA.SM120_C2_CHUNKED if sp_l > 1 else LoweringISA.SM120_SIMT_JIT)
            )
            p = _evaluate_candidate_plan(
                prog, node, bm=32, bn=min(64, max(1, prog.n)), bk=64,
                stages=1, num_subgroups=nsg_scan, q_in_regs=False,
                split_override=sp_l, exec_mode="vector", lowering_isa=isa_c2,
                codec_profile=codec_profile,
            )
            if p is not None:
                candidates.append(p)
    elif not has_contracts:
        is_simt_tile_op = prog.kind in _SIMT_TILE_KINDS
        bm_grid = (1, 4, 16) if prog.kind in ("rms_norm", "rope") else (16, 32, 64)
        bk_grid = (min(64, max(1, prog.k)),) if is_simt_tile_op else (32, 64, 128)
        st_grid = (1,) if is_simt_tile_op else (1, 2)
        for bm in bm_grid:
            for bk in bk_grid:
                if (not is_simt_tile_op) and bk > max(64, prog.k):
                    continue
                for stages in st_grid:
                    for nsg in (2, 4, 8):
                        isa_v = LoweringISA.APPLE_AIR_SIMT if is_apple else LoweringISA.SM120_SIMT_JIT
                        p = _evaluate_candidate_plan(
                            prog, node, bm=bm, bn=min(64, max(1, prog.n)), bk=bk,
                            stages=stages, num_subgroups=nsg, q_in_regs=False,
                            split_override=1 if is_simt_tile_op else None,
                            exec_mode="vector", lowering_isa=isa_v,
                            codec_profile=codec_profile,
                        )
                        if p is not None:
                            candidates.append(p)
    else:
        # C0 Contract multi-ISA polytope: GEMV + Apple NAX (FullK, KS4, MixedStratum, Codec) + SG8x8 + SM120 TC
        has_quant_act = (
            len(prog.inputs) >= 1
            and prog.inputs[0].primary_atom in (TensorAtom.INT8_SYM, TensorAtom.FP8_E4M3)
        )
        if (
            mon.alg_class == ALG_C0_COMM
            and mon.combine_kind == "sum"
            and prog.batch == 1
            and prog.m <= 64
            and prog.weight_codec is None
            and not (not is_apple and has_quant_act)
        ):
            gemv_nsg = 8 if not is_apple else 4
            isa_gemv = LoweringISA.APPLE_AIR_SIMT if is_apple else LoweringISA.SM120_SIMT_JIT
            for m_tile in sorted({min(prog.m, 4), min(prog.m, 8)}):
                for bn_g in ((8,) if not is_apple else (4, 8)):
                    p_g = _evaluate_candidate_plan(
                        prog, node, bm=m_tile, bn=bn_g, bk=min(prog.k, 128),
                        stages=1, num_subgroups=gemv_nsg, q_in_regs=False,
                        split_override=1, exec_mode="gemv", lowering_isa=isa_gemv,
                        codec_profile=codec_profile,
                    )
                    if p_g is not None:
                        candidates.append(p_g)

        if is_apple:
            nax_ok = _is_nax_contract_eligible(prog, node)
            if nax_ok:
                # 1. Metal 4 NAX Full-K cooperative tensor candidates (54T BF16 / 92T I8)
                for bm, bn, bk, nsg in ((32, 32, 64, 1), (32, 64, 64, 2), (64, 32, 64, 2), (64, 64, 64, 4)):
                    p_nax = _evaluate_candidate_plan(
                        prog, node, bm=bm, bn=bn, bk=bk, stages=2, num_subgroups=nsg,
                        q_in_regs=False, split_override=1, exec_mode="mma",
                        lowering_isa=LoweringISA.APPLE_AIR_NAX_FULLK,
                        codec_profile=codec_profile,
                    )
                    if p_nax is not None:
                        candidates.append(p_nax)
                # 2. Metal 4 NAX 32x32 intra-TG Split-K=4 candidate (4 SGs cooperating along K!)
                if prog.k >= 256 and (prog.k % 64) == 0:
                    p_ks4 = _evaluate_candidate_plan(
                        prog, node, bm=32, bn=32, bk=64, stages=2, num_subgroups=4,
                        q_in_regs=False, split_override=4, exec_mode="mma",
                        lowering_isa=LoweringISA.APPLE_AIR_NAX_KS4,
                        codec_profile=codec_profile,
                    )
                    if p_ks4 is not None:
                        candidates.append(p_ks4)
            # 3. Metal 4 NAX Mixed-Stratum (BF16 + INT8/INT4 BlockSplit) candidates
            if _is_apple_nax_mixed_stratum_eligible(prog, node):
                ms_dims = _extract_mixed_stratum_dims(prog)
                for bm, bn, bk, nsg in ((32, 32, 64, 1), (32, 64, 64, 2), (64, 32, 64, 2), (64, 64, 64, 4)):
                    p_ms = _evaluate_candidate_plan(
                        prog, node, bm=bm, bn=bn, bk=bk, stages=2, num_subgroups=nsg,
                        q_in_regs=False, split_override=1, exec_mode="mma",
                        lowering_isa=LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM,
                        codec_profile=codec_profile,
                    )
                    if p_ms is not None:
                        candidates.append(p_ms)
                if ms_dims is not None and ms_dims[1] >= 256 and (ms_dims[1] % 64) == 0:
                    p_ms_ks4 = _evaluate_candidate_plan(
                        prog, node, bm=32, bn=32, bk=64, stages=2, num_subgroups=4,
                        q_in_regs=False, split_override=4, exec_mode="mma",
                        lowering_isa=LoweringISA.APPLE_AIR_NAX_MIXED_STRATUM,
                        codec_profile=codec_profile,
                    )
                    if p_ms_ks4 is not None:
                        candidates.append(p_ms_ks4)
            # 4. Universal hardware-free CodecExpr lowering into Apple Metal 4 NAX AIR
            if prog.weight_codec is not None:
                for bm, bn, bk, nsg in ((32, 32, 64, 1), (32, 64, 64, 2), (64, 32, 64, 2), (64, 64, 64, 4)):
                    for sp_k in (1, 2, 4, 8):
                        if sp_k > 1 and prog.k < sp_k * 64:
                            continue
                        p_cod = _evaluate_candidate_plan(
                            prog, node, bm=bm, bn=bn, bk=bk, stages=2, num_subgroups=nsg,
                            q_in_regs=False, split_override=sp_k, exec_mode="mma",
                            lowering_isa=LoweringISA.APPLE_AIR_NAX_CODEC,
                            codec_profile=codec_profile,
                        )
                        if p_cod is not None:
                            candidates.append(p_cod)
            # 5. Apple SG8x8 & 2-stage Split-K candidates (honestly priced at SG8x8 ceiling!)
            for bm, bn, bk, nsg in ((32, 32, 32, 1), (64, 64, 32, 4)):
                for sp_k in (1, 2, 4, 8):
                    if sp_k > 1 and prog.k < sp_k * 64:
                        continue
                    isa_sg = LoweringISA.APPLE_AIR_SPLIT_REDUCE if sp_k > 1 else LoweringISA.APPLE_AIR_SG8X8
                    p_sg = _evaluate_candidate_plan(
                        prog, node, bm=bm, bn=bn, bk=bk, stages=2, num_subgroups=nsg,
                        q_in_regs=False, split_override=sp_k, exec_mode="mma",
                        lowering_isa=isa_sg,
                        codec_profile=codec_profile,
                    )
                    if p_sg is not None:
                        candidates.append(p_sg)
        else:
            # SM120 TC-MMA polytope: enumerate BOTH unsplit (sk=1) AND Split-K (sk=2,4,8) across bk=32,64!
            sm120_mma_shapes = (
                (64, 64, 32, 2, 4),
                (64, 64, 64, 2, 4),
                (64, 64, 64, 3, 4),
                (64, 128, 64, 2, 4),
                (64, 128, 64, 3, 4),
                (128, 64, 64, 3, 4),
                (128, 128, 64, 2, 8),
                (128, 128, 64, 3, 8),
            )
            for bm, bn, bk, stages, nsg in sm120_mma_shapes:
                if (prog.weight_codec is not None or is_fp8_gemm) and bk != 64:
                    continue
                for sp_k in (1, 2, 4, 8):
                    if sp_k > 1 and (prog.k < sp_k * bk or (prog.k % (sp_k * bk)) != 0):
                        continue
                    isa_tc = LoweringISA.SM120_TC_JIT_SPLITK if sp_k > 1 else LoweringISA.SM120_TC_JIT_UNSPLIT
                    p = _evaluate_candidate_plan(
                        prog, node, bm=bm, bn=bn, bk=bk,
                        stages=stages, num_subgroups=nsg, q_in_regs=False,
                        split_override=sp_k, exec_mode="mma", lowering_isa=isa_tc,
                        codec_profile=codec_profile,
                    )
                    if p is not None:
                        candidates.append(p)

    if not candidates:
        raise ValueError(
            f"No feasible typed ParetoTilePlan found for TileMonoidProgram "
            f"{prog.name!r} (kind={prog.kind!r}, m={prog.m}, n={prog.n}, k={prog.k}) "
            f"on node {node.sku_id!r} (usable_sram_bytes={cu.usable_sram_bytes}, "
            f"max_regs_per_thread={cu.max_regs_per_thread})"
        )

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
