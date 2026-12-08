# SPDX-License-Identifier: Apache-2.0
"""Unified Typed Tile-Monoid IR: Algebra, Multi-Stratum Elaboration, & Multi-ISA Pareto Solver."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import math
from typing import Any, Callable, Mapping, Protocol, Sequence

from .abi_schema import MatmulTileFactorization, align_up_bytes
from .algebra import (
    ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL,
    RED_AFFINE_SCAN_F32, RED_GUMBEL_MAX_F32, RED_MATRIX_SCAN_F32,
    RED_ONLINE_LSE_F32, RED_ONLINE_SOFTMAX_F32, RED_SUM_F32, RED_WELFORD_F32,
    REGISTRY as ALGEBRA_REGISTRY, AlgebraicOp,
)
from .basis_gauge_types import (
    IndirectMode, MonoidKind, ScanDirection, parse_indirect_mode,
    parse_monoid_kind, parse_scan_direction, parse_tile_monoid_metadata,
)
from .contract_ir import (
    MixedTensorDomain, StratumSpec, StreamingSoftmaxContract, TensorAtom,
    TensorContract, validate_library_compute_atom,
)
from .fabric_flow_ir import (
    AliasSlice, AsyncOp, ClusterCollectiveSpec, CollectiveOp, CollectiveStageToken,
    InterconnectFabric, InterconnectLink, LinearTypestateError, OrthoTransformKind, Placement,
    RowOpKind, StratumPackKind, SyncDomain, TB5_MESH0_RDMA_LINK, TileOpExpr, TileStageToken,
    TileTransferEdge, TransferMechanism, adjoint_tile_transfer_edge,
    ir_ortho, ir_pack, ir_row_op, ir_source,
    verify_disjoint_aliases, verify_linear_collective_tokens, verify_linear_tokens,
)
from .hardware_model import (
    ComputeUnitArch, HwOperand, InterDieSyncContract, M5_MAX_NODE, M5_ULTRA_NODE, MmaUnitSpec,
    NODE_REGISTRY, NodeArch, RTX_5090_NODE, get_node_arch, isa_engine_id, solve_inter_die_overlap,
)

# 1. Core Types: Uniformity, LayoutMorphism, Tile Algebra, TensorType, Monoid

class Uniformity(str, Enum): UNIFORM = "uniform"; LANE = "lane"
class FpContract(str, Enum): FMA_FUSED = "fma_fused"; IEEE_RN = "ieee_rn"
class TileRegion(str, Enum): EMPTY = "empty"; INTERIOR = "interior"; BOUNDARY = "boundary"

@dataclass(frozen=True)
class LayoutMorphism:
    """Affine + bijective GF(2)^k SRAM XOR-swizzle morphism: Coord -> byte offset."""
    shape: tuple[int, ...]; strides: tuple[int, ...]; elem_bytes: int = 2
    swizzle_bits: int = 0; swizzle_base: int = 4; swizzle_shift: int = 7; offset_bytes: int = 0

    def linear_byte_offset(self, coord: Sequence[int]) -> int:
        return int(self.offset_bytes) + sum(int(c) * int(s) for c, s in zip(coord, self.strides)) * int(self.elem_bytes)

    def swizzle_byte_offset(self, byte_offset: int) -> int:
        return byte_offset if self.swizzle_bits <= 0 else (byte_offset ^ (((byte_offset >> self.swizzle_shift) & ((1 << self.swizzle_bits) - 1)) << self.swizzle_base))

    def physical_byte_offset(self, coord: Sequence[int]) -> int:
        return self.swizzle_byte_offset(self.linear_byte_offset(coord))

    def transpose(self, perm: Sequence[int] | None = None) -> LayoutMorphism:
        r = len(self.shape); p = tuple(range(r - 1, -1, -1)) if perm is None else tuple(int(i) for i in perm)
        if len(p) != r or sorted(p) != list(range(r)): raise ValueError(f"Invalid transpose permutation {perm!r} for rank {r}")
        return replace(self, shape=tuple(self.shape[i] for i in p), strides=tuple(self.strides[i] for i in p))

    def subtile(self, starts: Sequence[int], shape: Sequence[int]) -> LayoutMorphism:
        if len(starts) != len(self.shape) or len(shape) != len(self.shape): raise ValueError(f"subtile rank mismatch for rank {len(self.shape)}")
        delta, ns = 0, []
        for dim, st, sr, ext in zip(self.shape, starts, self.strides, shape):
            si, ei = int(st), int(ext)
            if si < 0 or ei < 0 or (dim > 0 and si + ei > dim): raise ValueError(f"subtile [{si}, {si + ei}) invalid for dim {dim}")
            delta += si * int(sr); ns.append(ei)
        return replace(self, shape=tuple(ns), offset_bytes=int(self.offset_bytes) + delta * int(self.elem_bytes))

    def broadcast(self, axis: int, size: int) -> LayoutMorphism:
        sz, r, ax = int(size), len(self.shape), int(axis)
        ax = ax + r + 1 if ax < 0 else ax
        if sz < 1 or ax < 0 or ax > r: raise ValueError(f"Invalid broadcast(axis={axis}, size={size}) for rank {r}")
        ns, nst = list(self.shape), list(self.strides)
        if ax < r and int(ns[ax]) == 1: ns[ax], nst[ax] = sz, 0
        else: ns.insert(ax, sz); nst.insert(ax, 0)
        return replace(self, shape=tuple(ns), strides=tuple(nst))

    def with_swizzle(self, swizzle_bits: int, swizzle_base: int = 4, swizzle_shift: int = 7) -> LayoutMorphism:
        sb, sbase, sshift = int(swizzle_bits), int(swizzle_base), int(swizzle_shift)
        if sb < 0 or sbase < 0 or sshift < 0: raise ValueError(f"Swizzle parameters must be non-negative: {(sb, sbase, sshift)}")
        return replace(self, swizzle_bits=sb, swizzle_base=sbase, swizzle_shift=sshift)

    def compose(self, outer: LayoutMorphism) -> LayoutMorphism:
        eb, oeb = max(1, int(self.elem_bytes)), max(1, int(outer.elem_bytes))
        if int(outer.offset_bytes) % oeb != 0: raise ValueError(f"outer.offset_bytes ({outer.offset_bytes}) not divisible by {oeb}")
        off0, inner_sh = int(outer.offset_bytes) // oeb, tuple(max(1, int(d)) for d in self.shape)
        def _unravel(flat: int) -> tuple[int, ...]:
            rem, c = int(flat), [0] * len(inner_sh)
            for i in range(len(inner_sh) - 1, 0, -1): c[i], rem = rem % inner_sh[i], rem // inner_sh[i]
            if inner_sh: c[0] = rem
            return tuple(c)
        base_b, nst = self.linear_byte_offset(_unravel(off0)), []
        for ext_i, st_i in zip(outer.shape, outer.strides):
            ext, st = int(ext_i), int(st_i)
            if ext <= 1 or st == 0: nst.append(0); continue
            delta = self.linear_byte_offset(_unravel(off0 + st)) - base_b
            if delta % eb != 0 or (ext > 2 and any(self.linear_byte_offset(_unravel(off0 + p * st)) != base_b + p * delta for p in (ext - 1, ext // 2))):
                raise ValueError(f"Non-affine layout composition: inner={self}, outer={outer}")
            nst.append(delta // eb)
        sw = (self.swizzle_bits, self.swizzle_base, self.swizzle_shift) if self.swizzle_bits > 0 else (outer.swizzle_bits, outer.swizzle_base, outer.swizzle_shift)
        return LayoutMorphism(tuple(int(d) for d in outer.shape), tuple(nst), eb, sw[0], sw[1], sw[2], base_b)

    def is_zero_copy_contiguous(self) -> bool:
        if self.swizzle_bits != 0: return False
        exp = 1
        for dim, st in zip(reversed(self.shape), reversed(self.strides)):
            if int(dim) > 1:
                if int(st) != exp: return False
                exp *= int(dim)
        return True

    def emit_swizzle_expr(self, byte_off_var: str, lang: str = "cuda", *, int_ty: str = "i32", out_var: str | None = None) -> str:
        t = lang.strip().lower()
        if t not in ("cuda", "msl", "air"): raise ValueError(f"Unsupported swizzle lang {lang!r}")
        mask = (1 << self.swizzle_bits) - 1
        if t in ("cuda", "msl"):
            return str(byte_off_var) if self.swizzle_bits <= 0 else f"(({byte_off_var}) ^ (((({byte_off_var}) >> {self.swizzle_shift}) & {mask}) << {self.swizzle_base}))"
        var = byte_off_var if byte_off_var.startswith("%") else f"%{byte_off_var}"; stem = var.lstrip("%")
        dst = out_var if (out_var and out_var.startswith("%")) else (f"%{out_var}" if out_var else f"%{stem}_swz")
        if self.swizzle_bits <= 0: return f"  {dst} = add {int_ty} {var}, 0"
        return f"  %{stem}_swz_shr = lshr {int_ty} {var}, {self.swizzle_shift}\n  %{stem}_swz_msk = and {int_ty} %{stem}_swz_shr, {mask}\n  %{stem}_swz_shl = shl {int_ty} %{stem}_swz_msk, {self.swizzle_base}\n  {dst} = xor {int_ty} {var}, %{stem}_swz_shl"

    def bank_conflict_degree(self, sram_banks: int, bank_width_bytes: int, group_coords: Sequence[Sequence[int]]) -> int:
        if sram_banks <= 0 or bank_width_bytes <= 0 or not group_coords: return 1
        bw: dict[int, set[int]] = {}
        for c in group_coords: w = self.physical_byte_offset(c) // bank_width_bytes; bw.setdefault(w % sram_banks, set()).add(w)
        return max((len(ws) for ws in bw.values()), default=1)

@dataclass(frozen=True)
class HardwareTileAlgebra:
    target: str; mma_m: int; mma_n: int; mma_k_bf16: int; mma_k_fp8: int; mma_k_nvfp4: int
    warp_size: int; fwht_quantum: int; cacheline_bytes: int; max_grid_y: int

    @classmethod
    def from_node_arch(cls, target: str | NodeArch) -> HardwareTileAlgebra:
        node = get_node_arch(target); cu = node.primary_cu
        m_bf = cu.mma_for(HwOperand.BF16) or cu.mma_for(HwOperand.F16)
        m_fp8 = cu.mma_for(HwOperand.FP8) or cu.mma_for(HwOperand.I8) or m_bf
        m_fp4 = cu.mma_for(HwOperand.FP4) or m_fp8 or m_bf
        return cls(node.sku_id, m_bf.tile_m if m_bf else 8, m_bf.tile_n if m_bf else 8, m_bf.tile_k if m_bf else 8, m_fp8.tile_k if m_fp8 else 8, m_fp4.tile_k if m_fp4 else 8, cu.warp_size, node.fwht_quantum, cu.cacheline_bytes, node.max_grid_dims[1])

SM120_TILE_ALGEBRA: HardwareTileAlgebra = HardwareTileAlgebra.from_node_arch(RTX_5090_NODE)
AS5_METAL4_TILE_ALGEBRA: HardwareTileAlgebra = HardwareTileAlgebra("as5_metal4", 8, 8, 8, 8, 8, M5_ULTRA_NODE.primary_cu.warp_size, M5_ULTRA_NODE.fwht_quantum, M5_ULTRA_NODE.primary_cu.cacheline_bytes, M5_ULTRA_NODE.max_grid_dims[1])
_FWHT_CODEC_TOKS = ("had", "fwht", "nvfp4", "fp4", "bs46", "block_split", "k6v4", "kalomaze", "sel2", "wcodec", "lt8")

def tile_algebra_for_target(target_hint: Any) -> HardwareTileAlgebra:
    if isinstance(target_hint, HardwareTileAlgebra): return target_hint
    if isinstance(target_hint, NodeArch): return HardwareTileAlgebra.from_node_arch(target_hint)
    if isinstance(target_hint, str):
        key = target_hint.strip().lower().replace("-", "_")
        if key == "as5_metal4": return AS5_METAL4_TILE_ALGEBRA
        if key in NODE_REGISTRY: return HardwareTileAlgebra.from_node_arch(NODE_REGISTRY[key])
    hint = str(getattr(target_hint[0], "name", target_hint[0]) if isinstance(target_hint, (tuple, list)) and target_hint else (target_hint or "")).lower()
    if any(t in hint for t in ("as5", "m5", "m4", "metal", "mps", "tb5", "rdma")): return AS5_METAL4_TILE_ALGEBRA
    if any(t in hint for t in ("sm120", "sm100", "rtx", "cuda", "hopper", "blackwell", "5090", "b200", "h100")): return SM120_TILE_ALGEBRA
    raise ValueError(f"Unknown tile algebra target {target_hint!r}; pass an explicit NodeArch, HardwareTileAlgebra, or known SKU key")

def tile_quantum_for_op(algebra: HardwareTileAlgebra, *, op_family: str, dtype_or_codec: str | int | None = None) -> tuple[int, int, int]:
    fam, cs = op_family.lower(), ("" if dtype_or_codec is None else str(dtype_or_codec).lower())
    if fam in ("wcodec_linear", "block_split_linear", "moe_routed", "kv_store") or any(t in cs for t in _FWHT_CODEC_TOKS) or (isinstance(dtype_or_codec, int) and dtype_or_codec > 0):
        return algebra.mma_m, algebra.mma_n, algebra.fwht_quantum
    if fam == "attention": return algebra.mma_m, algebra.mma_n, (algebra.fwht_quantum if any(t in cs for t in ("had", "bs46", "k6v4", "kalomaze")) else algebra.mma_k_bf16)
    return algebra.mma_m, algebra.mma_n, (algebra.mma_k_fp8 if any(t in cs for t in ("fp8", "mxfp8", "e4m3", "int8")) else algebra.mma_k_bf16)

def factorize_matmul_dims(algebra: HardwareTileAlgebra, *, m: int | str, n: int | str, k: int | str, op_family: str = "linear", dtype_or_codec: str | int | None = None) -> MatmulTileFactorization:
    tm, tn, tk = tile_quantum_for_op(algebra, op_family=op_family, dtype_or_codec=dtype_or_codec)
    al = lambda d, q: ((a := align_up_bytes(d, q)), a // q, a - d) if (isinstance(d, int) and not isinstance(d, bool) and d > 0) else (d, None, 0)
    n_al, nt_n, pad_n = al(n, tn); k_al, nt_k, pad_k = al(k, tk)
    return MatmulTileFactorization(algebra.target, op_family, m, n, k, tm, tn, tk, n_al, k_al, nt_n, nt_k, pad_n, pad_k, (pad_n == 0 and pad_k == 0), 0.0)

@dataclass(frozen=True)
class TensorType:
    name: str; shape: tuple[int, ...]; domain: MixedTensorDomain; layout: LayoutMorphism; uniformity: Uniformity = Uniformity.LANE
    def __post_init__(self) -> None:
        for st in self.domain.strata: validate_library_compute_atom(st.atom)
    is_multi_stratum = property(lambda self: len(self.domain.strata) > 1)
    primary_atom = property(lambda self: self.domain.primary_atom)

@dataclass(frozen=True)
class MonoidSpec:
    alg_op: AlgebraicOp; combine_kind: str; carrier_names: tuple[str, ...]; carrier_shapes: tuple[tuple[int, ...], ...]
    aux_bytes_per_row: int = 0; is_block_scalar_gain: bool = True; requires_rescaling: bool = False
    alg_class = property(lambda self: int(self.alg_op.alg_class))
    identity = property(lambda self: tuple(self.alg_op.identity))
    is_associative = property(lambda self: self.alg_class in (ALG_C0_COMM, ALG_C1_LIFTED, ALG_C2_INTERVAL))
    is_commutative = property(lambda self: self.alg_class in (ALG_C0_COMM, ALG_C1_LIFTED))
    requires_contiguous_intervals = property(lambda self: self.alg_class == ALG_C2_INTERVAL)

sum_monoid = lambda m, n: MonoidSpec(ALGEBRA_REGISTRY[RED_SUM_F32], "sum", ("acc",), ((m, n),), 0, True, False)
online_softmax_monoid = lambda m, dv: MonoidSpec(ALGEBRA_REGISTRY[RED_ONLINE_SOFTMAX_F32], "online_softmax", ("row_max", "row_sum", "acc_o"), ((m,), (m,), (m, dv)), 8, True, True)
online_lse_monoid = lambda m: MonoidSpec(ALGEBRA_REGISTRY[RED_ONLINE_LSE_F32], "online_lse", ("row_max", "row_sum"), ((m,), (m,)), 8, True, True)
welford_monoid = lambda m: MonoidSpec(ALGEBRA_REGISTRY[RED_WELFORD_F32], "welford", ("count", "mean", "m2"), ((m,), (m,), (m,)), 12, True, False)
gumbel_max_monoid = lambda m: MonoidSpec(ALGEBRA_REGISTRY[RED_GUMBEL_MAX_F32], "gumbel_max", ("key_max", "win_id", "lse"), ((m,), (m,), (m,)), 12, True, False)
def affine_scan_monoid(d: int, *, is_block_scalar_gain: bool = True) -> MonoidSpec:
    sc = bool(is_block_scalar_gain)
    return MonoidSpec(ALGEBRA_REGISTRY[RED_AFFINE_SCAN_F32], "affine_scan", ("decay", "state"), ((1,) if sc else (d,), (d,)), 4 if sc else int(d) * 4, sc, False)
def matrix_scan_monoid(d_k: int, d_v: int, wy_rank: int | None = None) -> MonoidSpec:
    dk, dv = int(d_k), int(d_v)
    if wy_rank is not None and int(wy_rank) > 0:
        rk = int(wy_rank); return MonoidSpec(ALGEBRA_REGISTRY[RED_MATRIX_SCAN_F32], "matrix_scan", ("wy_w", "wy_y", "state"), ((dk, rk), (dk, rk), (dk, dv)), 2 * rk * dk * 4, False, False)
    return MonoidSpec(ALGEBRA_REGISTRY[RED_MATRIX_SCAN_F32], "matrix_scan", ("transition", "state"), ((dk, dk), (dk, dv)), dk * dk * 4, False, False)

# 2. Affine Guard, IR Nodes, LoweringISA (19 Backends), & Program Container

@dataclass(frozen=True)
class AffineGuard:
    kind: str; diag: int = 1; window_size: int = 0; k_limit: int = 0; children: tuple[AffineGuard, ...] = ()
    always_true = staticmethod(lambda: AffineGuard("always_true"))
    causal = staticmethod(lambda diag=1: AffineGuard("causal", diag=int(diag)))
    window = staticmethod(lambda window_size: AffineGuard("window", window_size=int(window_size)))
    bounds = staticmethod(lambda k_limit: AffineGuard("bounds", k_limit=int(k_limit)))
    @staticmethod
    def combine(*guards: AffineGuard) -> AffineGuard:
        flat = [c for g in guards for c in (g.children if g.kind == "and" else (() if g.kind == "always_true" else (g,)))]
        return AffineGuard.always_true() if not flat else (flat[0] if len(flat) == 1 else AffineGuard("and", children=tuple(flat)))
    def evaluate_tile(self, q_lo: int, q_hi: int, k_lo: int, k_hi: int) -> TileRegion:
        if q_hi <= q_lo or k_hi <= k_lo: return TileRegion.EMPTY
        if self.kind == "always_true": return TileRegion.INTERIOR
        if self.kind == "bounds": return TileRegion.EMPTY if k_lo >= self.k_limit else (TileRegion.INTERIOR if k_hi <= self.k_limit else TileRegion.BOUNDARY)
        if self.kind == "causal": return TileRegion.EMPTY if k_lo > (q_hi - 1) + self.diag - 1 else (TileRegion.INTERIOR if (k_hi - 1) <= q_lo + self.diag - 1 else TileRegion.BOUNDARY)
        if self.kind == "window":
            w = self.window_size
            return TileRegion.EMPTY if (k_hi - 1 < q_lo - w or k_lo > (q_hi - 1) + w) else (TileRegion.INTERIOR if (k_lo >= (q_hi - 1) - w and (k_hi - 1) <= q_lo + w) else TileRegion.BOUNDARY)
        if self.kind == "and":
            regs = [c.evaluate_tile(q_lo, q_hi, k_lo, k_hi) for c in self.children]
            return TileRegion.EMPTY if any(r == TileRegion.EMPTY for r in regs) else (TileRegion.INTERIOR if all(r == TileRegion.INTERIOR for r in regs) else TileRegion.BOUNDARY)
        return TileRegion.BOUNDARY

@dataclass(frozen=True)
class StratumMmaOp:
    stratum_idx: int; col_start: int; col_extent: int; lhs_atom: TensorAtom; rhs_atom: TensorAtom
    hw_operand: HwOperand; mma_spec: MmaUnitSpec | None; scale_group: int = 0; basis: str = "id"
@dataclass(frozen=True)
class ContractNode:
    name: str; lhs: TensorType; rhs: TensorType; m: int; n: int; k: int
    accum_atom: TensorAtom = TensorAtom.FP32; fp_contract: FpContract = FpContract.FMA_FUSED; stratum_ops: tuple[StratumMmaOp, ...] = ()
@dataclass(frozen=True)
class MapCoordNode:
    name: str; src_name: str; coord_vars: tuple[str, ...]; expr_kind: str
    params: tuple[tuple[str, Any], ...] = (); guard: AffineGuard = field(default_factory=AffineGuard.always_true); fp_contract: FpContract = FpContract.FMA_FUSED
@dataclass(frozen=True)
class DomainPartition:
    region: TileRegion; tile_start: int; tile_end: int; needs_mask: bool; uses_hw_oob_zero: bool = False
@dataclass(frozen=True)
class MonoidFoldNode:
    name: str; axis: str; domain_extent: int; tile_size: int; monoid: MonoidSpec
    body: tuple[ContractNode | MapCoordNode, ...]; split_factor: int = 1
    domain_partitions: tuple[DomainPartition, ...] = (); requires_combine: bool = False
@dataclass(frozen=True)
class EpilogueNode:
    name: str; inputs: tuple[str, ...]; expr_kind: str; params: tuple[tuple[str, Any], ...] = (); out_type: TensorType | None = None
    ortho_transform = property(lambda self: dict(self.params).get("ortho_transform", None))

class LoweringISA(str, Enum):
    """Closed backend ISA sum type indexed by ``EMITTERS[plan.lowering_isa]``."""
    APPLE_AIR_NAX_GEMM = "apple_air_nax_gemm"; APPLE_AIR_NAX_ATTN = "apple_air_nax_attn"
    APPLE_AIR_C2_CHUNKED = "apple_air_c2_chunked"; APPLE_AIR_SIMT = "apple_air_simt"
    APPLE_ANE = "apple_ane"; APPLE_SME2 = "apple_sme2"
    SM120_TC_JIT_UNSPLIT = "sm120_tc_jit_unsplit"; SM120_TC_JIT_SPLITK = "sm120_tc_jit_splitk"
    SM120_TC_FA = "sm120_tc_fa"; SM120_TC_SPLITKV_FA = "sm120_tc_splitkv_fa"
    SM120_C2_CHUNKED = "sm120_c2_chunked"; SM120_SIMT_JIT = "sm120_simt_jit"

@dataclass(frozen=True)
class ParetoTilePlan:
    way_tag: str; bm: int; bn: int; bk: int; stages: int; num_subgroups: int; split_factor: int
    q_in_regs: bool; swizzle_bits: int; swizzle_base: int; swizzle_shift: int; sram_bytes: int
    est_regs_per_thread: int; active_tgs_per_cu: int; total_tgs: int; arithmetic_intensity: float
    est_us: float; uses_hw_oob_zero: bool; bank_conflict_degree: int = 1; exec_mode: str = "mma"
    lowering_isa: LoweringISA = LoweringISA.SM120_TC_JIT_UNSPLIT; exec_codomain: str = "bf16"; lut_sram_bytes: int = 0
    warp_grid: tuple[int, int] = (0, 0); vector_lanes: int = 0; use_vec_4sg: bool = False
    sync_contract: InterDieSyncContract = InterDieSyncContract()
    use_tg_cache: bool = False; vec_pub: bool = False; full_dv_resident: bool = True
    skip_mask_block: int = 0; codebook_space_s: int = 0; codebook_group_dim: int = 1

    def workspace_demands(
        self, op_step: int, op_id: str, *, batch: int = 1, m: int = 0, n: int = 0,
        d_state: int = 0, head_dim: int = 0, q_len: int = 0,
        needs_gate_up_scratch: bool = False, needs_fa4_lse_scratch: bool = False,
        is_attention: bool = False, sparse_max_tasks: int = 0,
        sparse_x_perm_bytes: int = 0, sparse_sa_perm_bytes: int = 0, align_bytes: int = 256,
    ) -> tuple[Any, ...]:
        """Declare exact symbolic page-table workspace demands for this plan (no private allocators)."""
        from .page_table_ir import OpScratchSpec
        isa, b, sf = self.lowering_isa, max(1, int(batch)), max(1, int(self.split_factor))
        eff_q, eff_hd = (q_len if q_len > 0 else m), (head_dim if head_dim > 0 else n)
        split_kv = isa in (LoweringISA.SM120_TC_SPLITKV_FA, LoweringISA.APPLE_AIR_NAX_ATTN) or (isa is LoweringISA.APPLE_AIR_SIMT and (is_attention or (m <= 0 and n <= 0 and q_len > 0 and head_dim > 0)))
        split_k = isa in (LoweringISA.SM120_TC_JIT_SPLITK, LoweringISA.APPLE_AIR_NAX_GEMM)
        c2_chunk = isa in (LoweringISA.SM120_C2_CHUNKED, LoweringISA.APPLE_AIR_C2_CHUNKED) and sf > 1 and d_state > 0
        rules = (
            (split_k and sf > 1 and m > 0 and n > 0, "splitk_partial", b * sf * m * n * 4),
            (c2_chunk, "c2_chunk_a", b * sf * d_state * 4),
            (c2_chunk, "c2_chunk_b", b * sf * d_state * 4),
            (split_kv and sf > 1 and eff_q > 0 and eff_hd > 0, "splitkv_partial", b * sf * eff_q * eff_hd * 4),
            (split_kv and sf > 1 and eff_q > 0 and eff_hd > 0, "splitkv_lse", b * sf * eff_q * 4),
            (needs_gate_up_scratch and m > 0 and n > 0, "gate_up_scratch", b * m * n * 2),
            (needs_fa4_lse_scratch and eff_q > 0, "fa4_lse", b * eff_q * 4),
            (sparse_max_tasks > 0, "sparse_tile_tasks", max(1, int(sparse_max_tasks)) * 16),
            (sparse_max_tasks > 0, "sparse_indirect_args", 16),
            (sparse_x_perm_bytes > 0, "sparse_x_perm", max(16, int(sparse_x_perm_bytes))),
            (sparse_sa_perm_bytes > 0, "sparse_sa_perm", max(16, int(sparse_sa_perm_bytes))),
        )
        return tuple(OpScratchSpec(f"__scratch_{op_id}_{p}", int(op_step), int(sz), p, int(align_bytes)) for ok, p, sz in rules if ok)


def sparse_tile_max_tasks(prog: TileMonoidProgram, lm: int, ln: int) -> int:
    ind = prog.indirect_domain
    if ind is None or str(ind.mode) != "grouped_moe":
        return 0
    e_cnt = max(1, int(ind.group_count))
    tot_m = max(1, int(ind.ragged_extent.total_extent) or int(prog.m))
    max_m_tiles = min(e_cnt, tot_m) + (tot_m // max(1, int(lm)))
    n_tiles = max(1, math.ceil(max(1, int(prog.n)) / max(1, int(ln))))
    return max(1, max_m_tiles * n_tiles)

@dataclass(frozen=True)
class RaggedExtent:
    offsets_buf: str; counts_buf: str; max_extent: int; total_extent: int
    def __post_init__(self) -> None:
        if int(self.max_extent) < 0 or int(self.total_extent) < 0: raise ValueError(f"RaggedExtent extents must be >= 0, got {(self.max_extent, self.total_extent)}")

_INDIRECT_DOMAIN_MODES = frozenset(m.value for m in IndirectMode)
@dataclass(frozen=True)
class IndirectTileDomain:
    mode: str | IndirectMode; group_count: int; ragged_extent: RaggedExtent
    page_table_buf: str = ""; page_size: int = 0; gather_indices_buf: str = ""; scatter_indices_buf: str = ""; direction: str = "forward"
    def __post_init__(self) -> None:
        if self.mode not in _INDIRECT_DOMAIN_MODES or int(self.group_count) < 1 or (parse_indirect_mode(self.mode) == IndirectMode.PAGED_KV and int(self.page_size) < 1):
            raise ValueError(f"Invalid IndirectTileDomain: {self!r}")

@dataclass(frozen=True)
class DualViewPayloadMorphism:
    shared_pool_name: str = "U"; apply_k_norm: bool = True; apply_k_rope: bool = True
    norm_eps: float = 1e-6; rope_theta: float = 10000.0; rope_inverse: bool = False; rope_layout: str = "half"
    def __post_init__(self) -> None:
        if not self.shared_pool_name or float(self.norm_eps) <= 0.0 or float(self.rope_theta) <= 0.0 or self.rope_layout not in ("half", "interleaved"):
            raise ValueError(f"Invalid DualViewPayloadMorphism: {self!r}")
    storage_compression_ratio = property(lambda self: 2.0)
    rope_sign = property(lambda self: -1.0 if self.rope_inverse else 1.0)

@dataclass(frozen=True)
class TileMonoidProgram:
    name: str; kind: str; batch: int; m: int; n: int; k: int
    inputs: tuple[TensorType, ...]; fold: MonoidFoldNode; epilogue: EpilogueNode
    uniform_values: tuple[str, ...] = (); lane_values: tuple[str, ...] = ()
    async_schedule: tuple[AsyncOp, ...] = (); alias_slices: tuple[AliasSlice, ...] = ()
    sram_layouts: tuple[tuple[str, LayoutMorphism], ...] = ()
    pareto_frontier: tuple[ParetoTilePlan, ...] = (); selected_plan: ParetoTilePlan | None = None
    collective_spec: ClusterCollectiveSpec | None = None; collective_schedule: tuple[CollectiveOp, ...] = ()
    fabric_schedule: Any = None; est_exposed_comm_us: float = 0.0; arch_name: str = ""; metadata: tuple[tuple[str, Any], ...] = ()
    indirect_domain: IndirectTileDomain | None = None; dual_view_kv: DualViewPayloadMorphism | None = None
    weight_codec: Any = None; kv_codec: Any = None
    source_contract: Any = None
    monoid = property(lambda self: self.fold.monoid)
    outputs = property(lambda self: (self.epilogue.out_type,) if self.epilogue.out_type is not None else ())

# 3. Direct Lifters into TileMonoidProgram

_ATOM_BYTES = {TensorAtom.BF16: 2, TensorAtom.FP8_E4M3: 1, TensorAtom.INT8_SYM: 1, TensorAtom.INT4_SYM: 1, TensorAtom.NVFP4_E2M1: 1, TensorAtom.FP32: 4}
_ATOM_BPE = {TensorAtom.BF16: 2.0, TensorAtom.FP8_E4M3: 1.0, TensorAtom.INT8_SYM: 1.0, TensorAtom.INT4_SYM: 0.5, TensorAtom.NVFP4_E2M1: 0.5, TensorAtom.FP32: 4.0}
_CODOMAIN_TO_ATOM = {"bf16": TensorAtom.BF16, "f32": TensorAtom.FP32, "fp32": TensorAtom.FP32, "fp8": TensorAtom.FP8_E4M3, "fp8_e4m3": TensorAtom.FP8_E4M3, "i8": TensorAtom.INT8_SYM, "int8": TensorAtom.INT8_SYM, "i6": TensorAtom.INT8_SYM, "int6": TensorAtom.INT8_SYM, "i4": TensorAtom.INT4_SYM, "int4": TensorAtom.INT4_SYM, "fp4": TensorAtom.NVFP4_E2M1, "nvfp4": TensorAtom.NVFP4_E2M1}
_BINARY_POINTWISE_OPS = frozenset({"add", "sub", "mul", "swiglu", "geglu", "add_scale", "res_scale", "mul_slice"})
_NONLIN_POINTWISE_OPS = frozenset({"silu", "gelu", "swiglu", "geglu", "sigmoid", "tanh", "softcap"})
_SIMT_TILE_KINDS = frozenset({"rms_norm", "pointwise", "rope", "repr_convert", "recurrent_carry"})
_INTERNAL_LIFT_ATTR_KEYS = frozenset({"contract", "tile_program", "streaming_softmax", "streaming_softmax_splitkv", "indirect_domain", "dual_view_kv", "dual_view_morphism", "collective_spec", "weight_codec", "kv_codec", "codec_expr", "selected_plan", "solver_plan", "pareto_frontier", "ops", "epilogue_ops", "epilogue_op_kinds"})

def _row_major_layout(shape: tuple[int, ...], atom: TensorAtom) -> LayoutMorphism:
    strides, acc = [1] * len(shape), 1
    for i in range(len(shape) - 1, -1, -1): strides[i] = acc; acc *= max(1, int(shape[i]))
    return LayoutMorphism(shape, tuple(strides), _ATOM_BYTES.get(atom, 2))

def _domain_avg_bpe(dom: MixedTensorDomain) -> float:
    return 2.0 if not dom.strata else sum(max(1, int(s.col_extent)) * _ATOM_BPE.get(s.atom, 2.0) for s in dom.strata) / max(1, sum(max(1, int(s.col_extent)) for s in dom.strata))

def _stratum_pair_hw_operand(a: TensorAtom, b: TensorAtom) -> HwOperand:
    if a == TensorAtom.NVFP4_E2M1 and b == TensorAtom.NVFP4_E2M1: return HwOperand.FP4
    if a == TensorAtom.FP8_E4M3 and b == TensorAtom.FP8_E4M3: return HwOperand.FP8
    if a in (TensorAtom.INT8_SYM, TensorAtom.INT4_SYM) and b in (TensorAtom.INT8_SYM, TensorAtom.INT4_SYM): return HwOperand.I8
    return HwOperand.F32 if (a == TensorAtom.FP32 or b == TensorAtom.FP32) else HwOperand.BF16

_overwrite_monoid = lambda m, n: MonoidSpec(ALGEBRA_REGISTRY[RED_SUM_F32], "overwrite", ("out",), ((m, n),), 0, True, False)
_uniform_tensor = lambda name, shape, atom, basis="id": TensorType(name, shape, MixedTensorDomain.uniform(shape[-1], atom, basis=basis), _row_major_layout(shape, atom))

def lift_streaming_softmax_to_tile_ir(sc: StreamingSoftmaxContract, *, fp_contract: FpContract = FpContract.FMA_FUSED) -> TileMonoidProgram:
    B, Q, KV, Dk, Dv = max(1, int(sc.total_batch)), int(sc.Q_len), int(sc.KV_len), int(sc.D_k), int(sc.D_v)
    qd = sc.q_domain or MixedTensorDomain.uniform(Dk, TensorAtom.BF16)
    kd = sc.k_domain or sc.q_domain or MixedTensorDomain.uniform(Dk, TensorAtom.BF16)
    vd = sc.v_domain or MixedTensorDomain.uniform(Dv, TensorAtom.BF16)
    tQ = TensorType("Q", (B, Q, Dk), qd, LayoutMorphism((B, Q, Dk), (int(sc.batch_strides_q[-1]) if sc.batch_strides_q else Q * Dk, int(sc.stride_q_m), int(sc.stride_q_d)), _ATOM_BYTES.get(qd.primary_atom, 2)))
    tK = TensorType("K", (B, KV, Dk), kd, LayoutMorphism((B, KV, Dk), (int(sc.batch_strides_k[-1]) if sc.batch_strides_k else KV * Dk, int(sc.stride_k_l), int(sc.stride_k_d)), _ATOM_BYTES.get(kd.primary_atom, 2)))
    tV = TensorType("V", (B, KV, Dv), vd, LayoutMorphism((B, KV, Dv), (int(sc.batch_strides_v[-1]) if sc.batch_strides_v else KV * Dv, int(sc.stride_v_l), int(sc.stride_v_d)), _ATOM_BYTES.get(vd.primary_atom, 2)))
    p_atom = vd.primary_atom if (vd.is_uniform and vd.primary_atom in (TensorAtom.FP8_E4M3, TensorAtom.INT8_SYM, TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM)) else TensorAtom.BF16
    tP = _uniform_tensor("P", (B, Q, KV), p_atom)
    tO = TensorType("O", (B, Q, Dv), MixedTensorDomain.uniform(Dv, TensorAtom.BF16), LayoutMorphism((B, Q, Dv), (int(sc.batch_strides_o[-1]) if sc.batch_strides_o else Q * Dv, int(sc.stride_o_m), int(sc.stride_o_d)), 2))
    g = AffineGuard.combine(AffineGuard.bounds(KV), *([AffineGuard.causal(int(sc.causal_diag))] if sc.causal else ()), *([AffineGuard.window(int(sc.window_size))] if int(sc.window_size) > 0 else ()))
    smod = MapCoordNode("S_mod", "S_qk", ("q_idx", "k_idx"), "score_mod", (("scale", float(sc.scale)), ("softcap", float(sc.softcap)), ("causal", bool(sc.causal)), ("causal_diag", int(sc.causal_diag)), ("window_size", int(sc.window_size))), g, fp_contract)
    fold = MonoidFoldNode("kv_fold", "k_blk", KV, 64, online_softmax_monoid(Q, Dv), (ContractNode("S_qk", tQ, tK, Q, KV, Dk, fp_contract=fp_contract), smod, ContractNode("O_pv", tP, tV, Q, Dv, KV, fp_contract=fp_contract)))
    ep = EpilogueNode("norm_lse", ("acc_o", "row_max", "row_sum"), "normalize_lse", (("save_lse", bool(sc.save_lse)),), tO)
    meta: list[tuple[str, Any]] = [
        ("D_k", Dk), ("D_v", Dv), ("causal", bool(sc.causal)), ("causal_diag", int(sc.causal_diag)), ("window_size", int(sc.window_size)),
        ("softcap", float(sc.softcap)), ("scale", float(sc.scale)), ("save_lse", bool(sc.save_lse)), ("p_atom", int(p_atom)),
        ("batch_dims", tuple(int(d) for d in sc.batch_dims)), ("batch_strides_q", tuple(int(s) for s in sc.batch_strides_q)),
        ("batch_strides_k", tuple(int(s) for s in sc.batch_strides_k)), ("batch_strides_v", tuple(int(s) for s in sc.batch_strides_v)),
        ("batch_strides_o", tuple(int(s) for s in sc.batch_strides_o)), ("stride_q_m", int(sc.stride_q_m)), ("stride_q_d", int(sc.stride_q_d)),
        ("stride_k_l", int(sc.stride_k_l)), ("stride_k_d", int(sc.stride_k_d)), ("stride_v_l", int(sc.stride_v_l)), ("stride_v_d", int(sc.stride_v_d)),
        ("stride_o_m", int(sc.stride_o_m)), ("stride_o_d", int(sc.stride_o_d)), ("adjoint_scatter", bool(sc.adjoint_scatter)),
    ] + ([("index_gather", sc.index_gather)] if sc.index_gather is not None else []) + ([("schedule", sc.schedule)] if sc.schedule is not None else [])
    return TileMonoidProgram(f"attn_b{B}_q{Q}_kv{KV}_d{Dk}x{Dv}", "streaming_softmax", B, Q, Dv, KV, (tQ, tK, tV), fold, ep, metadata=tuple(meta), source_contract=sc)

def lift_contract_to_tile_ir(
    ec: TensorContract, *, fp_contract: FpContract = FpContract.FMA_FUSED, out_domain: MixedTensorDomain | None = None,
    epilogue_ops: Sequence[str] = (), act: str = "", attrs: Mapping[str, Any] | None = None,
) -> TileMonoidProgram:
    B, M, N, K = max(1, int(ec.total_batch)), int(ec.M), int(ec.N), int(ec.K)
    da = validate_library_compute_atom(ec.compute_atom)
    ad, bd, od = ec.a_domain or MixedTensorDomain.uniform(K, da), ec.b_domain or MixedTensorDomain.uniform(K, da), out_domain or MixedTensorDomain.uniform(N, TensorAtom.BF16)
    b_dims = tuple(int(d) for d in ec.batch_dims) if ec.batch_dims else (B,)
    bs_a = tuple(int(s) for s in ec.batch_strides_a) if ec.batch_strides_a else (M * K,)
    bs_b = tuple(int(s) for s in ec.batch_strides_b) if ec.batch_strides_b else (N * K,)
    bs_o = tuple(int(s) for s in ec.batch_strides_o) if ec.batch_strides_o else (M * N,)
    def _mk_t(nm: str, d0: int, d1: int, dom: MixedTensorDomain, bs: tuple[int, ...], s0: int, s1: int) -> TensorType:
        sh, st = ((*b_dims, d0, d1), (*bs, int(s0), int(s1))) if len(bs) == len(b_dims) else ((B, d0, d1), (int(bs[-1]), int(s0), int(s1)))
        return TensorType(nm, sh, dom, LayoutMorphism(sh, st, _ATOM_BYTES.get(dom.primary_atom, 2)))
    tA = _mk_t("A", M, K, ad, bs_a, ec.stride_a_m, ec.stride_a_k)
    tB = _mk_t("B", N, K, bd, bs_b, ec.stride_b_n, ec.stride_b_k)
    tO = _mk_t("O", M, N, od, bs_o, ec.stride_o_m, ec.stride_o_n)
    fold = MonoidFoldNode("k_fold", "k_blk", K, 64, sum_monoid(M, N), (ContractNode("gemm_k", tA, tB, M, N, K, fp_contract=fp_contract),))
    ad_m = dict(attrs) if attrs is not None else {}
    raw_eps: list[Any] = [*epilogue_ops, *(x for k_ in ("epilogue_ops", "epilogue_op_kinds", "ops") for x in (ad_m.get(k_, ()) if isinstance(ad_m.get(k_), (tuple, list)) else ()))]
    ep_names = tuple(dict.fromkeys(str(getattr(e, "expr_kind", e) or "").strip().lower() for e in raw_eps if str(getattr(e, "expr_kind", e) or "").strip()))
    eff_act = str(act or ad_m.get("act") or ad_m.get("act_kind") or ec.epilogue.act or "").strip().lower() or next((e for e in ep_names if e in ("silu", "gelu", "relu", "tanh")), "")
    eff_softcap = float(ec.epilogue.softcap) if float(ec.epilogue.softcap) != 0.0 else float(ad_m.get("softcap", 0.0))
    base_alpha = float(ec.scale_a) * float(ec.epilogue.scale)
    eff_alpha = base_alpha if base_alpha != 1.0 else float(ad_m.get("alpha", ad_m.get("scale", 1.0)))
    ep_params: list[tuple[str, Any]] = [("alpha", eff_alpha), ("beta", float(ec.scale_b)), ("softcap", eff_softcap), ("act", eff_act), ("sym_upper_mirror", bool(ec.sym_upper_mirror)), ("debias_scheme", str(ec.debias_scheme))]
    if bool(ad_m.get("has_bias", False)): ep_params.append(("has_bias", True))
    if ep_names: ep_params.append(("epilogue_ops", ep_names))
    if "walsh_row" in ad_m: ep_params.append(("walsh_row", int(ad_m["walsh_row"]) & 63))
    if ad_m.get("rad_sign_mask") is not None: ep_params.append(("rad_sign_mask", int(ad_m["rad_sign_mask"]) & ((1 << 64) - 1)))
    if "emit_fwht64" in ad_m: ep_params.append(("emit_fwht64", bool(ad_m["emit_fwht64"])))
    if ad_m.get("ortho_transform") is not None: ep_params.append(("ortho_transform", ad_m["ortho_transform"]))
    ep = EpilogueNode("gemm_ep", ("acc",), "linear_epilogue", tuple(ep_params), tO)
    meta_d: dict[str, Any] = {
        "sym_upper_mirror": bool(ec.sym_upper_mirror), "has_accum": bool(ec.accum_src is not None and (float(ec.scale_b) != 0.0 or ec.epilogue.accum_out)),
        "trans_a": bool(ec.trans_a), "trans_b": bool(ec.trans_b), "k_raw": int(ad.effective_k_raw), "has_perm": bool(ad.has_perm),
        "debias_scheme": str(ec.debias_scheme), "m_dims": tuple(int(d) for d in ec.m_dims), "m_strides_a": tuple(int(s) for s in ec.m_strides_a),
        "m_strides_o": tuple(int(s) for s in ec.m_strides_o), "batch_dims": b_dims, "batch_strides_a": bs_a, "batch_strides_b": bs_b,
        "batch_strides_o": bs_o, "batch_stride_a": int(bs_a[-1]), "batch_stride_b": int(bs_b[-1]), "batch_stride_o": int(bs_o[-1]),
    }
    if ec.accum_src is not None: meta_d["accum_src"] = ec.accum_src
    if bool(ad_m.get("has_bias", False)): meta_d["has_bias"] = True
    if ep_names: meta_d["epilogue_op_kinds"] = ep_names
    if "walsh_row" in ad_m: meta_d["walsh_row"] = int(ad_m["walsh_row"]) & 63
    if "transfer_mode" in ad_m and str(ad_m["transfer_mode"]).strip(): meta_d["transfer_mode"] = str(ad_m["transfer_mode"]).strip()
    if "direct_ring_publish" in ad_m: meta_d["direct_ring_publish"] = bool(ad_m["direct_ring_publish"])
    elif str(ad_m.get("publish_mode", "")).strip().upper() == "DIRECT_RING": meta_d["direct_ring_publish"] = True
    if "publish_mode" in ad_m and str(ad_m["publish_mode"]).strip(): meta_d["publish_mode"] = str(ad_m["publish_mode"]).strip()
    if "skip_fwht" in ad_m: meta_d["skip_fwht"] = bool(ad_m["skip_fwht"])
    if "act_codomain" in ad_m and str(ad_m["act_codomain"]).strip(): meta_d["act_codomain"] = str(ad_m["act_codomain"]).strip().lower()
    for mk, mv in ad_m.items():
        ks = str(mk)
        if ks not in meta_d and ks not in _INTERNAL_LIFT_ATTR_KEYS and not ks.startswith("_") and mv is not None and not (isinstance(mv, str) and not mv.strip()):
            meta_d[ks] = mv
    raw_ind, raw_dv, raw_coll = ad_m.get("indirect_domain"), ad_m.get("dual_view_kv", ad_m.get("dual_view_morphism")), ad_m.get("collective_spec")
    return TileMonoidProgram(
        f"gemm_b{B}_m{M}_n{N}_k{K}", "gemm", B, M, N, K, (tA, tB), fold, ep,
        collective_spec=raw_coll if isinstance(raw_coll, ClusterCollectiveSpec) else None, metadata=tuple(meta_d.items()),
        indirect_domain=raw_ind if isinstance(raw_ind, IndirectTileDomain) else None,
        dual_view_kv=raw_dv if isinstance(raw_dv, DualViewPayloadMorphism) else None,
        weight_codec=ad_m.get("weight_codec", ad_m.get("codec_expr")), kv_codec=ad_m.get("kv_codec"),
        source_contract=ec,
    )

def lift_recurrent_carry_to_tile_ir(batch: int, m: int, d: int, *, decay_aware: bool = True, one_minus_decay: bool = False, atom: TensorAtom = TensorAtom.BF16, block_size: int = 64, name: str = "recurrent_carry") -> TileMonoidProgram:
    B, M, D, blk = max(1, int(batch)), max(1, int(m)), max(1, int(d)), max(1, int(block_size))
    n_blk, ia = max(1, (D + blk - 1) // blk), validate_library_compute_atom(atom)
    base_in = (_uniform_tensor("H_base", (B, M, D), ia), _uniform_tensor("H_carry", (B, M, D), TensorAtom.INT8_SYM), _uniform_tensor("H_scale", (B, M, n_blk), TensorAtom.FP32), _uniform_tensor("U", (B, M, D), ia))
    inputs = (*base_in, _uniform_tensor("A", (B, M, D), ia)) if decay_aware else base_in
    params = (("decay_aware", bool(decay_aware)), ("one_minus_decay", bool(one_minus_decay)), ("block_size", blk))
    fold = MonoidFoldNode("recurrent_carry_fold", "col_blk", D, min(blk, D), _overwrite_monoid(M, D), (MapCoordNode("recurrent_carry_step", "H_base", ("row_idx", "col_idx"), "recurrent_carry", params, AffineGuard.bounds(D)),))
    return TileMonoidProgram(name or f"recurrent_carry_b{B}_m{M}_d{D}", "recurrent_carry", B, M, D, D, inputs, fold, EpilogueNode("recurrent_carry_ep", ("out",), "recurrent_carry_epilogue", params, _uniform_tensor("H_out", (B, M, D), ia)), metadata=(("op_family", "recurrent_carry"), *params, ("D_state", D)))

def lift_affine_scan_to_tile_ir(batch: int, seq_len: int, d_state: int, *, is_block_scalar_gain: bool = True, direction: str = "forward", atom: TensorAtom = TensorAtom.BF16, fp_contract: FpContract = FpContract.FMA_FUSED, name: str | None = None) -> TileMonoidProgram:
    if direction not in ("forward", "reverse"): raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    B, L, D, gm = max(1, int(batch)), max(1, int(seq_len)), max(1, int(d_state)), ("scalar" if is_block_scalar_gain else "diag")
    tA, tB, tY = _uniform_tensor("A_decay", (B, L, 1 if is_block_scalar_gain else D), TensorAtom.FP32), _uniform_tensor("B_input", (B, L, D), atom), _uniform_tensor("Y_state", (B, L, D), atom)
    fold = MonoidFoldNode("seq_scan_fold", "t_blk", L, min(64, L), affine_scan_monoid(D, is_block_scalar_gain=is_block_scalar_gain), (MapCoordNode("affine_step", "B_input", ("t_idx", "d_idx"), "affine_step", (("direction", direction), ("is_block_scalar_gain", bool(is_block_scalar_gain)), ("gain_mode", gm)), AffineGuard.bounds(L), fp_contract),))
    return TileMonoidProgram(name or f"affine_scan_b{B}_l{L}_d{D}_{gm}", "affine_scan", B, L, D, L, (tA, tB), fold, EpilogueNode("scan_readout", ("decay", "state"), "scan_readout", (("direction", direction), ("is_block_scalar_gain", bool(is_block_scalar_gain))), tY), metadata=(("D_state", D), ("is_block_scalar_gain", bool(is_block_scalar_gain)), ("scan_gain_mode", gm), ("scan_direction", direction)))

def lift_matrix_scan_to_tile_ir(batch: int, seq_len: int, d_k: int, d_v: int, *, wy_rank: int | None = None, direction: str = "forward", atom: TensorAtom = TensorAtom.BF16, fp_contract: FpContract = FpContract.FMA_FUSED, name: str | None = None) -> TileMonoidProgram:
    if direction not in ("forward", "reverse"): raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    B, L, Dk, Dv = max(1, int(batch)), max(1, int(seq_len)), max(1, int(d_k)), max(1, int(d_v))
    rk = int(wy_rank) if (wy_rank is not None and int(wy_rank) > 0) else None
    k_in, tOut = (rk or Dk), _uniform_tensor("S_out", (B, Dk, Dv), atom)
    if rk is not None:
        tW, tY, tS = _uniform_tensor("WY_W", (B, Dk, rk), atom), _uniform_tensor("WY_Y", (B, Dk, rk), atom), _uniform_tensor("S_state", (B, rk, Dv), atom)
        inputs, c_node = (tW, tS, tY), ContractNode("wy_state_contract", tW, tS, Dk, Dv, rk, fp_contract=fp_contract)
    else:
        tA, tS = _uniform_tensor("A_transition", (B, Dk, Dk), atom), _uniform_tensor("S_state", (B, Dk, Dv), atom)
        inputs, c_node = (tA, tS), ContractNode("matrix_state_contract", tA, tS, Dk, Dv, Dk, fp_contract=fp_contract)
    step = MapCoordNode("matrix_scan_step", c_node.name, ("t_idx", "dk_idx", "dv_idx"), "matrix_scan_step", (("direction", direction), ("is_block_scalar_gain", False), ("gain_mode", "matrix_wy"), ("wy_rank", rk or 0), ("transition_transpose", direction == "reverse")), AffineGuard.bounds(L), fp_contract)
    mon = matrix_scan_monoid(Dk, Dv, wy_rank=rk)
    fold = MonoidFoldNode("matrix_scan_fold", "t_blk", L, min(64, max(1, rk or L)), mon, (c_node, step))
    ep = EpilogueNode("matrix_scan_readout", mon.carrier_names, "scan_readout", (("direction", direction), ("is_block_scalar_gain", False), ("wy_rank", rk or 0), ("transition_transpose", direction == "reverse")), tOut)
    return TileMonoidProgram(name or f"matrix_scan_b{B}_l{L}_dk{Dk}_dv{Dv}_{f'wy{rk}' if rk else 'full'}", "matrix_scan", B, Dk, Dv, k_in, inputs, fold, ep, metadata=(("D_k", Dk), ("D_v", Dv), ("seq_len", L), ("wy_rank", rk or 0), ("is_block_scalar_gain", False), ("scan_gain_mode", "matrix_wy"), ("scan_direction", direction), ("transition_transpose", direction == "reverse")))

def lift_welford_to_tile_ir(batch: int, m: int, k: int, *, eps: float = 1e-5, atom: TensorAtom = TensorAtom.BF16, fp_contract: FpContract = FpContract.FMA_FUSED, name: str | None = None) -> TileMonoidProgram:
    B, M, K = max(1, int(batch)), max(1, int(m)), max(1, int(k))
    tX, tOut = _uniform_tensor("X", (B, M, K), atom), _uniform_tensor("Y_norm", (B, M, K), atom)
    fold = MonoidFoldNode("welford_k_fold", "k_blk", K, min(64, K), welford_monoid(M), (MapCoordNode("welford_chunk_stats", "X", ("row_idx", "k_idx"), "welford_stats", (("eps", float(eps)),), AffineGuard.bounds(K), fp_contract),))
    return TileMonoidProgram(name or f"welford_b{B}_m{M}_k{K}", "welford", B, M, K, K, (tX,), fold, EpilogueNode("welford_ep", ("count", "mean", "m2"), "welford_norm", (("eps", float(eps)),), tOut), metadata=(("eps", float(eps)), ("K", K)))

def lift_rms_norm_to_tile_ir(rows: int, dim: int, eps: float = 1e-6, *, gemma_offset: bool = False, in_atom: TensorAtom = TensorAtom.BF16, out_atom: TensorAtom = TensorAtom.BF16, epilogue_ops: tuple[EpilogueNode, ...] = (), name: str | None = None) -> TileMonoidProgram:
    R, D, ia, oa, eops = max(1, int(rows)), max(1, int(dim)), validate_library_compute_atom(in_atom), validate_library_compute_atom(out_atom), tuple(epilogue_ops)
    ek = tuple(e.expr_kind for e in eops)
    fold = MonoidFoldNode("rms_sum_sq_fold", "k_blk", D, min(64, D), sum_monoid(R, 1), (MapCoordNode("rms_norm_sq", "X", ("row_idx", "k_idx"), "rms_norm", (("eps", float(eps)), ("gemma_offset", bool(gemma_offset))), AffineGuard.bounds(D)),))
    ep = EpilogueNode("rms_norm_ep", ("acc", "X", "W"), "rms_norm_scale", (("eps", float(eps)), ("gemma_offset", bool(gemma_offset)), ("epilogue_ops", eops), ("epilogue_op_kinds", ek)), _uniform_tensor("Y", (1, R, D), oa))
    return TileMonoidProgram(name or f"rms_norm_r{R}_d{D}", "rms_norm", 1, R, D, D, (_uniform_tensor("X", (1, R, D), ia), _uniform_tensor("W", (D,), ia)), fold, ep, metadata=(("map_kind", "rms_norm"), ("eps", float(eps)), ("gemma_offset", bool(gemma_offset)), ("dim", D), ("epilogue_ops", eops), ("epilogue_op_kinds", ek)))

def lift_pointwise_to_tile_ir(numel: int, op_kind: str = "add", *, rows: int = 1, cols: int | None = None, in_atom: TensorAtom = TensorAtom.BF16, out_atom: TensorAtom = TensorAtom.BF16, alpha: float = 1.0, beta: float = 0.0, epilogue_ops: tuple[EpilogueNode, ...] = (), name: str | None = None) -> TileMonoidProgram:
    op, R, C = (str(op_kind).strip().lower() or "add"), max(1, int(rows)), max(1, int(cols) if cols is not None else int(numel))
    ia, oa, eops = validate_library_compute_atom(in_atom), validate_library_compute_atom(out_atom), tuple(epilogue_ops)
    tX, tOut = _uniform_tensor("X", (1, R, C), ia), _uniform_tensor("Z", (1, R, C), oa)
    inputs: tuple[TensorType, ...] = (tX, _uniform_tensor("Y", (1, R, C), ia)) if op in _BINARY_POINTWISE_OPS else (tX,)
    fold = MonoidFoldNode("pointwise_map", "elem_blk", 1, 1, _overwrite_monoid(R, C), (MapCoordNode(f"pointwise_{op}", "X", ("row_idx", "col_idx"), op, (("op_kind", op), ("alpha", float(alpha)), ("beta", float(beta))), AffineGuard.bounds(C)),))
    ep = EpilogueNode("pointwise_ep", ("out",), "pointwise_epilogue", (("op_kind", op), ("alpha", float(alpha)), ("beta", float(beta)), ("epilogue_ops", eops), ("epilogue_op_kinds", tuple(e.expr_kind for e in eops))), tOut)
    return TileMonoidProgram(name or f"pointwise_{op}_r{R}_c{C}", "pointwise", 1, R, C, 1, inputs, fold, ep, metadata=(("op_kind", op), ("numel", max(1, int(numel))), ("alpha", float(alpha)), ("beta", float(beta)), ("epilogue_ops", eops)))

def lift_rope_to_tile_ir(rows: int, num_heads: int, head_dim: int, *, inverse: bool = False, atom: TensorAtom = TensorAtom.BF16, name: str | None = None) -> TileMonoidProgram:
    R, H, D, a, sign = max(1, int(rows)), max(1, int(num_heads)), max(1, int(head_dim)), validate_library_compute_atom(atom), (-1.0 if inverse else 1.0)
    M, hd = R * H, max(1, D // 2)
    fold = MonoidFoldNode("rope_map", "pair_blk", 1, 1, _overwrite_monoid(M, D), (MapCoordNode("rope_so2", "X", ("row_head_idx", "pair_idx"), "rope", (("rows", R), ("num_heads", H), ("head_dim", D), ("inverse", bool(inverse)), ("sign", sign)), AffineGuard.bounds(D)),))
    return TileMonoidProgram(name or f"rope_{'inv_' if inverse else ''}r{R}_h{H}_d{D}", "rope", 1, M, D, 1, (_uniform_tensor("X", (1, M, D), a), _uniform_tensor("cos", (R, hd), TensorAtom.FP32), _uniform_tensor("sin", (R, hd), TensorAtom.FP32)), fold, EpilogueNode("rope_ep", ("out",), "rope_epilogue", (("inverse", bool(inverse)), ("head_dim", D)), _uniform_tensor("Y", (1, M, D), a)), metadata=(("rows", R), ("num_heads", H), ("head_dim", D), ("inverse", bool(inverse)), ("rope_sign", sign)))

def lift_repr_convert_to_tile_ir(rows: int, cols: int, *, src_basis: str = "identity", dst_basis: str = "identity", src_codomain: str = "bf16", dst_codomain: str = "bf16", src_gauge: str = "unit", dst_gauge: str = "unit", name: str | None = None) -> TileMonoidProgram:
    R, C = max(1, int(rows)), max(1, int(cols))
    sb, db, sc, dc, sg, dg = (s.strip().lower() for s in (src_basis, dst_basis, src_codomain, dst_codomain, src_gauge, dst_gauge))
    if sc not in _CODOMAIN_TO_ATOM: raise ValueError(f"Unsupported src_codomain={src_codomain!r}")
    if dc not in _CODOMAIN_TO_ATOM: raise ValueError(f"Unsupported dst_codomain={dst_codomain!r}")
    sa, da = _CODOMAIN_TO_ATOM[sc], _CODOMAIN_TO_ATOM[dc]
    meta = (("src_basis", sb), ("dst_basis", db), ("src_codomain", sc), ("dst_codomain", dc), ("src_gauge", sg), ("dst_gauge", dg), ("needs_fwht", (sb != db) and ("fwht" in sb or "fwht" in db)), ("needs_gauge", sg != dg), ("needs_quant", sa != da))
    fold = MonoidFoldNode("repr_convert_fold", "tile_blk", 1, 1, _overwrite_monoid(R, C), (MapCoordNode("repr_convert_map", "X", ("row_idx", "col_idx"), "repr_convert", meta, AffineGuard.bounds(C)),))
    return TileMonoidProgram(name or f"repr_convert_{sb}_{sc}_to_{db}_{dc}_r{R}_c{C}", "repr_convert", 1, R, C, 1, (_uniform_tensor("X", (1, R, C), sa, sb),), fold, EpilogueNode("repr_convert_ep", ("out",), "repr_convert_epilogue", (("dst_basis", db), ("dst_codomain", dc), ("dst_gauge", dg)), _uniform_tensor("Y", (1, R, C), da, db)), metadata=meta)

def lift_transfer_to_tile_ir(
    collective_kind: str,
    rows: int,
    cols: int,
    world_size: int = 1,
    *,
    in_atom: TensorAtom = TensorAtom.BF16,
    out_atom: TensorAtom | None = None,
    in_basis: str = "id",
    out_basis: str | None = None,
    wire_codec: str | None = None,
    wire_codec_expr: Any = None,
    is_linear_homomorphic: bool = True,
    collective_spec: ClusterCollectiveSpec | None = None,
    extra_meta: tuple[tuple[str, Any], ...] = (),
    name: str | None = None,
) -> TileMonoidProgram:
    R, C, ws = max(1, int(rows)), max(1, int(cols)), max(1, int(world_size))
    ck = collective_kind.strip().lower() or "all_reduce"
    is_red = ck in ("all_reduce", "reduce_scatter")
    oa, ob = (out_atom if out_atom is not None else in_atom), (out_basis if out_basis is not None else in_basis)
    prog_name = name or f"transfer_{ck}_w{ws}_r{R}_c{C}"
    meta_list: list[tuple[str, Any]] = [
        ("op_family", "transfer"),
        ("collective_kind", ck),
        ("world_size", ws),
        ("is_linear_homomorphic", bool(is_linear_homomorphic)),
    ]
    if wire_codec is not None:
        meta_list.append(("wire_codec", str(wire_codec)))
    if wire_codec_expr is not None:
        meta_list.append(("wire_codec_expr", wire_codec_expr))
    if extra_meta:
        meta_list.extend(extra_meta)
    meta = tuple(meta_list)
    mon = sum_monoid(R, C) if is_red else _overwrite_monoid(R, C)
    k_red = ws if is_red else 1
    fold = MonoidFoldNode(f"{prog_name}_fold", "rank_blk", k_red, 1, mon, (MapCoordNode(f"{prog_name}_map", "X", ("row_idx", "col_idx"), "transfer", meta, AffineGuard.bounds(C)),))
    ep = EpilogueNode(f"{prog_name}_ep", ("acc",) if is_red else ("out",), "transfer_epilogue", meta, _uniform_tensor("Y", (1, R, C), oa, ob))
    return TileMonoidProgram(prog_name, "transfer", 1, R, C, k_red, (_uniform_tensor("X", (1, R, C), in_atom, in_basis),), fold, ep, collective_spec=collective_spec, metadata=meta)

def lift_paged_attention_to_tile_ir(
    batch: int, num_q_heads: int, num_kv_heads: int, head_dim: int, max_seq_len: int, page_size: int = 16, *,
    causal: bool = True, softcap: float = 0.0, q_len: int = 1, window_size: int = 0, save_lse: bool = False,
    scale: float | None = None, atom: TensorAtom = TensorAtom.BF16, kv_atom: TensorAtom | None = None,
    fp_contract: FpContract = FpContract.FMA_FUSED, offsets_buf: str = "kv_cu_seqlens",
    counts_buf: str = "kv_seq_lens", page_table_buf: str = "block_tables", name: str | None = None,
) -> TileMonoidProgram:
    B, Hq, Hkv, D, S, P, Q = max(1, int(batch)), max(1, int(num_q_heads)), max(1, int(num_kv_heads)), max(1, int(head_dim)), max(1, int(max_seq_len)), max(1, int(page_size)), max(1, int(q_len))
    tb, kva, sc = B * Hq, (kv_atom if kv_atom is not None else atom), (float(scale) if scale is not None else 1.0 / math.sqrt(float(D)))
    pa = kva if kva in (TensorAtom.FP8_E4M3, TensorAtom.INT8_SYM, TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM) else TensorAtom.BF16
    tQ, tK, tV, tP, tO = _uniform_tensor("Q", (tb, Q, D), atom), _uniform_tensor("K_paged", (tb, S, D), kva), _uniform_tensor("V_paged", (tb, S, D), kva), _uniform_tensor("P", (tb, Q, S), pa), _uniform_tensor("O", (tb, Q, D), TensorAtom.BF16)
    cd = (S - Q + 1) if Q < S else 1
    g = AffineGuard.combine(AffineGuard.bounds(S), *([AffineGuard.causal(cd)] if causal else ()), *([AffineGuard.window(int(window_size))] if int(window_size) > 0 else ()))
    smod = MapCoordNode("S_mod_paged", "S_qk_paged", ("q_idx", "kv_page_idx", "page_off"), "score_mod", (("scale", sc), ("softcap", float(softcap)), ("causal", bool(causal)), ("causal_diag", int(cd)), ("window_size", int(window_size)), ("page_size", P)), g, fp_contract)
    fold = MonoidFoldNode("paged_kv_fold", "kv_page_blk", S, max(P, 64), online_softmax_monoid(Q, D), (ContractNode("S_qk_paged", tQ, tK, Q, S, D, fp_contract=fp_contract), smod, ContractNode("O_pv_paged", tP, tV, Q, D, S, fp_contract=fp_contract)))
    ep = EpilogueNode("paged_norm_lse", ("acc_o", "row_max", "row_sum"), "normalize_lse", (("save_lse", bool(save_lse)), ("paged_kv", True), ("page_size", P)), tO)
    ind = IndirectTileDomain("paged_kv", B, RaggedExtent(offsets_buf, counts_buf, S, B * S), page_table_buf, P, page_table_buf, "", "forward")
    meta = (("batch_seqs", B), ("num_q_heads", Hq), ("num_kv_heads", Hkv), ("gqa_ratio", max(1, Hq // Hkv)), ("D_k", D), ("D_v", D), ("max_seq_len", S), ("page_size", P), ("max_pages_per_seq", math.ceil(S / P)), ("causal", bool(causal)), ("window_size", int(window_size)), ("softcap", float(softcap)), ("save_lse", bool(save_lse)), ("p_atom", int(pa)))
    return TileMonoidProgram(name or f"paged_attn_b{B}_hq{Hq}_hkv{Hkv}_d{D}_s{S}_p{P}", "paged_attention", tb, Q, D, S, (tQ, tK, tV), fold, ep, metadata=meta, indirect_domain=ind)

# 4. IR -> IR Elaboration Passes (Strata, Split-Reduce, Affine, Swizzle, Tokens)

def _cu_supports_hw_oob_zero(cu: ComputeUnitArch) -> bool: return bool(cu.supports_hw_oob_zero)

def pass_elaborate_multi_stratum_domains(prog: TileMonoidProgram, node: NodeArch) -> TileMonoidProgram:
    cu, nb = node.primary_cu, []
    for item in prog.fold.body:
        if not isinstance(item, ContractNode): nb.append(item); continue
        ls_s = sorted((s for s in (item.lhs.domain.strata or (StratumSpec(0, item.k, TensorAtom.BF16),)) if int(s.col_extent) > 0), key=lambda s: (int(s.col_start), int(s.col_extent)))
        rs_s = sorted((s for s in (item.rhs.domain.strata or (StratumSpec(0, item.k, TensorAtom.BF16),)) if int(s.col_extent) > 0), key=lambda s: (int(s.col_start), int(s.col_extent)))
        max_k = max(int(item.k), max((int(s.col_start) + int(s.col_extent) for s in ls_s), default=0), max((int(s.col_start) + int(s.col_extent) for s in rs_s), default=0))
        if len(ls_s) == 1 and int(ls_s[0].col_start) == 0 and int(ls_s[0].col_extent) != max_k and max_k > 0: ls_s = [replace(ls_s[0], col_extent=max_k)]
        if len(rs_s) == 1 and int(rs_s[0].col_start) == 0 and int(rs_s[0].col_extent) != max_k and max_k > 0: rs_s = [replace(rs_s[0], col_extent=max_k)]
        ops, i, j = [], 0, 0
        while i < len(ls_s) and j < len(rs_s):
            ls, rs = ls_s[i], rs_s[j]
            l_lo, l_hi, r_lo, r_hi = int(ls.col_start), int(ls.col_start) + int(ls.col_extent), int(rs.col_start), int(rs.col_start) + int(rs.col_extent)
            if (ov_hi := min(l_hi, r_hi)) > (ov_lo := max(l_lo, r_lo)):
                validate_library_compute_atom(ls.atom); validate_library_compute_atom(rs.atom)
                hw_op = _stratum_pair_hw_operand(ls.atom, rs.atom)
                ops.append(StratumMmaOp(len(ops), ov_lo, ov_hi - ov_lo, ls.atom, rs.atom, hw_op, cu.mma_for(hw_op), int(rs.scale_group or ls.scale_group), ls.basis if ls.basis != "id" else rs.basis))
            if l_hi <= r_hi: i += 1
            if r_hi <= l_hi: j += 1
        nb.append(replace(item, stratum_ops=tuple(ops)))
    return replace(prog, fold=replace(prog.fold, body=tuple(nb)), arch_name=node.sku_id)

def _solve_monoid_split_factor(prog: TileMonoidProgram, node: NodeArch, bm: int, bn: int, bk: int) -> int:
    mon, meta = prog.monoid, dict(prog.metadata)
    if not mon.is_associative or meta.get("sym_upper_mirror", False) or meta.get("save_lse", False): return 1
    ncus, tgt = max(1, int(node.total_cus)), max(1, int(node.total_cus)) * max(1, min(2, int(node.primary_cu.max_resident_tgs_per_cu)))
    dlen, mchk = prog.fold.domain_extent, max(256, bk * 4)
    if mon.combine_kind == "online_softmax" and mon.requires_rescaling:
        btgs = prog.batch * math.ceil(prog.m / max(1, bm))
        if int(meta.get("window_size", 0)) > 0: dlen = min(dlen, int(meta["window_size"]))
    elif mon.alg_class == ALG_C0_COMM and mon.combine_kind == "sum": btgs = prog.batch * math.ceil(prog.m / max(1, bm)) * math.ceil(prog.n / max(1, bn))
    elif mon.alg_class in (ALG_C1_LIFTED, ALG_C2_INTERVAL): btgs = prog.batch * math.ceil(prog.m / max(1, bm))
    else: return 1
    max_s = min(16, max(1, dlen // mchk))
    if btgs >= tgt or max_s <= 1: return 1
    des, best, cand = math.ceil(tgt / max(1, btgs)), 1, 2
    while cand <= max_s and cand <= des * 2:
        if (dlen // cand) >= mchk and (btgs * cand) <= ncus * 4: best = cand
        cand *= 2
    return best

@dataclass(frozen=True)
class SplitReductionPlan:
    original_prog: TileMonoidProgram; splits: int; axis: str; partition_ranges: tuple[tuple[int, int], ...]
    stage1_partial_prog: TileMonoidProgram; stage2_combine_prog: TileMonoidProgram; monoid: MonoidSpec; is_ordered_interval: bool = False

def pass_split_reduction_axis(prog: TileMonoidProgram, splits: int, *, axis: str | None = None) -> SplitReductionPlan:
    ns, mon = int(splits), prog.monoid
    if ns < 1 or not mon.is_associative: raise ValueError(f"Cannot split monoid {mon.combine_kind!r} with splits={splits}")
    ax, dext = str(axis or prog.fold.axis), max(0, int(prog.fold.domain_extent))
    chk = max(1, math.ceil(dext / ns)) if dext > 0 else 0
    rngs = tuple((min(s * chk, dext), min((s + 1) * chk, dext)) for s in range(ns))
    B, M, N, mk, is_ord, om = int(prog.batch), int(prog.m), int(prog.n), mon.combine_kind, bool(mon.requires_contiguous_intervals), dict(prog.metadata)
    fp32 = lambda nm, sh: _uniform_tensor(nm, sh, TensorAtom.FP32)
    if mk == "sum": s2_in, s1_out = (t := fp32("PARTIAL", (B, ns, M, N)),), t
    elif mk == "online_softmax": s1_out = fp32("PARTIAL_O", (B, ns, M, int(om.get("D_v", N)))); s2_in = (s1_out, fp32("PARTIAL_LSE", (B, ns, M)))
    elif mk == "online_lse": s1_out = fp32("PARTIAL_LSE", (B, ns, M)); s2_in = (s1_out,)
    elif mk == "welford": sh = (B, ns, M); s1_out = fp32("PARTIAL_MEAN", sh); s2_in = (fp32("PARTIAL_COUNT", sh), s1_out, fp32("PARTIAL_M2", sh))
    elif mk == "affine_scan": ds = int(om.get("D_state", N)); s1_out = fp32("PARTIAL_B", (B, ns, ds)); s2_in = (fp32("PARTIAL_A", (B, ns, 1 if mon.is_block_scalar_gain else ds)), s1_out)
    else: s1_out = fp32("PARTIAL_CARRIER", (B, ns, M, max(1, N))); s2_in = (s1_out,)
    sh_m = {"split_factor": ns, "split_axis": ax, "split_chunk": chk, "split_domain_extent": dext, "split_partition_ranges": rngs, "is_ordered_interval": is_ord}
    s1_m = {**om, **sh_m, "split_stage": 1, "deferred_epilogue": True}
    for kd in ("has_bias", "has_accum", "act", "activation", "act_kind", "epilogue", "epilogue_ops", "epilogue_op_kinds", "direct_ring_publish", "publish_mode", "publish") + (("softcap", "alpha", "scale") if mk == "sum" else ()):
        s1_m.pop(kd, None)
    clr = dict(uniform_values=(), lane_values=(), async_schedule=(), alias_slices=(), sram_layouts=(), pareto_frontier=(), selected_plan=None)
    s1 = replace(prog, name=f"{prog.name}_split{ns}_stage1", fold=replace(prog.fold, name=f"{prog.fold.name}_split{ns}_s1", axis=ax, split_factor=ns, requires_combine=True), epilogue=EpilogueNode(f"{prog.epilogue.name}_partial_carrier", mon.carrier_names, "store_partial_carrier", (("splits", ns), ("deferred_epilogue", True), ("original_epilogue_kind", prog.epilogue.expr_kind)), s1_out), metadata=tuple(s1_m.items()), **clr)
    s2 = replace(prog, name=f"{prog.name}_split{ns}_stage2", k=ns, inputs=s2_in, fold=MonoidFoldNode(f"{prog.fold.name}_split{ns}_combine", "split_idx", ns, ns, mon, (), 1, (), False), epilogue=prog.epilogue, metadata=tuple({**om, **sh_m, "split_stage": 2}.items()), indirect_domain=None, dual_view_kv=None, weight_codec=None, kv_codec=None, **clr)
    return SplitReductionPlan(prog, ns, ax, rngs, s1, s2, mon, is_ord)

def pass_split_affine_domains(prog: TileMonoidProgram, node: NodeArch) -> TileMonoidProgram:
    hw_oob, tsz = _cu_supports_hw_oob_zero(node.primary_cu), (prog.selected_plan.bk if prog.selected_plan else max(1, prog.fold.tile_size))
    gs = [it.guard for it in prog.fold.body if isinstance(it, MapCoordNode)]
    comb = AffineGuard.combine(*gs) if gs else AffineGuard.bounds(prog.fold.domain_extent)
    q_hi, only_b, runs = min(prog.m, prog.selected_plan.bm if prog.selected_plan else 64), (comb.kind == "bounds") and (prog.indirect_domain is None), []
    for t in range(max(1, math.ceil(prog.fold.domain_extent / tsz))):
        reg = comb.evaluate_tile(0, q_hi, t * tsz, (t + 1) * tsz)
        msk = (reg == TileRegion.BOUNDARY) and not (only_b and hw_oob)
        if runs and runs[-1].region == reg and runs[-1].needs_mask == msk: runs[-1] = replace(runs[-1], tile_end=t + 1)
        else: runs.append(DomainPartition(reg, t, t + 1, msk, hw_oob and (reg == TileRegion.BOUNDARY)))
    return replace(prog, fold=replace(prog.fold, domain_partitions=tuple(runs)))

def solve_zero_conflict_swizzle(row_bytes: int, sram_banks: int, bank_width_bytes: int, access_bytes: int = 16) -> tuple[int, int, int, int]:
    base = max(2, int(round(math.log2(max(4, access_bytes)))))
    shift = max(base + 1, int(round(math.log2(max(access_bytes * 2, row_bytes)))))
    max_b = min(3, max(0, int(round(math.log2(max(1, sram_banks * bank_width_bytes)))) - base))
    nr, epr = min(8, max(2, (sram_banks * bank_width_bytes) // max(access_bytes, 1))), max(1, row_bytes // 2)
    coords, best = [(r, 0) for r in range(nr)], (0, base, shift, nr)
    for bits in range(max_b + 1):
        deg = LayoutMorphism((nr, epr), (epr, 1), 2, bits, base, shift).bank_conflict_degree(sram_banks, bank_width_bytes, coords)
        if deg < best[3]: best = (bits, base, shift, deg)
        if deg == 1: return best
    return best

def pass_solve_sram_swizzle(prog: TileMonoidProgram, node: NodeArch) -> TileMonoidProgram:
    cu, p, meta = node.primary_cu, prog.selected_plan, dict(prog.metadata)
    bm, bn, bk = (p.bm, p.bn, p.bk) if p else (64, 64, 64)
    dk_m, dv_m = int(meta.get("D_k", bk)), int(meta.get("D_v", bn))
    is_attn = prog.monoid.requires_rescaling and prog.monoid.combine_kind == "online_softmax"
    cnodes, existing, out = [n for n in prog.fold.body if isinstance(n, ContractNode)], dict(prog.sram_layouts), []
    for idx, inp in enumerate(prog.inputs):
        bpe = max(1, int(math.ceil(_domain_avg_bpe(inp.domain))))
        if is_attn: rows, cols = (bm, int(inp.shape[-1]) if inp.shape else dk_m) if idx == 0 else (bk, int(inp.shape[-1]) if inp.shape else (dk_m if idx == 1 else dv_m))
        elif cnodes:
            c0 = cnodes[0]
            if inp == c0.lhs or (idx == 0 and inp != c0.rhs): rows, cols = bm, bk
            elif inp == c0.rhs or idx == 1: rows, cols = bn, bk
            else: rows, cols = (min(bm, max(1, int(inp.shape[-2]))) if len(inp.shape) >= 2 else 1), (min(bk, max(1, int(inp.shape[-1]))) if inp.shape else bk)
        else:
            rows, cols = ((min(bm, max(1, int(inp.shape[-2]))), min(bk, max(1, int(inp.shape[-1])))) if len(inp.shape) >= 2 else ((1, min(bk, max(1, int(inp.shape[0])))) if len(inp.shape) == 1 else (bm, bk)))
        bits, base, shift = (int(p.swizzle_bits), int(p.swizzle_base), int(p.swizzle_shift)) if p is not None else solve_zero_conflict_swizzle(max(32, cols * bpe), cu.sram_banks, cu.sram_bank_width_bytes, 16)[:3]
        skey = f"s_{inp.name}"; prev_lm = existing.get(skey)
        out.append((skey, LayoutMorphism((rows, cols), (cols, 1), bpe, bits, base, shift, int(prev_lm.offset_bytes) if prev_lm is not None else 0)))
    return replace(prog, sram_layouts=tuple(out))

def pass_elaborate_uniformity_and_lifetimes(prog: TileMonoidProgram, node: NodeArch) -> TileMonoidProgram:
    cu, hw_oob, p = node.primary_cu, _cu_supports_hw_oob_zero(node.primary_cu), prog.selected_plan
    st, bm, bn, bk = (p.stages, p.bm, p.bn, p.bk) if p else (2, 64, 64, 64)
    u_v = ["batch_idx", "tile_m_idx", "tile_n_idx", "split_idx", "k_tile_iter", "phase_bit"]
    l_v = list(prog.fold.monoid.carrier_names) + [it.name for it in prog.fold.body] + [prog.epilogue.name]
    if (ind := prog.indirect_domain) is not None:
        u_v.extend(["group_idx", ind.ragged_extent.offsets_buf, ind.ragged_extent.counts_buf] + ([ind.page_table_buf] if ind.page_table_buf else []))
        l_v.extend(b for b in (ind.gather_indices_buf, ind.scatter_indices_buf) if b and b != ind.page_table_buf)
    bs = max(1024, (bm + bn) * bk)
    toks = [TileStageToken(f"tok_stage{s}_p0", s, 0, f"sram_ring_{s}", s * bs, bs) for s in range(st)]
    a_ops = [AsyncOp("async_load", t, uses_hw_oob_zero=hw_oob) for t in toks] + [AsyncOp("await_token", t, uses_hw_oob_zero=hw_oob) for t in toks]
    verify_linear_tokens(a_ops)
    mon = prog.monoid
    if mon.requires_rescaling and mon.combine_kind == "online_softmax":
        sb = max(256, (bm * bk * 4) // max(1, cu.warp_size))
        al = [AliasSlice("reg", "acc_s_f32", 0, sb, 0, 2), AliasSlice("reg", "rP_packed", 0, sb // 2, 2, 4), AliasSlice("reg", "acc_o_f32", sb, sb * 2, 0, 5)]
        if p and p.q_in_regs:
            qb = bm * int(dict(prog.metadata).get("D_k", 128)) * 2
            al.extend([AliasSlice("sram", "sQ_prologue", 0, qb, 0, 1), AliasSlice("sram", "sK_ring0", 0, qb, 1, 5)])
    elif mon.alg_class == ALG_C2_INTERVAL:
        sb = max(256, (bm * max(4, mon.aux_bytes_per_row) + bm * bn * 4) // max(1, cu.warp_size))
        al = [AliasSlice("reg", "scan_carrier_f32", 0, sb, 0, 3), AliasSlice("reg", "scan_readout", 0, max(128, sb // 2), 3, 4)]
    elif mon.alg_class == ALG_C1_LIFTED:
        ab = max(256, bm * max(8, mon.aux_bytes_per_row))
        al = [AliasSlice("reg", f"{mon.combine_kind}_stats_f32", 0, ab, 0, 3), AliasSlice("reg", "epilogue_out", 0, max(128, ab // 2), 3, 4)]
    else:
        ab = max(256, (bm * bn * 4) // max(1, cu.warp_size * (p.num_subgroups if p else 4)))
        al = [AliasSlice("reg", "acc_f32", 0, ab, 0, 3), AliasSlice("reg", "epilogue_out", 0, ab // 2, 3, 4)]
    verify_disjoint_aliases(al)
    return replace(prog, uniform_values=tuple(u_v), lane_values=tuple(l_v), async_schedule=tuple(a_ops), alias_slices=tuple(al))

# 5. Reflective Multi-ISA Pareto Tile Plan Selector

_CODOMAIN_TO_HW_OPERAND = {"fp4": HwOperand.FP4, "fp8": HwOperand.FP8, "i8": HwOperand.I8, "bf16": HwOperand.BF16, "f32": HwOperand.F32}
_INT_CODEC_ATOMS = frozenset({"INT8", "INT6", "INT4", "LUT_I8", "LATTICE_E8_I8", "LATTICE_D4_I8", "MEALY_RANS_I8", "RANS_I8", "MIXED_RADIX_I8"})
_HW_I4_CAP_CACHE: dict[tuple[str, str, int], bool] = {}

from .codec_algebra import RadixSpec as MixedRadixSpec

@dataclass(frozen=True)
class CodecStratumProfile:
    k_start: int; k_len: int; codec: Any; exec_codomain: str
    is_direct_hw_i8: bool = False; is_direct_hw_i4: bool = False
    mixed_radix_spec: MixedRadixSpec | None = None; fast_unpack_kind: str | None = None
    is_hadamard: bool = False; stratum_name: str = ""

@dataclass(frozen=True)
class CodecPhysicalProfile:
    bpe_bytes: float; lut_sram_bytes: int; dec_ops: float; exec_codomain: str
    macs_per_hw_op: float = 1.0; active_fraction: float = 1.0; acc_guard_k: int = 0
    is_direct_hw_i8: bool = False; is_direct_hw_i4: bool = False; k_hi: int = 0
    mixed_radix_spec: MixedRadixSpec | None = None; strata_specs: tuple[CodecStratumProfile, ...] = ()
    fast_unpack_kind: str | None = None; bulk_codec: Any = None
    bulk_macs_per_hw_op: float = 1.0; bulk_active_fraction: float = 1.0
    codebook_space_s: int = 0; codebook_group_dim: int = 1

def _node_has_hw_i4_fullk(node: NodeArch) -> bool:
    if not is_apple_gpu_node(node): return False
    ck = (str(node.sku_id), str(node.backend), int(node.total_cus))
    if (hit := _HW_I4_CAP_CACHE.get(ck)) is not None: return hit
    from .hardware_model import air_capability_for_node
    try: cap = air_capability_for_node(node); ok = cap.abi_version >= 2 and bool(cap.features.get("nax_i8_i4_hw_fullk", False))
    except ValueError: ok = False
    _HW_I4_CAP_CACHE[ck] = ok; return ok

def _micro_is_i8_decodable(micro: Any) -> bool:
    from .codec_micro_ir import CombineStrataOp, DequantAtomOp, DiagonalGaugeOp, OrthoTransformOp
    deqs = [op for op in micro.ops if isinstance(op, DequantAtomOp)]
    if not deqs: return False
    if any(isinstance(op, OrthoTransformOp) for op in micro.ops): return False
    if any(isinstance(op, DiagonalGaugeOp) and not op.folded_into_norm for op in micro.ops): return False
    if any(isinstance(op, CombineStrataOp) and op.op == "fma" for op in micro.ops): return False
    return all((op.output_codomain == "i8") or (op.atom_kind.upper() in (_INT_CODEC_ATOMS | {"NVFP4", "LUT16", "ZERO"})) for op in deqs)

def project_codec_physical_profile(
    codec: Any, node: NodeArch, *, skip_fwht: bool = False,
    act_atom: TensorAtom | None = None, act_strata: Sequence[StratumSpec] = (), k_dim: int = 0,
) -> CodecPhysicalProfile:
    from .codec_algebra import (
        IDENTITY_BASIS, AtomKind, BlockSplitSum, BlockStratum, CodecAtom, DiagonalGauge,
        MixedRadixPack, OrthoKind, OrthoWrap, StreamLutCode,
        codec_roofline_factors, resolve_k_axis_block_split_strata,
    )
    from .codec_micro_ir import CombineStrataOp, DequantAtomOp, DiagonalGaugeOp, LoadBitsOp, OrthoTransformOp, ScaleApplyOp, lower_codec_expr
    _FAST_MAP = {AtomKind.INT4: "int4", AtomKind.INT6: "int6", AtomKind.INT8: "int8", AtomKind.FP4_E2M1: "nvfp4", AtomKind.LUT4_16: "lut4_i8", AtomKind.STREAM_LUT_I8: "lut2_i8"}
    def _unwrap(ex: Any) -> Any:
        cur = ex
        while (isinstance(cur, DiagonalGauge) and cur.folded_into_norm) or (isinstance(cur, OrthoWrap) and (skip_fwht or cur.basis == IDENTITY_BASIS or cur.basis.kind == OrthoKind.NONE)):
            cur = cur.inner
        return cur
    def _extract_mr(ex: Any) -> MixedRadixSpec | None:
        cur = _unwrap(ex)
        return cur.radix_spec if (isinstance(cur, MixedRadixPack) and cur.carry_free_mma) else None
    def _fast_kind(ex: Any) -> str | None:
        cur = _unwrap(ex)
        if isinstance(cur, CodecAtom): return _FAST_MAP.get(cur.kind)
        if isinstance(cur, StreamLutCode) and cur.codebook_codomain == "int8" and int(cur.stages) == 1 and int(cur.group_dim) == 1 and cur.lattice_coset is None and cur.entropy_wrap is None:
            return "lut2_i8" if int(cur.bits_per_index) == 2 else ("lut4_i8" if int(cur.bits_per_index) == 4 else None)
        return None

    micro = lower_codec_expr(codec, direction="decode", skip_fwht=bool(skip_fwht))
    bpw = float(codec.effective_bits_per_weight()) if callable(getattr(codec, "effective_bits_per_weight", None)) else float(micro.effective_bpe)
    lut_b = sum(int(sp.block_bytes) for sp in micro.inputs if sp.role in ("lut", "codebook", "rans_lut"))
    macs_op, act_frac, guard_k = codec_roofline_factors(codec)
    dec_ops, deq_ops = 0.0, []
    for op in micro.ops:
        if isinstance(op, OrthoTransformOp): dec_ops += 6.0
        elif isinstance(op, DequantAtomOp) and op.atom_kind.upper() != "ZERO": dec_ops += 2.0; deq_ops.append(op)
        elif isinstance(op, ScaleApplyOp) and (op.scale_fmt != "none" or (op.row_scale_buf is not None and op.global_scale_mode != "row_f32")): dec_ops += 1.0
        elif isinstance(op, CombineStrataOp) or (isinstance(op, DiagonalGaugeOp) and not op.folded_into_norm): dec_ops += 1.0
        elif isinstance(op, LoadBitsOp) and op.bitwidth not in (0, 8, 16, 32): dec_ops += 0.5

    core, k_hi, mr_spec, fast_kind = _unwrap(codec), 0, None, None
    is_dir_i8, is_dir_i4, can_i8 = False, False, False
    bulk_codec: Any = codec
    strata_list: list[CodecStratumProfile] = []
    if isinstance(core, BlockSplitSum):
        ks_res = resolve_k_axis_block_split_strata(codec, int(k_dim))
        raw_st: list[tuple[int, int, Any]] = list(ks_res) if ks_res is not None else []
        if not raw_st:
            pos = 0
            for s in core.strata:
                if int(s.width) > 0: raw_st.append((pos, int(s.width), s.codec)); pos += int(s.width)
        for si, (k0, kl, sc) in enumerate(raw_st):
            sc_u = _unwrap(sc)
            sc_had = any(b.is_hadamard for b in sc.unwrap_transforms().ortho_bases) if callable(getattr(sc, "unwrap_transforms", None)) else False
            s_nm = core.strata[si].name if si < len(core.strata) else f"s{si}"
            if isinstance(sc_u, CodecAtom) and sc_u.kind in (AtomKind.BF16, AtomKind.FP32):
                strata_list.append(CodecStratumProfile(k0, kl, sc, "f32" if sc_u.kind is AtomKind.FP32 else "bf16", is_hadamard=sc_had, stratum_name=s_nm))
            elif isinstance(sc_u, CodecAtom) and sc_u.kind is AtomKind.FP4_E2M1:
                strata_list.append(CodecStratumProfile(k0, kl, sc, "fp4" if node.mma_tflops(HwOperand.FP4) > 0.0 else "bf16", is_hadamard=sc_had, stratum_name=s_nm))
            elif isinstance(sc_u, CodecAtom) and sc_u.kind is AtomKind.FP8_E4M3:
                strata_list.append(CodecStratumProfile(k0, kl, sc, "fp8" if node.mma_tflops(HwOperand.FP8) > 0.0 else "bf16", is_hadamard=sc_had, stratum_name=s_nm))
            else:
                sm = lower_codec_expr(sc, direction="decode", skip_fwht=bool(skip_fwht))
                s_mr, s_fk = _extract_mr(sc), _fast_kind(sc)
                s_i8 = _micro_is_i8_decodable(sm)
                s_di8 = (s_fk == "int8") or (s_mr is not None)
                s_di4 = (s_fk == "int4") and _node_has_hw_i4_fullk(node)
                strata_list.append(CodecStratumProfile(k0, kl, sc, "i8" if s_i8 else "bf16", s_di8, s_di4, s_mr, s_fk if s_mr is None else None, is_hadamard=sc_had, stratum_name=s_nm))
        hi_idx = 0
        while hi_idx < len(strata_list) and strata_list[hi_idx].exec_codomain == "bf16": hi_idx += 1
        k_hi_cand = sum(s.k_len for s in strata_list[:hi_idx])
        lo_st = strata_list[hi_idx:]
        k_lo_cand = sum(s.k_len for s in lo_st)
        if lo_st and all(s.exec_codomain == "i8" for s in lo_st) and (k_hi_cand == 0 or (k_hi_cand % 16) == 0) and (k_lo_cand % 64) == 0:
            can_i8, k_hi = True, k_hi_cand
            if len(lo_st) == 1:
                bs = lo_st[0]; mr_spec, fast_kind, is_dir_i8, is_dir_i4, bulk_codec = bs.mixed_radix_spec, bs.fast_unpack_kind, bs.is_direct_hw_i8, bs.is_direct_hw_i4, bs.codec
            else:
                bulk_codec = BlockSplitSum(tuple(BlockStratum(f"lo{i}", s.k_len, s.codec) for i, s in enumerate(lo_st)), k_total=k_lo_cand)
    else:
        mr_spec = _extract_mr(codec)
        fast_kind = _fast_kind(codec) if mr_spec is None else None
        can_i8 = _micro_is_i8_decodable(micro) and (int(k_dim) <= 0 or (int(k_dim) % 64) == 0)
        is_dir_i8 = mr_spec is not None
        is_dir_i4 = (fast_kind == "int4") and _node_has_hw_i4_fullk(node)
        if int(k_dim) > 0:
            c_had = any(b.is_hadamard for b in codec.unwrap_transforms().ortho_bases) if callable(getattr(codec, "unwrap_transforms", None)) else False
            strata_list.append(CodecStratumProfile(0, int(k_dim), codec, "i8" if can_i8 else "bf16", is_dir_i8, is_dir_i4, mr_spec, fast_kind, is_hadamard=c_had, stratum_name="main"))

    bulk_m, bulk_af, _ = codec_roofline_factors(bulk_codec)
    cb_s, cb_g = 0, 1
    if isinstance(core, StreamLutCode) and int(core.group_dim) > 1:
        cb_s, cb_g = int(core.lut_entries), int(core.group_dim)
    else:
        from .codec_algebra import ResidualCode, SubspaceSplitSum
        if isinstance(core, SubspaceSplitSum) and int(core.rank_r) > 0:
            cb_s, cb_g = int(core.rank_r), 1
        elif isinstance(core, ResidualCode) and int(core.rank_r) > 0:
            cb_s, cb_g = int(core.rank_r), 1
    bf16_tf = node.mma_tflops(HwOperand.BF16)
    has_nvfp4 = any(o.atom_kind.upper() == "NVFP4" for o in deq_ops)
    act_is_i8 = (act_atom is None) or (act_atom is TensorAtom.INT8_SYM) or (k_hi > 0 and any(s.atom is TensorAtom.INT8_SYM for s in act_strata))
    if deq_ops and has_nvfp4 and node.mma_tflops(HwOperand.FP4) >= max(1e-9, bf16_tf): cd = "fp4"
    elif deq_ops and all(o.atom_kind.upper() == "MXFP8" for o in deq_ops) and node.mma_tflops(HwOperand.FP8) >= max(1e-9, bf16_tf): cd = "fp8"
    elif deq_ops and can_i8 and act_is_i8 and node.mma_tflops(HwOperand.I8) >= max(1e-9, bf16_tf):
        cd = "i8"
        if is_dir_i8 or is_dir_i4: dec_ops = 0.0
    else: cd = "bf16" if (bf16_tf > 0.0 or node.mma_tflops(HwOperand.F16) > 0.0) else "f32"
    return CodecPhysicalProfile(
        max(0.0, bpw / 8.0), lut_b, dec_ops, cd, macs_op, act_frac, guard_k,
        is_dir_i8, is_dir_i4, k_hi if cd == "i8" else 0, mr_spec if cd in ("i8", "fp4") else None,
        tuple(strata_list), fast_kind if cd == "i8" else None, bulk_codec, bulk_m, bulk_af,
        cb_s, cb_g,
    )

_codec_physical_profile = project_codec_physical_profile

def _extract_mixed_stratum_dims(prog: TileMonoidProgram) -> tuple[int, int, int] | None:
    from .codec_algebra import AtomKind, BlockSplitSum, CodecAtom, DiagonalGauge, MixedRadixPack, StreamLutCode
    if prog.weight_codec is not None:
        wc = prog.weight_codec
        while isinstance(wc, DiagonalGauge) and wc.folded_into_norm: wc = wc.inner
        if not isinstance(wc, BlockSplitSum): return None
        st = [s for s in wc.strata if int(s.width) > 0]; tw = sum(int(s.width) for s in st)
        if len(st) < 2 or tw <= 0: return None
        w_bf, w_q, qb = 0, 0, 8
        for s in st:
            leaf = s.codec.unwrap_transforms().core
            if isinstance(leaf, CodecAtom) and leaf.kind in (AtomKind.BF16, AtomKind.FP32): w_bf += int(s.width)
            elif isinstance(leaf, CodecAtom) and leaf.kind in (AtomKind.INT8, AtomKind.INT6, AtomKind.INT4, AtomKind.LUT4_16, AtomKind.FP4_E2M1, AtomKind.FP8_E4M3):
                w_q += int(s.width); qb = 4 if leaf.kind in (AtomKind.INT4, AtomKind.LUT4_16, AtomKind.FP4_E2M1) else (6 if leaf.kind == AtomKind.INT6 else qb)
            elif isinstance(leaf, (StreamLutCode, MixedRadixPack)):
                w_q += int(s.width); qb = 4 if isinstance(leaf, StreamLutCode) and leaf.bits_per_index <= 4 else 8
            else: return None
        k_q = ((int(prog.k) * w_q) // tw // 64) * 64 if (w_bf > 0 and w_q > 0) else 0; k_bf = int(prog.k) - k_q
        return (k_bf, k_q, qb) if (k_bf > 0 and k_q >= 64 and (k_q % 64) == 0) else None
    if len(prog.inputs) < 2 or len(prog.inputs[1].domain.strata) < 2: return None
    k_bf, k_q, qb = 0, 0, 8
    for s in prog.inputs[1].domain.strata:
        if s.atom not in (TensorAtom.BF16, TensorAtom.INT8_SYM, TensorAtom.INT4_SYM): return None
        if s.atom == TensorAtom.BF16: k_bf += int(s.col_extent)
        else: k_q += int(s.col_extent); qb = 4 if s.atom == TensorAtom.INT4_SYM else qb
    return (k_bf, k_q, qb) if (k_bf > 0 and k_q >= 64 and (k_q % 64) == 0) else None

def is_apple_gpu_node(node: NodeArch) -> bool:
    """Canonical backend predicate distinguishing Apple Silicon GPU nodes from CUDA/SM120."""
    backend = str(getattr(node, "backend", "") or "").strip().lower()
    if any(t in backend for t in ("metal", "as5", "apple")): return True
    if any(t in backend for t in ("cuda", "sm120", "nvidia", "ptx", "rocm")): return False
    sku = str(getattr(node, "sku_id", "") or "").strip().lower()
    if any(t in sku for t in ("apple", "m4", "m5", "m6", "as5", "metal")): return True
    if any(t in sku for t in ("sm120", "rtx", "cuda", "nvidia", "gb202")): return False
    return str(getattr(node, "memory_model", "") or "").strip().lower() == "unified_zero_copy"

_apple_ane_tflops = lambda n: max(0.0, float(es.peak_fp16_tflops)) if (es := n.engine_spec("ane")) is not None else (max(0.0, float(ex)) if (ex := getattr(n, "ane_tflops", None)) is not None else 0.0)
_apple_sme2_tflops = lambda n: max(0.0, float(es.peak_fp16_tflops)) if (es := n.engine_spec("sme2")) is not None else (max(0.0, float(ex)) if (ex := getattr(n, "cpu_sme2_tflops", None)) is not None else 0.0)
_NAX_SCALAR_ACTS = frozenset({"silu", "gelu", "relu", "tanh"})
_TRIVIAL_EPILOGUE_EXPR_KINDS = frozenset({"", "identity", "linear_epilogue", "normalize_lse"})

@dataclass(frozen=True)
class CanonicalEpiloguePlan:
    """Single canonical elaborated epilogue representation shared across IR, dispatch, and emitters."""
    expr_kind: str; act: str | None; alpha: float; beta: float; softcap: float; has_bias: bool; has_residual: bool
    op_kinds: tuple[str, ...]; ortho_transform: Any; emit_fwht64: bool; walsh_row: int; skip_fwht: bool
    direct_ring_publish: bool; is_identity: bool; is_scalar_only: bool; has_non_trivial_ops: bool
    rad_sign_mask: int = 0; has_fwht64: bool = False

    @property
    def scale(self) -> float: return self.alpha

def _monoid_is_had64_homomorphic(monoid: MonoidSpec) -> bool:
    return monoid.combine_kind in ("sum", "online_softmax", "online_lse") or (monoid.combine_kind == "affine_scan" and bool(monoid.is_block_scalar_gain))

def resolve_canonical_epilogue(prog: TileMonoidProgram, epilogue_expr: Any = None) -> CanonicalEpiloguePlan:
    """Resolve all epilogue parameters, activations, FWHT64 flags, and eligibility predicates once."""
    ep, meta, expr_k = dict(prog.epilogue.params), dict(prog.metadata), str(getattr(prog.epilogue, "expr_kind", "") or "").strip().lower()
    raw_ops = [x for src in (ep.get("ops"), ep.get("epilogue_ops"), ep.get("epilogue_op_kinds"), meta.get("epilogue_ops"), meta.get("epilogue_op_kinds")) if src for x in (src if isinstance(src, (tuple, list)) else (src,))]
    op_kinds = tuple(dict.fromkeys(k for item in raw_ops if (k := str(getattr(item, "expr_kind", item) or "").strip().lower())))
    _al = lambda d: float(d["alpha"]) if d.get("alpha") is not None else (float(d["scale"]) if d.get("scale") is not None else 1.0)
    if prog.monoid.combine_kind == "online_softmax":
        alpha, softcap = _al(ep), float(ep.get("softcap", 0.0) or 0.0)
    elif prog.kind == "pointwise":
        alpha, softcap = 1.0, 0.0
    else:
        alpha = ep_a if (ep_a := _al(ep)) != 1.0 else _al(meta)
        softcap = ep_sc if (ep_sc := float(ep.get("softcap", 0.0) or 0.0)) != 0.0 else float(meta.get("softcap", 0.0) or 0.0)
    beta = float(ep.get("beta", meta.get("beta", 0.0)) or 0.0)
    has_bias = bool(ep.get("has_bias", False)) or bool(meta.get("has_bias", False))
    has_residual = bool(ep.get("has_residual", False)) or bool(meta.get("has_residual", False)) or bool(ep.get("has_accum", False)) or bool(meta.get("has_accum", False)) or (beta != 0.0)
    ortho_transform = ep.get("ortho_transform", meta.get("ortho_transform", None))
    eff_act = str(ep.get("act", ep.get("activation", ep.get("act_kind", meta.get("act", meta.get("activation", meta.get("act_kind", "")))))) or "").strip().lower()
    act_conflict = False
    if expr_k in _NAX_SCALAR_ACTS:
        if not eff_act: eff_act = expr_k
        elif eff_act != expr_k: act_conflict = True
    if not eff_act and len(op_kinds) == 1 and op_kinds[0] in _NAX_SCALAR_ACTS: eff_act = op_kinds[0]
    walsh_row, rad_sign_mask = int(ep.get("walsh_row", meta.get("walsh_row", 0)) or 0) & 63, int(ep.get("rad_sign_mask", meta.get("rad_sign_mask", 0)) or 0) & ((1 << 64) - 1)
    has_fwht64 = (
        bool(ep.get("emit_fwht64", meta.get("emit_fwht64", False))) or bool(meta.get("needs_fwht", False))
        or any(op in ("fwht64", "ifwht64") for op in op_kinds)
        or (ortho_transform is not None and "fwht" in str(getattr(ortho_transform, "value", ortho_transform)).lower())
        or any(st.basis == "fwht64" for t in (*prog.inputs, *((prog.epilogue.out_type,) if prog.epilogue.out_type is not None else ())) for st in t.domain.strata)
    )
    skip_fwht = bool(ep.get("skip_fwht", meta.get("skip_fwht", False)))
    if prog.fabric_schedule is not None:
        from .codec_algebra import unwrap_codec_transforms
        for edge in getattr(prog.fabric_schedule, "edges", ()):
            if any(b.is_hadamard for b in unwrap_codec_transforms(edge.codec).ortho_bases): has_fwht64 = True
            if edge.skip_encode_fwht or edge.skip_decode_fwht: skip_fwht = True
    if epilogue_expr is not None:
        for st in epilogue_expr.stages():
            pd, op = st.param_dict(), st.op.lower()
            if op == "ortho":
                if str(pd.get("kind", "")).lower() == OrthoTransformKind.FWHT64.value:
                    has_fwht64, walsh_row = True, int(pd.get("walsh_row", walsh_row)) & 63
                skip_fwht = skip_fwht or bool(pd.get("skip_fwht", False))
            elif op in ("wire_encode", "wire_decode"):
                codec = str(pd.get("codec", "")).lower()
                has_fwht64 = has_fwht64 or ("had" in codec or "fwht" in codec)
                skip_fwht = skip_fwht or bool(pd.get("skip_fwht", False))
            elif op == "skip_fwht": has_fwht64, skip_fwht = True, bool(pd.get("skip_fwht", True))
            elif op == "scale": alpha *= float(pd.get("scale", pd.get("alpha", pd.get("value", 1.0))))
            elif op == "softcap": softcap = float(pd.get("softcap", pd.get("cap", pd.get("value", softcap))))
            elif op in ("act", "activation"): eff_act = str(pd.get("act", pd.get("kind", eff_act)) or "").strip().lower()
            elif op in _NAX_SCALAR_ACTS: eff_act = op
            elif op in ("bias", "add_bias"): has_bias = True
            elif op in ("residual", "add_residual", "residual_add"):
                has_residual = True
                if "beta" in pd: beta = float(pd["beta"])
            elif op == "row_op" and bool(pd.get("has_residual", False)): has_residual = True
            elif op == "monoid_fold" and str(pd.get("basis", "")).lower() == "had64": has_fwht64 = skip_fwht = True
            if "softcap" in pd and op != "softcap": softcap = float(pd["softcap"])
            if "act" in pd and op not in ("act", "activation"): eff_act = str(pd["act"] or "").strip().lower()
            if bool(pd.get("skip_fwht", False)): has_fwht64 = skip_fwht = True
    act = eff_act or None
    if has_residual and beta == 0.0: beta = 1.0
    if skip_fwht and not _monoid_is_had64_homomorphic(prog.monoid): skip_fwht = False
    direct_ring_publish = bool(ep.get("direct_ring_publish", meta.get("direct_ring_publish", False))) or (str(ep.get("publish_mode", meta.get("publish_mode", ""))).strip().upper() == "DIRECT_RING")
    is_scalar_only = (not has_bias and not has_residual and ortho_transform is None and not act_conflict and (expr_k in _TRIVIAL_EPILOGUE_EXPR_KINDS or expr_k in _NAX_SCALAR_ACTS) and (act is None or act in _NAX_SCALAR_ACTS) and all(op in _NAX_SCALAR_ACTS for op in op_kinds) and len(op_kinds) <= 1 and (act is None or all(op == act for op in op_kinds)))
    is_identity = is_scalar_only and expr_k in _TRIVIAL_EPILOGUE_EXPR_KINDS and act is None and not op_kinds and alpha == 1.0 and beta == 0.0 and softcap == 0.0
    return CanonicalEpiloguePlan(expr_k, act, alpha, beta, softcap, has_bias, has_residual, op_kinds, ortho_transform, bool(has_fwht64 and not skip_fwht), walsh_row, skip_fwht, direct_ring_publish, is_identity, is_scalar_only, not is_identity, rad_sign_mask, has_fwht64)

def _program_has_non_trivial_epilogue(prog: TileMonoidProgram, *, allow_scalar_only: bool = False, allowed_expr_kinds: tuple[str, ...] = ("identity", "linear_epilogue", "normalize_lse")) -> bool:
    plan = resolve_canonical_epilogue(prog)
    if plan.expr_kind not in frozenset(k.strip().lower() for k in allowed_expr_kinds) and not (allow_scalar_only and plan.expr_kind in _NAX_SCALAR_ACTS and plan.is_scalar_only): return True
    return (not plan.is_scalar_only) if allow_scalar_only else plan.has_non_trivial_ops

def _is_simple_c0_contract(prog: TileMonoidProgram, *, allow_scalar_epilogue: bool = False) -> bool:
    ind_ok = prog.indirect_domain is None or (str(prog.indirect_domain.mode) == "grouped_moe" and str(prog.indirect_domain.direction).lower() != "backward")
    return prog.batch == 1 and ind_ok and prog.monoid.alg_class == ALG_C0_COMM and prog.monoid.combine_kind == "sum" and sum(isinstance(n, ContractNode) for n in prog.fold.body) == 1 and len(prog.inputs) >= 2 and prog.epilogue.expr_kind in ("identity", "linear_epilogue", "grouped_moe_epilogue") and not _program_has_non_trivial_epilogue(prog, allow_scalar_only=allow_scalar_epilogue, allowed_expr_kinds=("identity", "linear_epilogue", "grouped_moe_epilogue"))

def reject_dense_int8_materialization(prog: TileMonoidProgram) -> None:
    """Fail-closed invariant: no contraction or attention may materialize a uniform dense INT8 tensor across all tiles."""
    from .codec_algebra import AtomKind, is_bare_dense_codec, unwrap_codec_transforms
    has_c = any(isinstance(n, ContractNode) for n in prog.fold.body)
    wc = prog.weight_codec
    if wc is not None and is_bare_dense_codec(wc):
        core = unwrap_codec_transforms(wc).core
        if getattr(core, "kind", None) is AtomKind.INT8:
            raise ValueError(f"Forbidden dense INT8 weight_codec materialization on {prog.name!r}: {wc.label()} (compose via MixedRadixPack, BlockSplitSum, SparseOutlierSplit, StreamLutCode, or ResidualCode)")
    kc = prog.kv_codec
    if kc is not None and is_bare_dense_codec(kc):
        core = unwrap_codec_transforms(kc).core
        if getattr(core, "kind", None) is AtomKind.INT8:
            raise ValueError(f"Forbidden dense INT8 kv_codec materialization on {prog.name!r}: {kc.label()}")
    if has_c and wc is None and kc is None:
        for inp in prog.inputs:
            if len(inp.domain.strata) == 1 and inp.domain.strata[0].atom is TensorAtom.INT8_SYM:
                raise ValueError(f"Forbidden uniform dense INT8_SYM tensor {inp.name!r} across all tiles in {prog.name!r}; compose via MixedRadixPack, BlockSplitSum, SparseOutlierSplit, StreamLutCode, or ResidualCode")


def _is_apple_offload_contract_eligible(prog: TileMonoidProgram, codec_profile: CodecPhysicalProfile | None = None) -> bool:
    if prog.indirect_domain is not None or not _is_simple_c0_contract(prog, allow_scalar_epilogue=False): return False
    if prog.weight_codec is not None:
        return (
            codec_profile is not None and int(codec_profile.k_hi) == 0 and codec_profile.mixed_radix_spec is None
            and codec_profile.is_direct_hw_i4
            and bool(dict(prog.metadata).get("skip_fwht", False))
        )
    a, b, ok = prog.inputs[0].domain, prog.inputs[1].domain, (TensorAtom.BF16, TensorAtom.INT4_SYM)
    return len(a.strata) == 1 and len(b.strata) == 1 and a.strata[0].atom in ok and b.strata[0].atom in ok

def _is_nax_contract_eligible(prog: TileMonoidProgram, node: NodeArch) -> bool:
    if not is_apple_gpu_node(node) or prog.weight_codec is not None or not _is_simple_c0_contract(prog, allow_scalar_epilogue=True): return False
    a, b = prog.inputs[0].domain, prog.inputs[1].domain
    if len(a.strata) != 1 or len(b.strata) != 1: return False
    aa, ba = a.strata[0].atom, b.strata[0].atom
    if aa is TensorAtom.INT8_SYM or ba is TensorAtom.INT8_SYM: return False
    hw = _stratum_pair_hw_operand(aa, ba)
    return node.primary_cu.mma_for(hw) is not None and _stratum_pair_hw_operand(aa, aa) == hw and _stratum_pair_hw_operand(ba, ba) == hw

def _is_apple_nax_mixed_stratum_eligible(prog: TileMonoidProgram, node: NodeArch) -> bool:
    cu = node.primary_cu
    return is_apple_gpu_node(node) and prog.weight_codec is None and _is_simple_c0_contract(prog) and cu.mma_for(HwOperand.BF16) is not None and cu.mma_for(HwOperand.I8) is not None and _extract_mixed_stratum_dims(prog) is not None

def _is_apple_nax_attn_eligible(prog: TileMonoidProgram, node: NodeArch) -> bool:
    if not is_apple_gpu_node(node) or prog.indirect_domain is not None or prog.dual_view_kv is not None or prog.kv_codec is not None or len(prog.inputs) < 3: return False
    m = dict(prog.metadata); dk = int(m.get("D_k", 128))
    if dk not in (64, 128) or int(m.get("D_v", dk)) not in (64, 128) or _program_has_non_trivial_epilogue(prog, allowed_expr_kinds=("normalize_lse", "identity")): return False
    return node.primary_cu.mma_for(_stratum_pair_hw_operand(prog.inputs[0].primary_atom, prog.inputs[1].primary_atom)) is not None and node.primary_cu.mma_for(HwOperand.BF16) is not None

def _resolve_default_exec_codomain(prog: TileMonoidProgram, node: NodeArch, sops: tuple[StratumMmaOp, ...], exec_mode: str, has_c: bool) -> str:
    if not has_c or exec_mode in ("gemv", "vector"): return "f32"
    best = max(((s.col_extent, s.hw_operand) for s in sops if s.mma_spec is not None), default=None, key=lambda x: x[0])
    op = best[1] if best is not None else (_stratum_pair_hw_operand(prog.inputs[0].primary_atom, prog.inputs[1].primary_atom) if (len(prog.inputs) >= 2 and node.supports_mma(_stratum_pair_hw_operand(prog.inputs[0].primary_atom, prog.inputs[1].primary_atom))) else None)
    return ("bf16" if node.supports_mma(HwOperand.BF16) else "f32") if op is None else ("bf16" if op is HwOperand.F16 else op.value)

_SM120_PREFERRED_WARP_GRIDS = {(128, 128, 8): (4, 2), (128, 64, 4): (4, 1), (64, 128, 4): (2, 2), (64, 64, 4): (2, 2)}

def _solve_sm120_warp_grid(bm: int, bn: int, num_subgroups: int) -> tuple[int, int] | None:
    if (nsg := int(num_subgroups)) <= 0: return None
    if (pref := _SM120_PREFERRED_WARP_GRIDS.get((int(bm), int(bn), nsg))) is not None and (bm % (16 * pref[0])) == 0 and (bn % (8 * pref[1])) == 0:
        return pref
    cands = sorted((abs((bm // wm) - (bn // (nsg // wm))), -wm, wm) for wm in range(1, nsg + 1) if (nsg % wm) == 0 and (bm % (16 * wm)) == 0 and (bn % (8 * (nsg // wm))) == 0)
    return (cands[0][2], nsg // cands[0][2]) if cands else None

def _evaluate_candidate_plan(
    prog: TileMonoidProgram, node: NodeArch, bm: int, bn: int, bk: int, stages: int, num_subgroups: int, q_in_regs: bool, *,
    split_override: int | None = None, exec_mode: str = "mma", lowering_isa: LoweringISA, codec_profile: CodecPhysicalProfile | None = None,
    use_tg_cache: bool = False,
) -> ParetoTilePlan | None:
    cu, is_apple = node.primary_cu, is_apple_gpu_node(node)
    is_ane, is_sme2 = lowering_isa is LoweringISA.APPLE_ANE, lowering_isa is LoweringISA.APPLE_SME2
    is_offload, threads = (is_ane or is_sme2), num_subgroups * cu.warp_size
    if threads > cu.max_threads_per_tg or threads <= 0: return None
    mon, cnodes = prog.monoid, [n for n in prog.fold.body if isinstance(n, ContractNode)]
    has_c, is_attn = bool(cnodes), ((mon.requires_rescaling and mon.combine_kind == "online_softmax" and len(prog.inputs) >= 3) or (prog.kind in ("online_softmax_bwd", "flash_attn_bwd") and len(prog.inputs) >= 3))
    is_c2, is_simt = (not has_c) and mon.alg_class == ALG_C2_INTERVAL and mon.combine_kind == "affine_scan", (not has_c) and (prog.kind in _SIMT_TILE_KINDS)
    sops = cnodes[0].stratum_ops if (cnodes and cnodes[0].stratum_ops) else ()
    if exec_mode == "mma" and has_c and not is_offload:
        ref = next((s.mma_spec for s in sops if s.mma_spec is not None), None) or cu.mma_for(HwOperand.BF16)
        if ref is None or bm < ref.tile_m or bn < ref.tile_n: return None
        if (not is_apple) and (not is_attn) and (bk < ref.tile_k or (bk % ref.tile_k) != 0): return None
    warp_grid: tuple[int, int] = (0, 0)
    if (not is_apple) and exec_mode == "mma" and not is_offload:
        if (wg_sm := _solve_sm120_warp_grid(bm, bn, num_subgroups)) is None:
            if lowering_isa in (LoweringISA.SM120_TC_JIT_UNSPLIT, LoweringISA.SM120_TC_JIT_SPLITK): return None
            warp_grid = (num_subgroups, 1)
        else: warp_grid = wg_sm
    use_vec_4sg, vector_lanes = False, 0
    if prog.kind == "repr_convert":
        src_a = prog.inputs[0].primary_atom if prog.inputs else TensorAtom.BF16
        dst_a = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else src_a
        use_vec_4sg = src_a == TensorAtom.BF16 and dst_a == TensorAtom.BF16 and not bool(dict(prog.metadata).get("needs_gauge", False)) and (int(prog.n) % 64) == 0 and int(num_subgroups) >= 4
        vector_lanes = 2 if use_vec_4sg else 1
    ac, skip_fwht = (prog.kv_codec if is_attn else prog.weight_codec), bool(dict(prog.metadata).get("skip_fwht", False))
    if codec_profile is None and ac is not None:
        codec_profile = project_codec_physical_profile(ac, node, skip_fwht=skip_fwht, act_atom=(prog.inputs[0].primary_atom if (has_c and prog.inputs) else None), act_strata=(prog.inputs[0].domain.strata if (has_c and prog.inputs) else ()), k_dim=int(prog.k))
    c_bpe, lut_b, c_dec_ops, exec_cd = (codec_profile.bpe_bytes, codec_profile.lut_sram_bytes, codec_profile.dec_ops, codec_profile.exec_codomain) if codec_profile is not None else (0.0, 0, 0.0, _resolve_default_exec_codomain(prog, node, sops, exec_mode, has_c))
    vec_pub, full_dv_resident = False, True
    if is_attn:
        m = dict(prog.metadata); dk, dv = int(m.get("D_k", 128)), int(m.get("D_v", 128))
        qb, kb, vb = _domain_avg_bpe(prog.inputs[0].domain), (c_bpe if codec_profile else _domain_avg_bpe(prog.inputs[1].domain)), (c_bpe if codec_profile else _domain_avg_bpe(prog.inputs[2].domain))
        ar = max(16, mon.aux_bytes_per_row * 2)
        sram_b = (bm * bk * 6 + bm * ar + 256 + lut_b) if is_apple else ((0 if q_in_regs else int(math.ceil(bm * dk * qb))) + int(math.ceil(stages * bk * (dk * kb + dv * vb))) + bm * ar + stages * 8 + lut_b)
        est_regs, swz_row = min(cu.max_regs_per_thread + 64, math.ceil((bm * dv) / threads) + math.ceil((bm * bk) / threads) + (math.ceil((bm * dk * qb / 4.0) / threads) if q_in_regs else 0) + 40), max(32, int(math.ceil(dk * max(0.25, kb))))
        full_dv_resident = (bn >= dv) and (dv <= 128) and (sram_b <= cu.usable_sram_bytes)
    elif is_c2: sram_b, est_regs, swz_row = lut_b, 24, 64
    elif is_simt:
        nf = bool(dict(prog.metadata).get("needs_fwht", False))
        tg_cache_b = (int(prog.k if prog.kind == "rms_norm" else prog.n) * 4) if use_tg_cache else 0
        sram_b, est_regs, swz_row = ((num_subgroups * 16 if prog.kind == "rms_norm" else (threads * 4 if nf else 0)) + tg_cache_b + lut_b), (32 if (prog.kind == "rms_norm" or nf) else 24), 64
    elif not has_c:
        ib = sum(_domain_avg_bpe(i.domain) for i in prog.inputs) or 2.0
        sram_b = int(math.ceil(stages * bm * min(bk, 64) * ib) + bm * max(16, mon.aux_bytes_per_row) + stages * 8) + lut_b
        est_regs, swz_row = min(cu.max_regs_per_thread + 32, max(24, math.ceil((bm * max(4, mon.aux_bytes_per_row) / 4.0) / threads) + 32)), max(32, int(math.ceil(min(bk, 64) * ib)))
    elif exec_mode == "gemv": sram_b, est_regs, swz_row = max(256, num_subgroups * 64) + lut_b, min(cu.max_regs_per_thread + 32, max(24, (bm * 2 + 28) if not is_apple else (bm * 12 + 32))), 64
    elif is_offload: sram_b, est_regs, swz_row = 0, 0, 64
    elif exec_mode == "codebook_space" and codec_profile is not None and int(codec_profile.codebook_space_s) > 0:
        cb_s_sr = int(codec_profile.codebook_space_s)
        sram_b = int(bm * cb_s_sr * 4)
        cells_per_t = math.ceil((bm * bn) / threads)
        if cells_per_t > 64:
            return None
        est_regs = min(cu.max_regs_per_thread + 64, cells_per_t * 2 + 28)
        swz_row = max(32, cb_s_sr * 4)
    else:
        ab, bb = _domain_avg_bpe(prog.inputs[0].domain), (c_bpe if codec_profile else (_domain_avg_bpe(prog.inputs[1].domain) if len(prog.inputs) > 1 else _domain_avg_bpe(prog.inputs[0].domain)))
        is_direct_i8_nax, is_nax_gemm = False, (lowering_isa is LoweringISA.APPLE_AIR_NAX_GEMM)
        is_mixed_nax = is_nax_gemm and codec_profile is None and _extract_mixed_stratum_dims(prog) is not None
        if is_apple:
            if is_nax_gemm and codec_profile is not None and exec_cd == "i8":
                mr_p, k_hi_p = codec_profile.mixed_radix_spec, int(codec_profile.k_hi)
                is_direct_i8_nax = codec_profile.is_direct_hw_i8 or codec_profile.is_direct_hw_i4
                if mr_p is not None:
                    lm_s, ln_s = bm * mr_p.row_pack, bn * mr_p.col_pack
                    sc_b = 0 if (k_hi_p > 0 and lm_s * ln_s * 4 >= 16384) else (lm_s + ln_s) * 4
                    sram_b = int(sc_b + (lm_s * ln_s * 4 if k_hi_p > 0 else 0))
                elif k_hi_p > 0:
                    sc_b = 0 if (bm * bn * 4 >= 16384) else (bm + bn) * 4
                    sram_b = int(sc_b + bm * bn * 4) + (bn * 4 + 64 if codec_profile.fast_unpack_kind == "nvfp4" else lut_b)
                elif is_direct_i8_nax: sram_b = int((bm + bn) * 4)
                else: sram_b = int((bm + bn) * 4 + 2 * bn * bk) + (bn * 4 + 64 if codec_profile.fast_unpack_kind == "nvfp4" else lut_b)
            elif is_nax_gemm and codec_profile is None and not is_mixed_nax: sram_b = int((bm + bn) * 4) + lut_b
            else: sram_b = int(math.ceil(stages * bn * min(bk, 64) * max(1.0, min(2.0, bb)) + (bm + bn) * 4)) + lut_b
        elif (exec_cd == "fp4") if codec_profile else any(s.rhs_atom == TensorAtom.NVFP4_E2M1 for s in sops): sram_b = int(stages * (bm + bn) * (bk // 2 + bk // 16)) + stages * 8 + lut_b
        elif codec_profile is not None and codec_profile.mixed_radix_spec is not None and exec_cd == "i8": sram_b = int(stages * (bm + bn) * bk) + lut_b
        else: sram_b = int(math.ceil(stages * (bm * bk * ab + bn * bk * (min(2.0, max(0.5, bb)) if codec_profile else bb)))) + stages * 8 + lut_b
        if is_nax_gemm:
            mr_r = codec_profile.mixed_radix_spec if (codec_profile is not None and exec_cd == "i8") else None
            lm_vp, ln_vp = (bm * mr_r.row_pack, bn * mr_r.col_pack) if mr_r is not None else (bm, bn)
            if bool(dict(prog.metadata).get("direct_ring_publish", False)) and (int(prog.n) % 4) == 0 and (ln_vp % 4) == 0:
                extra_vp = 0 if (codec_profile is not None and exec_cd == "i8" and int(codec_profile.k_hi) > 0) else (lm_vp * ln_vp * 2)
                if (sram_b + extra_vp) <= cu.usable_sram_bytes:
                    vec_pub = True; sram_b += extra_vp
            c_regs, d_regs = math.ceil((bm * bn) / threads), math.ceil((bm * bn * 0.5) / threads)
            mr_mult = (1 + mr_r.row_pack * mr_r.col_pack) if (mr_r is not None and 0 < int(codec_profile.acc_guard_k) < max(1, prog.k - int(codec_profile.k_hi))) else 1
            mr_epi_extra = (4 * mr_r.row_pack * mr_r.col_pack) if mr_r is not None else 0
            is_direct_fullk = (codec_profile is None and not is_mixed_nax)
            est_regs = min(cu.max_regs_per_thread + 64, max(c_regs * mr_mult + mr_epi_extra + (36 if (is_direct_fullk or is_direct_i8_nax) else 44), c_regs + d_regs + 28))
        elif codec_profile is not None and codec_profile.mixed_radix_spec is not None and exec_cd == "i8":
            mr_sm = codec_profile.mixed_radix_spec
            est_regs = min(cu.max_regs_per_thread + 64, math.ceil((bm * bn) / threads) * (mr_sm.row_pack * mr_sm.col_pack + 1) + 40)
        else: est_regs = min(cu.max_regs_per_thread + 64, math.ceil((bm * bn) / threads) + math.ceil(((bm + bn) * min(bk, 32) * max(ab, max(0.5, bb)) / 4.0) / threads) + 36)
        swz_row = max(32, int(math.ceil(bk * max(ab, max(0.5, bb)))))
    if sram_b > cu.usable_sram_bytes or est_regs > cu.max_regs_per_thread: return None
    rg = max(1, cu.reg_alloc_granularity)
    active_tgs = max(1, min(cu.max_resident_tgs_per_cu, cu.usable_sram_bytes // max(1, sram_b), cu.reg_file_words // max(1, threads * math.ceil(est_regs / rg) * rg), cu.max_warps_per_cu // max(1, num_subgroups)))
    sp = int(split_override) if split_override is not None else _solve_monoid_split_factor(prog, node, bm, bn, bk)
    alu_tf, cap_tgs = max(0.1, node.alu_f32_tflops), max(1, node.total_cus * active_tgs)
    apple_nax = lowering_isa in (LoweringISA.APPLE_AIR_NAX_GEMM, LoweringISA.APPLE_AIR_NAX_ATTN)
    nax_subtiles = float(bm * bn) / max(1.0, float(num_subgroups * 1024)) if apple_nax else 1.0
    nax_ilp = min(2.0, max(1.0, nax_subtiles)) if apple_nax else 1.0
    reg_press = 1.0 if (not apple_nax or est_regs <= 0.75 * cu.max_regs_per_thread) else max(0.55, 1.0 - 2.0 * (est_regs / float(cu.max_regs_per_thread) - 0.75))
    pipe_eff = ((0.84 + 0.11 * min(1.0, max(0.0, nax_subtiles - 1.0))) * reg_press) if (apple_nax and not is_attn) else (0.92 if apple_nax else (min(1.0, 0.72 + 0.08 * min(stages, 4)) if exec_mode == "mma" else 0.92))
    if is_c2: total_tgs = prog.batch * math.ceil(max(1, prog.n) / threads) * sp
    elif is_simt:
        te = prog.batch * prog.m * prog.n
        total_tgs = prog.batch * math.ceil(prog.m / max(1, bm)) if prog.kind == "rms_norm" else (max(prog.batch * math.ceil(prog.m / max(1, bm)), math.ceil(te / max(1, threads * 2))) if prog.kind == "rope" else math.ceil(te / max(64, threads * 4)))
    elif is_attn or not has_c: total_tgs = prog.batch * math.ceil(prog.m / bm) * sp
    else:
        mr_t = codec_profile.mixed_radix_spec if (codec_profile is not None and exec_cd == "i8" and exec_mode != "gemv") else None
        lm_t, ln_t = (bm * mr_t.row_pack, bn * mr_t.col_pack) if mr_t is not None else (bm, bn)
        if prog.indirect_domain is not None and str(prog.indirect_domain.mode) == "grouped_moe":
            e_cnt_t = max(1, int(prog.indirect_domain.group_count))
            tot_r_t = max(1, int(prog.indirect_domain.ragged_extent.total_extent) or int(prog.m))
            act_g_t = max(1, min(e_cnt_t, int(dict(prog.metadata).get("expected_active_groups", min(e_cnt_t, tot_r_t)))))
            avg_mg_t = max(1.0, float(tot_r_t) / float(act_g_t))
            total_tgs = prog.batch * act_g_t * math.ceil(avg_mg_t / lm_t) * math.ceil(prog.n / ln_t) * sp
        else:
            total_tgs = prog.batch * math.ceil(prog.m / lm_t) * math.ceil(prog.n / ln_t) * sp
    cu_slots = max(1, math.ceil(total_tgs / max(1, node.total_cus)) * node.total_cus)
    wave_eff = min(1.0, total_tgs / max(1.0, node.total_cus)) if total_tgs < node.total_cus else (0.25 + 0.75 * (total_tgs / float(cu_slots)))
    actual_warps, pdie = min(float(active_tgs), max(1.0, float(total_tgs) / max(1.0, float(node.total_cus)))) * num_subgroups, node.primary_die
    mem_req_warps = (float(pdie.dram_bw_gbs) / max(1.0, float(pdie.cus_per_die))) * float(pdie.dram_latency_ns) / max(1.0, float(cu.cacheline_bytes) * (2.0 if exec_mode != "gemv" else 1.0))
    comp_req_warps = max(float(cu.warp_schedulers), float(cu.mma_latency_cycles) / 2.0)
    occ_eff, mem_occ_eff = (1.0, 1.0) if is_offload else (min(1.0, (actual_warps * nax_ilp) / max(1.0, comp_req_warps)), min(1.0, actual_warps / max(1.0, mem_req_warps)))
    t_dep_us = 0.0
    if is_attn:
        m = dict(prog.metadata); dk, dv = int(m.get("D_k", 128)), int(m.get("D_v", 128))
        cm = 0.5 * (1.0 + float(bk) / max(1.0, float(prog.k)) + (0.35 * (float(bk) / max(1.0, float(bm))) if bk > bm else 0.0)) if bool(m.get("causal", False) and prog.m == prog.k) else 1.0
        ame = 0.72 if lowering_isa is LoweringISA.APPLE_AIR_NAX_ATTN else (0.78 if not is_apple else 0.30)
        if lowering_isa is LoweringISA.APPLE_AIR_NAX_ATTN: occ_eff = min(1.0, max(occ_eff, 0.80 + 0.20 * min(1.0, actual_warps / 6.0)))
        t_qk = sum((2.0 * prog.batch * prog.m * prog.k * s.col_extent * cm) / (max(0.1, node.mma_tflops(s.hw_operand) if s.mma_spec else alu_tf) * pipe_eff * occ_eff * wave_eff * ame * 1e6) for s in (sops or (StratumMmaOp(0, 0, dk, TensorAtom.BF16, TensorAtom.BF16, HwOperand.BF16, cu.mma_for(HwOperand.BF16)),)))
        pvs = cnodes[1].stratum_ops if (len(cnodes) > 1 and cnodes[1].stratum_ops) else ()
        pv_op, pv_mma = (pvs[0].hw_operand, pvs[0].mma_spec is not None) if pvs else (HwOperand.BF16, cu.mma_for(HwOperand.BF16) is not None)
        t_comp = t_qk + (2.0 * prog.batch * prog.m * prog.k * dv * cm) / (max(0.1, node.mma_tflops(pv_op) if pv_mma else alu_tf) * pipe_eff * occ_eff * wave_eff * ame * 1e6)
        if codec_profile and c_dec_ops > 0.0: t_comp = max(t_comp, prog.batch * prog.k * (dk + dv) * c_dec_ops / (alu_tf * 1e6))
        qb, kb, vb = _domain_avg_bpe(prog.inputs[0].domain), (c_bpe if codec_profile else _domain_avg_bpe(prog.inputs[1].domain)), (c_bpe if codec_profile else _domain_avg_bpe(prog.inputs[2].domain))
        kv_bytes = float(prog.k) * (dk * kb + dv * vb)
        kv_reuse = 1.0 + max(0, max(1, math.ceil(prog.m / bm)) - 1) * (1.0 - min(0.92, float(max(1, node.total_l2_bytes)) / max(1.0, float(prog.batch) * kv_bytes)))
        t_dep_us = float(max(1, math.ceil(prog.k / max(1, sp * bk)))) * (1.0 / max(0.5, float(cu.clock_ghz))) * 0.08 * (1.0 + (64.0 / max(16.0, float(bm * bk / 32.0))))
        ai, tot_b = (2.0 * bm * bk * (dk + dv)) / max(1.0, bm * dk * qb + bk * dk * kb + bk * dv * vb), prog.batch * (prog.m * dk * qb + kv_bytes * kv_reuse + prog.m * dv * 2.0)
    elif is_c2:
        L_ext, D_ext = max(1, int(prog.fold.domain_extent)), max(1, int(prog.n))
        ab, bb = (_domain_avg_bpe(prog.inputs[0].domain) if prog.inputs else 4.0), (_domain_avg_bpe(prog.inputs[1].domain) if len(prog.inputs) > 1 else 2.0)
        ob, in_eff = (_domain_avg_bpe(prog.epilogue.out_type.domain) if prog.epilogue.out_type else bb), ((ab / max(1, D_ext) if mon.is_block_scalar_gain else ab) + bb)
        in_p, sum_b = (2.0 - 1.0 / sp, float(prog.batch * sp * D_ext) * 16.0) if sp > 1 else (1.0, 0.0)
        tot_b, fl = float(prog.batch * L_ext * D_ext) * (in_p * in_eff + ob) + sum_b, 4.0 * float(prog.batch * L_ext * D_ext) * (2.0 if sp > 1 else 1.0)
        t_comp, t_dep_us = fl / (max(0.1, alu_tf) * pipe_eff * occ_eff * wave_eff * 1e6), (float(math.ceil(L_ext / max(1, sp))) * 6.0) / (max(0.5, float(cu.clock_ghz)) * 1e3)
        occ_eff, ai = min(1.0, actual_warps / max(8.0, cu.max_warps_per_cu * 0.50)), fl / max(1.0, tot_b)
    elif is_simt:
        m = dict(prog.metadata)
        ope = 8.0 if prog.kind == "recurrent_carry" else (6.0 if prog.kind in ("rms_norm", "rope") else ((8.0 if m.get("needs_fwht", False) else 3.0) if prog.kind == "repr_convert" else (4.0 if str(m.get("op_kind", "")) in _NONLIN_POINTWISE_OPS else 2.0)))
        fl = ope * prog.batch * prog.m * prog.n; t_comp = fl / (max(0.1, alu_tf) * pipe_eff * occ_eff * wave_eff * 1e6); ot = prog.epilogue.out_type
        in_read_b = float(sum(math.prod(max(1, int(d)) for d in i.shape) * _domain_avg_bpe(i.domain) for i in prog.inputs))
        is_2pass_pr = str(m.get("scale_mode", "")).strip().lower() == "per_row" and prog.kind in ("rms_norm", "pointwise", "repr_convert")
        tot_b = (in_read_b * (1.0 if (not is_2pass_pr or use_tg_cache) else 2.0)) + (math.prod(max(1, int(d)) for d in ot.shape) * _domain_avg_bpe(ot.domain) if ot else float(prog.batch * prog.m * prog.n) * 2.0)
        ai = fl / max(1.0, tot_b)
    elif not has_c:
        fl = 5.0 * prog.batch * prog.m * prog.n; t_comp = fl / (max(0.1, alu_tf) * pipe_eff * occ_eff * wave_eff * 1e6)
        bpr = prog.n * ((sum(_domain_avg_bpe(i.domain) for i in prog.inputs) or 2.0) + (_domain_avg_bpe(prog.epilogue.out_type.domain) if prog.epilogue.out_type else 2.0)) + mon.aux_bytes_per_row
        tot_b, ai = float(prog.batch * prog.m) * bpr, (5.0 * prog.n) / max(1.0, bpr)
    else:
        m_eff, n_eff = (prog.m, prog.n) if exec_mode == "gemv" else (math.ceil(prog.m / bm) * bm, math.ceil(prog.n / bn) * bn)
        tm_c, tn_c, l2_b, ab_eff = math.ceil(prog.m / bm), math.ceil(prog.n / bn), float(max(1, node.total_l2_bytes)), _domain_avg_bpe(prog.inputs[0].domain)
        t_comp, ab_tot, l2_tot, l2_cap = 0.0, 0.0, 0.0, (0.72 if exec_mode == "gemv" else 1.0)
        l2p = lambda wb, ab_: (1.0 + max(0, tm_c - 1) * (1.0 - min(l2_cap, l2_b / max(1.0, wb))), 1.0 + max(0, tn_c - 1) * (1.0 - min(l2_cap, l2_b / max(1.0, ab_))))
        rfe = lambda fp4: (min(1.0, float(bm * bn) / max(1.0, float(bm + bn) * 48.0)) * (0.72 if bk < 128 else 1.0) if (exec_mode == "mma" and (not is_apple) and fp4) else 1.0)
        if is_offload:
            aa, ba = prog.inputs[0].primary_atom, (prog.inputs[1].primary_atom if len(prog.inputs) > 1 else prog.inputs[0].primary_atom)
            is_iq = (codec_profile.exec_codomain == "i8") if codec_profile is not None else (aa is TensorAtom.INT8_SYM or ba in (TensorAtom.INT8_SYM, TensorAtom.INT4_SYM))
            es_off = node.engine_spec("ane" if is_ane else "sme2")
            if es_off is None: return None
            btf = float(es_off.peak_i8_tops if is_iq else es_off.peak_fp16_tflops)
            if btf <= 0.0: return None
            bb_eff = c_bpe if codec_profile is not None else (_domain_avg_bpe(prog.inputs[1].domain) if len(prog.inputs) > 1 else ab_eff)
            ab_tot, t_comp, exec_cd = float(prog.batch) * (prog.m * prog.k * ab_eff + prog.n * prog.k * bb_eff), (2.0 * prog.batch * m_eff * n_eff * prog.k) / (max(0.1, btf) * 1e6), ("i8" if is_iq else "bf16")
        elif lowering_isa is LoweringISA.APPLE_AIR_NAX_GEMM and codec_profile is None and (msd := _extract_mixed_stratum_dims(prog)) is not None:
            k_bf, k_q, qb = msd; bq = 0.5 if qb == 4 else 1.0; wb, ab_ = float(prog.n) * (k_bf * 2.0 + k_q * bq), float(prog.m) * (k_bf * 2.0 + k_q * 1.0)
            ew, ea = l2p(wb, ab_); ab_tot, l2_tot, rf = prog.batch * (ab_ * ea + wb * ew), prog.batch * (ab_ * tn_c + wb * tm_c), rfe(False)
            t_hi = (2.0 * prog.batch * m_eff * n_eff * k_bf) / (max(0.1, node.mma_tflops(HwOperand.BF16)) * pipe_eff * occ_eff * wave_eff * rf * 1e6)
            t_lo = (2.0 * prog.batch * m_eff * n_eff * k_q) / (max(0.1, node.mma_tflops(HwOperand.I8)) * pipe_eff * occ_eff * wave_eff * rf * 1e6)
            t_comp, bb_eff = t_hi + (max(t_lo, prog.batch * n_eff * k_q * 1.5 / (alu_tf * 1e6)) if qb == 4 else t_lo), (k_bf * 2.0 + k_q * bq) / max(1, prog.k)
        elif exec_mode == "codebook_space" and codec_profile is not None and int(codec_profile.codebook_space_s) > 0:
            cb_s, cb_g = int(codec_profile.codebook_space_s), max(1, int(codec_profile.codebook_group_dim))
            n_subg = max(1, prog.k // cb_g)
            cb_tf = node.mma_tflops(HwOperand.BF16) or alu_tf
            t_cb_mma = (2.0 * prog.batch * m_eff * float(tn_c) * float(cb_s) * float(prog.k)) / (max(0.1, cb_tf) * pipe_eff * occ_eff * wave_eff * 1e6)
            t_cb_gather = (prog.batch * m_eff * n_eff * float(n_subg) * 2.5) / (max(0.1, alu_tf) * occ_eff * wave_eff * 1e6)
            t_comp = t_cb_mma + t_cb_gather
            idx_bpe = 1.0 if cb_s <= 256 else 2.0
            wb_c = float(cb_s * prog.k) * 2.0 + float(prog.n * n_subg) * idx_bpe
            ab_c = float(prog.m * prog.k) * ab_eff
            ew, ea = l2p(wb_c, ab_c)
            ab_tot, l2_tot = prog.batch * (ab_c * ea + wb_c * ew), prog.batch * (ab_c * tn_c + wb_c * tm_c)
            bb_eff = wb_c / max(1.0, float(prog.n * prog.k))
        elif codec_profile is not None:
            mr = codec_profile.mixed_radix_spec if (exec_cd == "i8" and exec_mode != "gemv") else None
            rp, cp_col = (mr.row_pack, mr.col_pack) if mr is not None else (1, 1)
            if mr is not None:
                tm_c, tn_c = math.ceil(prog.m / (bm * rp)), math.ceil(prog.n / (bn * cp_col))
                m_eff, n_eff = tm_c * bm * rp, tn_c * bn * cp_col
            bb_eff, eff_ab = c_bpe, ab_eff / float(rp)
            wb_c, ab_c = float(prog.n * prog.k) * bb_eff, float(prog.m * prog.k) * eff_ab; ew, ea = l2p(wb_c, ab_c)
            ab_tot, l2_tot = prog.batch * (ab_c * ea + wb_c * ew), prog.batch * (ab_c * tn_c + wb_c * tm_c)
            chw = _CODOMAIN_TO_HW_OPERAND.get(exec_cd, HwOperand.BF16)
            raw_tf = (alu_tf * 0.48) / 2.2 if exec_mode == "gemv" else (node.mma_tflops(chw) if node.supports_mma(chw) else (node.mma_tflops(HwOperand.BF16) or alu_tf))
            k_hi_c = int(codec_profile.k_hi) if (exec_cd == "i8" and 0 < int(codec_profile.k_hi) < prog.k) else 0
            k_lo_c = max(0, prog.k - k_hi_c)
            if k_hi_c > 0:
                bulk_scale = max(1e-6, float(codec_profile.bulk_macs_per_hw_op)) / max(1e-6, float(codec_profile.bulk_active_fraction))
                hi_tf = node.mma_tflops(HwOperand.BF16) or alu_tf
                t_mma = ((2.0 * prog.batch * m_eff * n_eff * k_hi_c) / (max(0.1, hi_tf) * pipe_eff * occ_eff * wave_eff * 1e6)) + ((2.0 * prog.batch * m_eff * n_eff * k_lo_c) / (max(0.1, raw_tf * bulk_scale) * pipe_eff * occ_eff * wave_eff * rfe(exec_cd == "fp4") * 1e6))
            else:
                compute_scale = max(1e-6, float(codec_profile.macs_per_hw_op)) / max(1e-6, float(codec_profile.active_fraction))
                t_mma = (2.0 * prog.batch * m_eff * n_eff * prog.k) / (max(0.1, raw_tf * compute_scale) * pipe_eff * occ_eff * wave_eff * rfe(exec_cd == "fp4") * 1e6)
            t_dec = (prog.batch * tm_c * n_eff * k_lo_c * c_dec_ops) / (max(0.1, alu_tf) * occ_eff * wave_eff * 1e6)
            gk, eff_macs = int(codec_profile.acc_guard_k), float(codec_profile.bulk_macs_per_hw_op if k_hi_c > 0 else codec_profile.macs_per_hw_op)
            if gk > 0 and gk < k_lo_c and eff_macs > 1.0:
                t_radix = (prog.batch * (float(k_lo_c) / float(gk)) * (float(m_eff * n_eff) / eff_macs) * (4.0 * max(1.0, eff_macs - 1.0) + eff_macs)) / (max(0.1, alu_tf) * occ_eff * wave_eff * 1e6)
            else: t_radix = 0.0
            t_comp = (t_mma + t_dec + t_radix) if is_apple else (max(t_mma, t_dec + t_radix) + 0.15 * (t_dec + t_radix))
            ab_eff = eff_ab
        else:
            its = sops or (StratumMmaOp(0, 0, prog.k, TensorAtom.BF16, TensorAtom.BF16, HwOperand.BF16, cu.mma_for(HwOperand.BF16)),)
            wb_s, ab_s = sum(prog.n * int(s.col_extent) * _ATOM_BPE.get(s.rhs_atom, 2.0) for s in its), sum(prog.m * int(s.col_extent) * _ATOM_BPE.get(s.lhs_atom, 2.0) for s in its)
            ew, ea = l2p(wb_s, ab_s); l2_tot = float(prog.batch) * (ab_s * tn_c + wb_s * tm_c)
            for s in its:
                ks = int(s.col_extent); ab_tot += prog.batch * (prog.m * ks * _ATOM_BPE.get(s.lhs_atom, 2.0) * ea + prog.n * ks * _ATOM_BPE.get(s.rhs_atom, 2.0) * ew)
                raw_tf = ((alu_tf * 0.48) / (2.2 if s.rhs_atom != TensorAtom.BF16 else 1.0)) if (exec_mode == "gemv" or s.mma_spec is None) else node.mma_tflops(s.hw_operand)
                ts = (2.0 * prog.batch * m_eff * n_eff * ks) / (max(0.1, raw_tf) * pipe_eff * occ_eff * wave_eff * rfe(s.rhs_atom == TensorAtom.NVFP4_E2M1) * 1e6)
                t_comp += max(ts, prog.batch * n_eff * ks * 1.5 / (alu_tf * 1e6)) if (s.rhs_atom == TensorAtom.INT4_SYM and exec_mode == "mma") else ts
            bb_eff = _domain_avg_bpe(prog.inputs[1].domain) if len(prog.inputs) > 1 else ab_eff
        pm_md = dict(prog.metadata)
        if prog.indirect_domain is not None and str(prog.indirect_domain.mode) == "grouped_moe":
            e_cnt_c = max(1, int(prog.indirect_domain.group_count))
            tot_r_c = max(1, int(prog.indirect_domain.ragged_extent.total_extent) or int(prog.m))
            act_g_c = max(1, min(e_cnt_c, int(pm_md.get("expected_active_groups", min(e_cnt_c, tot_r_c)))))
            w_tile_b = float(prog.batch * act_g_c * prog.n * prog.k) * bb_eff
            a_tile_b = float(prog.batch * tot_r_c * prog.k) * ab_eff
            ab_tot = a_tile_b + w_tile_b
            l2_tot = a_tile_b * float(tn_c) + w_tile_b * max(1.0, float(tot_r_c) / float(act_g_c * max(1, bm)))
        skip_blk = int(pm_md.get("skip_mask_block", 0))
        act_blk_f = max(1e-3, min(1.0, float(pm_md.get("active_block_frac", 1.0))))
        if skip_blk > 0 and (prog.k % skip_blk) == 0 and act_blk_f < 1.0 and not is_offload:
            mask_b = float(prog.batch * tm_c) * max(8.0, float(math.ceil((prog.k // skip_blk) / 64)) * 8.0)
            t_comp *= act_blk_f
            ab_tot = ab_tot * act_blk_f + mask_b
            l2_tot = l2_tot * act_blk_f
        ai, tot_b = (2.0 * min(prog.m, bm) * bn * bk) / max(1.0, min(prog.m, bm) * bk * ab_eff + bn * bk * bb_eff), ab_tot + prog.batch * prog.m * prog.n * 2.0
        if l2_tot > 0.0 and not is_offload: t_dep_us = max(t_dep_us, (l2_tot / (max(1.0, sum(float(d.l2_bw_gbs) for d in node.dies) * wave_eff * occ_eff) * 1e9)) * 1e6)
    if is_offload:
        es_off = node.engine_spec("ane" if is_ane else "sme2")
        if es_off is None: return None
        eff_bw, l_us = max(1.0, node.total_dram_bw_gbs * node.mem_bw_efficiency * float(es_off.dram_bw_eff)), float(es_off.launch_alpha_us)
    else: eff_bw, l_us = max(1.0, node.total_dram_bw_gbs * node.mem_bw_efficiency * wave_eff * mem_occ_eff), node.launch_alpha_us
    t_mem = (tot_b / (eff_bw * 1e9)) * 1e6
    t_l2_ov = (0.15 * min(t_comp, t_dep_us)) if (apple_nax and has_c and not is_attn and not is_offload) else 0.0
    t_comb = (node.launch_alpha_us if sp > 1 else 0.0) if is_c2 else ((node.launch_alpha_us + (prog.batch * prog.m * prog.n * 8.0 * sp) / (eff_bw * 1e9) * 1e6) if sp > 1 else 0.0)
    x_die_b = (float(prog.batch) * float(prog.m) * float(prog.k) * ab_eff) if (has_c and not is_offload and node.die_fabric.coherence_domains > 1) else 0.0
    sync_c = solve_inter_die_overlap(node, t_comp_us=max(t_comp, t_mem), cross_die_bytes=x_die_b, grid_tgs=total_tgs, sram_bytes=sram_b, reg_pressure=float(est_regs) / max(1.0, float(cu.max_regs_per_thread)), spans_domains=(not is_offload))
    bits, base, shift, deg = solve_zero_conflict_swizzle(swz_row, cu.sram_banks, cu.sram_bank_width_bytes)
    pm_md_out = dict(prog.metadata)
    skip_blk_out = int(pm_md_out.get("skip_mask_block", 0)) if (has_c and not is_attn and not is_offload and int(pm_md_out.get("skip_mask_block", 0)) > 0 and (prog.k % max(1, int(pm_md_out.get("skip_mask_block", 0)))) == 0) else 0
    cb_s_out = int(codec_profile.codebook_space_s) if (exec_mode == "codebook_space" and codec_profile is not None) else 0
    cb_g_out = int(codec_profile.codebook_group_dim) if (exec_mode == "codebook_space" and codec_profile is not None) else 1
    tag = f"{lowering_isa.value}_{bm}x{bn}x{bk}_s{stages}_sg{num_subgroups}_sk{sp}{'_qreg' if q_in_regs else ''}{'_tgc' if use_tg_cache else ''}{f'_cb{cb_s_out}g{cb_g_out}' if cb_s_out > 0 else ''}{f'_sm{skip_blk_out}' if skip_blk_out > 0 else ''}"
    return ParetoTilePlan(tag, bm, bn, bk, stages, num_subgroups, sp, q_in_regs, bits, base, shift, sram_b, est_regs, active_tgs, total_tgs, round(ai, 2), round(l_us + max(t_comp, t_mem, t_dep_us) + t_l2_ov + t_comb + sync_c.t_inter_die_us, 3), _cu_supports_hw_oob_zero(cu), deg, exec_mode, lowering_isa, exec_cd, lut_b, warp_grid, vector_lanes, use_vec_4sg, sync_c, use_tg_cache, vec_pub, full_dv_resident, skip_blk_out, cb_s_out, cb_g_out)

def pass_select_pareto_tile_plans(prog: TileMonoidProgram, node: NodeArch, *, max_frontier: int = 6, measure_fn: Callable[[ParetoTilePlan], float] | None = None, engine_id: str | None = None) -> TileMonoidProgram:
    """Reflectively generate & prune tile plans for a given execution engine strictly from ``ComputeUnitArch``."""
    reject_dense_int8_materialization(prog)
    is_apple, mon, meta = is_apple_gpu_node(node), prog.monoid, dict(prog.metadata)
    has_c = any(isinstance(n, ContractNode) for n in prog.fold.body)
    is_fa_bwd = prog.kind in ("online_softmax_bwd", "flash_attn_bwd", "streaming_softmax_bwd") or ((prog.kind in ("online_softmax", "streaming_softmax") or mon.combine_kind == "online_softmax") and str(meta.get("ad_phase", "")).strip().lower() == "bwd")
    is_attn = (mon.requires_rescaling and mon.combine_kind == "online_softmax" and len(prog.inputs) >= 3) or (is_fa_bwd and len(prog.inputs) >= 3)
    is_c2 = (not has_c) and mon.alg_class == ALG_C2_INTERVAL and mon.combine_kind == "affine_scan"
    ac, skip_fwht = (prog.kv_codec if is_attn else prog.weight_codec), bool(meta.get("skip_fwht", False))
    cp = project_codec_physical_profile(ac, node, skip_fwht=skip_fwht, act_atom=(prog.inputs[0].primary_atom if (has_c and prog.inputs) else None), act_strata=(prog.inputs[0].domain.strata if (has_c and prog.inputs) else ()), k_dim=int(prog.k)) if ac is not None else None
    is_fp8 = has_c and prog.weight_codec is None and len(prog.inputs) >= 2 and prog.inputs[0].primary_atom is TensorAtom.FP8_E4M3 and prog.inputs[1].primary_atom is TensorAtom.FP8_E4M3
    req_eng, cands = (str(engine_id).strip().lower() if engine_id is not None else None), []
    add = lambda bm, bn, bk, st, nsg, qr, sp, mode, isa, tgc=False: (cands.append(p) if ((req_eng is None or isa_engine_id(isa) == req_eng) and (p := _evaluate_candidate_plan(prog, node, bm, bn, bk, st, nsg, qr, split_override=sp, exec_mode=mode, lowering_isa=isa, codec_profile=cp, use_tg_cache=tgc)) is not None) else None)
    if is_attn:
        dv = int(meta.get("D_v", 128))
        bqs, bkvs = ((32, 64, 128), (32, 64, 128)) if is_apple else ((64,), (64,) if is_fa_bwd else (32, 64))
        if prog.indirect_domain is not None and prog.indirect_domain.mode == "paged_kv":
            ps = max(1, int(prog.indirect_domain.page_size))
            bkvs = tuple(b for b in bkvs if (b % ps) == 0 or (ps % b) == 0) or ((ps, ps * 2) if ps >= 16 else bkvs)
        nax_attn = _is_apple_nax_attn_eligible(prog, node)
        if nax_attn:
            for bq, bkv in ((32, 32), (32, 64), (64, 32), (64, 64)):
                for sp in ((1, 2, 4, 8, 16) if bkv <= max(64, prog.k) else ()):
                    if sp == 1 or (prog.k >= sp * bkv and (prog.k % sp) == 0): add(bq, dv, bkv, 2, 4, False, sp, "mma", LoweringISA.APPLE_AIR_NAX_ATTN)
        if not nax_attn:
            sp_cands = (1,) if ((not is_apple) and is_fa_bwd) else (1, 2, 4, 8)
            for bq in bqs:
                for bkv in (b for b in bkvs if b <= max(64, prog.k)):
                    for st in ((2, 3) if is_apple else (1, 2, 3)):
                        for nsg in (4, 8):
                            for qr in (False, True):
                                for sp in sp_cands:
                                    if sp == 1 or prog.k >= sp * bkv: add(bq, dv, bkv, st, nsg, qr, sp, "mma", LoweringISA.APPLE_AIR_SIMT if is_apple else (LoweringISA.SM120_TC_SPLITKV_FA if sp > 1 else LoweringISA.SM120_TC_FA))
    elif is_c2:
        L_ext, nsg = max(1, int(prog.fold.domain_extent)), (1 if is_apple else 4)
        for sp in (1, 2, 4, 8, 16, 32):
            if sp == 1 or (L_ext // sp) >= 32: add(32, min(64, max(1, prog.n)), 64, 1, nsg, False, sp, "vector", (LoweringISA.APPLE_AIR_C2_CHUNKED if sp > 1 else LoweringISA.APPLE_AIR_SIMT) if is_apple else (LoweringISA.SM120_C2_CHUNKED if sp > 1 else LoweringISA.SM120_SIMT_JIT))
    elif not has_c:
        is_simt = prog.kind in _SIMT_TILE_KINDS
        tgc_opts = (False, True) if (is_simt and is_apple and str(meta.get("scale_mode", "")).strip().lower() == "per_row" and prog.kind in ("rms_norm", "pointwise", "repr_convert")) else (False,)
        for bm in ((1, 4, 16) if prog.kind in ("rms_norm", "rope") else (16, 32, 64)):
            for bk in ((min(64, max(1, prog.k)),) if is_simt else (32, 64, 128)):
                if is_simt or bk <= max(64, prog.k):
                    for st in ((1,) if is_simt else (1, 2)):
                        for nsg in (2, 4, 8):
                            for tgc in tgc_opts: add(bm, min(64, max(1, prog.n)), bk, st, nsg, False, 1 if is_simt else None, "vector", LoweringISA.APPLE_AIR_SIMT if is_apple else LoweringISA.SM120_SIMT_JIT, tgc)
    else:
        if is_apple:
            is_sp_moe = prog.indirect_domain is not None and str(prog.indirect_domain.mode) == "grouped_moe"
            eff_m_tile = int(math.ceil(float(max(1, int(prog.indirect_domain.ragged_extent.total_extent) or int(prog.m))) / float(max(1, min(int(prog.indirect_domain.group_count), int(meta.get("expected_active_groups", int(prog.m)))))))) if is_sp_moe else int(prog.m)
            mixed_sh = ((32, 32, 64, 1), (32, 64, 64, 2), (64, 32, 64, 2), (64, 64, 64, 4))
            big_sh = (*(((128, 64, 64, 4),) if eff_m_tile >= 128 else ()), *(((64, 128, 64, 4),) if prog.n >= 128 else ()), *(((128, 128, 64, 4),) if eff_m_tile >= 128 and prog.n >= 128 else ()))
            nax_sh = (*mixed_sh, *big_sh)
            fullk_sh = (((16, 32, 64, 1), (16, 32, 64, 2), (16, 32, 64, 4), (16, 64, 64, 2), (16, 64, 64, 4)) + nax_sh) if eff_m_tile <= 16 else nax_sh
            if _is_nax_contract_eligible(prog, node):
                for bm, bn, bk, nsg in fullk_sh: add(bm, bn, bk, 2, nsg, False, 1, "mma", LoweringISA.APPLE_AIR_NAX_GEMM)
            if _is_apple_nax_mixed_stratum_eligible(prog, node):
                for bm, bn, bk, nsg in mixed_sh: add(bm, bn, bk, 2, nsg, False, 1, "mma", LoweringISA.APPLE_AIR_NAX_GEMM)
            if prog.weight_codec is not None and not _program_has_non_trivial_epilogue(prog, allow_scalar_only=True, allowed_expr_kinds=("identity", "linear_epilogue", "grouped_moe_epilogue")):
                if (not is_sp_moe) and cp is not None and int(cp.codebook_space_s) > 0 and int(cp.codebook_space_s) < prog.n:
                    cb_cands = ((16, 128, 64, 4), (16, 256, 64, 4), (16, 512, 64, 4), (32, 128, 64, 4), (32, 256, 64, 4))
                    for bm, bn, bk, nsg in cb_cands:
                        if bn <= prog.n and (prog.n % bn) == 0:
                            add(bm, bn, bk, 2, nsg, False, 1, "codebook_space", LoweringISA.APPLE_AIR_NAX_GEMM)
                if cp is not None and cp.exec_codomain == "i8":
                    k_hi_g, mr_p = int(cp.k_hi), cp.mixed_radix_spec
                    is_direct_i8 = cp.is_direct_hw_i8 or cp.is_direct_hw_i4
                    if mr_p is not None:
                        mr_sh = ((32, 32, 64, 1), (32, 32, 64, 2), (32, 32, 64, 4), (32, 64, 64, 2), (32, 64, 64, 4), (64, 32, 64, 2), (64, 32, 64, 4), (64, 64, 64, 4))
                        for bm, bn, bk, nsg in mr_sh:
                            if (prog.n % (mr_p.col_pack * bn)) == 0:
                                add(bm, bn, bk, 2, nsg, False, 1, "mma", LoweringISA.APPLE_AIR_NAX_GEMM)
                    elif cp.fast_unpack_kind is not None:
                        raw_i8_sh = (((16, 32, 64, 1), (16, 32, 64, 2), (16, 32, 64, 4), (16, 64, 64, 2), (16, 64, 64, 4), (32, 32, 64, 2), (32, 32, 64, 4), (32, 64, 64, 2), (32, 64, 64, 4)) if eff_m_tile <= 16 else ((32, 32, 64, 2), (32, 32, 64, 4), (32, 64, 64, 2), (32, 64, 64, 4), (64, 32, 64, 2), (64, 32, 64, 4), (64, 64, 64, 2), (64, 64, 64, 4), *big_sh, *(((64, 64, 128, 4), (64, 32, 128, 4), *(((128, 64, 128, 4),) if eff_m_tile >= 128 else ())) if (not is_direct_i8) and ((int(prog.k) - k_hi_g) % 128) == 0 and k_hi_g == 0 else ())))
                        for bm, bn, bk, nsg in raw_i8_sh:
                            wg_sz = nsg * 32
                            if bm > wg_sz or bn > wg_sz or (k_hi_g > 0 and (not is_direct_i8) and bm * bn * 4 < 2 * bn * bk) or ((not is_direct_i8) and (((bn * (bk // 16)) % wg_sz) != 0 or (wg_sz % bn) != 0)): continue
                            add(bm, bn, bk, 2, nsg, False, 1, "mma", LoweringISA.APPLE_AIR_NAX_GEMM)
                    else:
                        gen_i8_sh = (((16, 32, 64, 2), (16, 32, 64, 4), (16, 64, 64, 2), (16, 64, 64, 4), (32, 32, 64, 4), (32, 64, 64, 4)) if eff_m_tile <= 16 else ((32, 32, 64, 2), (32, 32, 64, 4), (32, 64, 64, 2), (32, 64, 64, 4), (64, 32, 64, 2), (64, 32, 64, 4), (64, 64, 64, 2), (64, 64, 64, 4), *big_sh))
                        for bm, bn, bk, nsg in gen_i8_sh:
                            wg_sz = nsg * 32
                            if bm > wg_sz or bn > wg_sz or (bn % nsg) != 0 or (k_hi_g > 0 and bm * bn * 4 < 2 * bn * bk): continue
                            add(bm, bn, bk, 2, nsg, False, 1, "mma", LoweringISA.APPLE_AIR_NAX_GEMM)
                else:
                    for bm, bn, bk, nsg in (((16, 16, 64, 4), (16, 32, 64, 4), (16, 64, 64, 4)) if eff_m_tile <= 16 else ((32, 32, 64, 4), (32, 64, 64, 4), (64, 32, 64, 4), (64, 64, 64, 4))):
                        add(bm, bn, bk, 2, nsg, False, 1, "mma", LoweringISA.APPLE_AIR_NAX_GEMM)
            if _is_apple_offload_contract_eligible(prog, cp):
                w_bpe_ane = float(cp.bpe_bytes) if cp is not None else 2.0
                ane_fits = int(math.ceil(float(prog.k) * float(prog.n) * w_bpe_ane)) <= int(node.primary_die.ane_sram_bytes)
                for o_isa, obm, obn, otf in ((LoweringISA.APPLE_ANE, 128, 128, _apple_ane_tflops(node) if ane_fits else 0.0), (LoweringISA.APPLE_SME2, 32, 32, _apple_sme2_tflops(node))):
                    if otf > 0.0: add(obm, obn, 64, 1, 1, False, 1, "mma", o_isa)
        else:
            is_nvfp4_any = bool(cp is not None and cp.exec_codomain == "fp4") or (prog.weight_codec is None and len(prog.inputs) >= 2 and prog.inputs[0].primary_atom == TensorAtom.NVFP4_E2M1 and prog.inputs[1].primary_atom == TensorAtom.NVFP4_E2M1)
            mr_p_sm = cp.mixed_radix_spec if cp is not None else None
            sm120_128_sh = ((128, 128, 128, 3, 8), (128, 128, 128, 2, 8), (128, 64, 128, 3, 4), (128, 64, 128, 2, 4), (64, 128, 128, 3, 4), (64, 128, 128, 2, 4), (64, 64, 128, 3, 4), (64, 64, 128, 2, 4))
            sm120_sh = (*(sm120_128_sh if (is_nvfp4_any or mr_p_sm is not None) else ()), (64, 64, 32, 2, 4), (64, 64, 64, 2, 4), (64, 64, 64, 3, 4), (64, 128, 64, 2, 4), (64, 128, 64, 3, 4), (128, 64, 64, 3, 4), (128, 128, 64, 2, 8), (128, 128, 64, 3, 8))
            for bm, bn, bk, st, nsg in sm120_sh:
                if mr_p_sm is not None and (prog.n % max(1, int(mr_p_sm.col_pack))) != 0:
                    continue
                if (prog.weight_codec is None and not is_fp8 and not is_nvfp4_any) or bk == 64 or ((is_nvfp4_any or mr_p_sm is not None) and bk == 128):
                    min_sk_k = max(bk, int(mr_p_sm.k_window)) if mr_p_sm is not None else bk
                    for sp in (1, 2, 4, 8):
                        if sp == 1 or (prog.k >= sp * min_sk_k and (prog.k % (sp * bk)) == 0): add(bm, bn, bk, st, nsg, False, sp, "mma", LoweringISA.SM120_TC_JIT_SPLITK if sp > 1 else LoweringISA.SM120_TC_JIT_UNSPLIT)
    if not cands: raise ValueError(f"No feasible ParetoTilePlan for {prog.name!r} ({prog.kind}, {prog.m}x{prog.n}x{prog.k}, engine={req_eng!r}) on {node.sku_id!r}")
    cands.sort(key=lambda c: (c.est_us, -c.active_tgs_per_cu, -c.arithmetic_intensity))
    frontier: list[ParetoTilePlan] = []
    for c in cands:
        if len(frontier) >= max_frontier: break
        if not any((f.est_us <= c.est_us and f.active_tgs_per_cu >= c.active_tgs_per_cu and f.arithmetic_intensity >= c.arithmetic_intensity and f.split_factor <= c.split_factor) and (f.est_us < c.est_us or f.active_tgs_per_cu > c.active_tgs_per_cu or f.arithmetic_intensity > c.arithmetic_intensity or f.split_factor < c.split_factor) for f in frontier):
            frontier.append(c)
    if frontier:
        f0 = frontier[0]
        if f0.split_factor > 1 and not any(f.split_factor == 1 and f.exec_codomain == f0.exec_codomain for f in frontier):
            if (sp1 := next((c for c in cands if c.split_factor == 1 and c.exec_codomain == f0.exec_codomain), None)) is not None:
                frontier.append(sp1)
        if (f0.bn % 64) != 0 and not any((f.bn % 64) == 0 and f.exec_codomain == f0.exec_codomain for f in frontier):
            if (bn64 := next((c for c in cands if (c.bn % 64) == 0 and c.exec_codomain == f0.exec_codomain), None)) is not None:
                frontier.append(bn64)
    if measure_fn is not None and frontier:
        frontier = sorted((replace(c, est_us=round(float(measure_fn(c)), 3)) for c in frontier), key=lambda c: (c.est_us, -c.active_tgs_per_cu, -c.arithmetic_intensity))
    selected = frontier[0] if frontier else None
    return replace(prog, pareto_frontier=tuple(frontier), selected_plan=selected)

# 6. Collectives, Pipeline Driver, Adjoint Functor, & Machine Backends

def compile_tile_monoid_program(prog: TileMonoidProgram, node: NodeArch, *, measure_fn: Callable[[ParetoTilePlan], float] | None = None, collective: ClusterCollectiveSpec | None = None, fabric: InterconnectFabric | None = None, participants: Sequence[Placement] | None = None, engine_id: str | None = None) -> TileMonoidProgram:
    p = pass_elaborate_uniformity_and_lifetimes(pass_solve_sram_swizzle(pass_split_affine_domains(pass_select_pareto_tile_plans(pass_elaborate_multi_stratum_domains(prog, node), node, measure_fn=measure_fn, engine_id=engine_id), node), node), node)
    return replace(p, arch_name=p.arch_name or node.sku_id, collective_spec=collective or p.collective_spec)

def _flip_params(params: tuple[tuple[str, Any], ...], flips: dict[str, dict[Any, Any]]) -> tuple[tuple[str, Any], ...]:
    return tuple((k, flips[k][v] if (k in flips and v in flips[k]) else (not v if (k == "transition_transpose" and isinstance(v, bool) and k in flips) else v)) for k, v in params)

def _transpose_last_two(layout: LayoutMorphism, fallback_shape: tuple[int, ...], atom: TensorAtom) -> LayoutMorphism:
    return layout.transpose(tuple(range(len(layout.shape) - 2)) + (len(layout.shape) - 1, len(layout.shape) - 2)) if len(layout.shape) >= 2 else _row_major_layout(fallback_shape, atom)

def adjoint_tile_monoid_program(prog: TileMonoidProgram) -> TileMonoidProgram:
    ind, mon = prog.indirect_domain, prog.monoid
    fl = {"direction": {"dispatch": "combine", "combine": "dispatch", "forward": "backward", "backward": "forward"}, "ep_direction": {"dispatch": "combine", "combine": "dispatch"}, "index_map_kind": {"gather": "scatter", "scatter": "gather"}, "gather_scatter_mode": {"gather_gemm_scatter": "scatter_gemm_gather_bwd", "scatter_gemm_gather_bwd": "gather_gemm_scatter"}}
    clear_sched: dict[str, Any] = dict(uniform_values=(), lane_values=(), async_schedule=(), alias_slices=(), sram_layouts=(), pareto_frontier=(), selected_plan=None, collective_schedule=(), fabric_schedule=None, est_exposed_comm_us=0.0)
    if ind is not None and ind.mode == "ragged_ep":
        is_d, n_in, n_out = (ind.direction == "dispatch"), (prog.epilogue.out_type or prog.inputs[0]), (prog.inputs[0] if prog.inputs else prog.epilogue.out_type)
        nm = int(n_out.shape[0]) if (n_out and n_out.shape) else prog.m
        nb = tuple(replace(n, src_name=n_in.name, expr_kind="ep_combine" if is_d else "ep_dispatch", params=_flip_params(n.params, fl)) if isinstance(n, MapCoordNode) else n for n in prog.fold.body)
        return replace(prog, kind="ragged_ep_combine" if is_d else "ragged_ep_dispatch", m=nm, inputs=(n_in,), fold=replace(prog.fold, monoid=sum_monoid(nm, prog.n), body=nb), epilogue=replace(prog.epilogue, expr_kind="ep_combine_reduce" if is_d else "ep_dispatch_pack", params=_flip_params(prog.epilogue.params, fl), out_type=n_out), metadata=_flip_params(prog.metadata, fl), indirect_domain=replace(ind, gather_indices_buf=ind.scatter_indices_buf, scatter_indices_buf=ind.gather_indices_buf, direction="combine" if is_d else "dispatch"), **clear_sched)
    if ind is not None and ind.mode == "grouped_moe":
        is_f, nn, nk = (ind.direction == "forward"), int(prog.k), int(prog.n)
        t_in, t_out, wo = (prog.epilogue.out_type or prog.inputs[0]), prog.inputs[0], (prog.inputs[1] if len(prog.inputs) > 1 else prog.inputs[0])
        t_w = TensorType(wo.name, (prog.batch, nn, nk), wo.domain, _transpose_last_two(wo.layout, (prog.batch, nn, nk), wo.primary_atom), wo.uniformity)
        nb = tuple(replace(n, lhs=t_in, rhs=t_w, m=prog.m, n=nn, k=nk, stratum_ops=()) if isinstance(n, ContractNode) else replace(n, params=_flip_params(n.params, fl), guard=AffineGuard.bounds(nk)) for n in prog.fold.body)
        md = dict(_flip_params(prog.metadata, fl))
        md.update({"adjoint_of": "grouped_moe", "grad_roles": ("dX_scatter_add", "dW_grouped")}) if is_f else (md.pop("adjoint_of", None), md.pop("grad_roles", None))
        return replace(prog, kind="grouped_moe_bwd" if is_f else "grouped_moe", n=nn, k=nk, inputs=(t_in, t_w), fold=replace(prog.fold, domain_extent=nk, monoid=sum_monoid(prog.m, nn), body=nb), epilogue=replace(prog.epilogue, expr_kind="grouped_moe_bwd_scatter_add" if is_f else "grouped_moe_epilogue", params=_flip_params(prog.epilogue.params, fl), out_type=t_out), metadata=tuple(md.items()), indirect_domain=replace(ind, gather_indices_buf=ind.scatter_indices_buf, scatter_indices_buf=ind.gather_indices_buf, direction="backward" if is_f else "forward"), **clear_sched)
    if mon.alg_class == ALG_C2_INTERVAL or mon.combine_kind in ("affine_scan", "matrix_scan"):
        df = {"direction": {"forward": "reverse", "reverse": "forward"}, "scan_direction": {"forward": "reverse", "reverse": "forward"}, "transition_transpose": {}}
        nb = tuple(replace(n, params=_flip_params(n.params, df)) if isinstance(n, MapCoordNode) else n for n in prog.fold.body)
        ml = list(_flip_params(prog.metadata, df)) + ([] if any(k == "scan_direction" for k, _ in prog.metadata) else [("scan_direction", "reverse")])
        return replace(prog, fold=replace(prog.fold, body=nb), epilogue=replace(prog.epilogue, params=_flip_params(prog.epilogue.params, df)), metadata=tuple(ml), **clear_sched)
    if mon.combine_kind == "online_softmax":
        nf, nc, md = replace(prog.fold, monoid=sum_monoid(prog.m, prog.n)), (replace(prog.collective_spec, alg_op=ALGEBRA_REGISTRY[RED_SUM_F32]) if prog.collective_spec else None), dict(prog.metadata)
        if ind is not None and ind.mode == "paged_kv":
            md.update({"adjoint_of": "paged_kv_online_softmax", "grad_roles": ("dQ_c0_add", "dK_dV_indirect_scatter_add"), "indirect_scatter_buf": ind.page_table_buf})
            ep_p = {**dict(prog.epilogue.params), "page_table_buf": ind.page_table_buf, "page_size": int(ind.page_size), "scatter_add_dkv": True}
            return replace(prog, kind="paged_attention_bwd_c0", fold=nf, epilogue=replace(prog.epilogue, inputs=("acc_dq", "acc_dk_scatter", "acc_dv_scatter"), expr_kind="paged_softmax_bwd_dq_dkv_scatter_add", params=tuple(ep_p.items())), collective_spec=nc, metadata=tuple(md.items()), indirect_domain=replace(ind, scatter_indices_buf=ind.page_table_buf, direction="backward"), **clear_sched)
        md.update({"adjoint_of": "c1_online_softmax", "grad_roles": ("dQ", "dK_dV")})
        return replace(prog, kind="softmax_bwd_c0", fold=nf, epilogue=replace(prog.epilogue, inputs=("acc_dq", "acc_dk", "acc_dv"), expr_kind="softmax_bwd_dq_dkv"), collective_spec=nc, metadata=tuple(md.items()), **clear_sched)
    has_stale = bool(prog.selected_plan is not None or prog.pareto_frontier or prog.sram_layouts or prog.uniform_values or prog.lane_values or prog.async_schedule or prog.alias_slices or prog.collective_schedule or prog.fabric_schedule is not None or prog.est_exposed_comm_us != 0.0)
    return replace(prog, **clear_sched) if has_stale else prog

def derive_row_reduce_xor_masks_from_morphism(warp_size: int, mma_morphism_fn: Callable[[int], tuple[tuple[int, int], ...]]) -> tuple[int, ...]:
    r2l: dict[int, set[int]] = {}
    for lane in range(warp_size):
        for r, _ in mma_morphism_fn(lane): r2l.setdefault(r, set()).add(lane)
    if not r2l: return ()
    sample, masks, bit = next(iter(r2l.values())), [], 1
    while bit < warp_size:
        if all((l ^ bit) in sample for l in sample): masks.append(bit)
        bit <<= 1
    return tuple(masks)

def _dominant_mma_spec(prog: TileMonoidProgram, node: NodeArch) -> MmaUnitSpec:
    best = max(((s.col_extent, s.mma_spec) for it in prog.fold.body if isinstance(it, ContractNode) for s in it.stratum_ops if s.mma_spec is not None), default=None, key=lambda x: x[0])
    return best[1] if best is not None else node.primary_cu.mma_units[0]

def _lower_plan_desc(backend: Any, prog: TileMonoidProgram, bname: str, sg_key: str, tma_oob: bool) -> dict[str, Any]:
    if (plan := prog.selected_plan) is None: raise ValueError("TileMonoidProgram must be elaborated before lowering")
    from .codec_algebra import codec_expr_tag
    return {
        "backend": bname, "exec_mode": plan.exec_mode, "way_tag": plan.way_tag, "bm": plan.bm, "bn": plan.bn, "bk": plan.bk, "stages": plan.stages, sg_key: plan.num_subgroups,
        "threads": plan.num_subgroups * backend.node.primary_cu.warp_size, "split_factor": plan.split_factor, "requires_combine": plan.split_factor > 1,
        "swizzle_bits": plan.swizzle_bits, "uses_tma_oob_zero": tma_oob and plan.uses_hw_oob_zero, "row_reduce_xor_masks": backend.derive_row_reduce_xor_masks(_dominant_mma_spec(prog, backend.node)),
        "domain_partitions": prog.fold.domain_partitions, "sram_bytes": plan.sram_bytes, "collective_ops": len(prog.collective_schedule),
        "collective_wire_codec": codec_expr_tag(prog.collective_spec.codec) if prog.collective_spec else "none", "est_exposed_comm_us": prog.est_exposed_comm_us,
        "indirect_mode": prog.indirect_domain.mode if prog.indirect_domain is not None else "dense",
    }

@dataclass(frozen=True)
class SM120TileBackend:
    node: NodeArch = RTX_5090_NODE
    def mma_morphism(self, spec: MmaUnitSpec, lane_id: int) -> tuple[tuple[int, int], ...]:
        g, t, rh, cs = lane_id // 4, lane_id % 4, max(1, int(spec.tile_m) // 2), max(1, int(spec.tile_n) // 4)
        return tuple((r, t * cs + c) for r in (g, g + rh) for c in range(cs))
    def derive_row_reduce_xor_masks(self, spec: MmaUnitSpec) -> tuple[int, ...]: return derive_row_reduce_xor_masks_from_morphism(self.node.primary_cu.warp_size, lambda l: self.mma_morphism(spec, l))
    def lower_plan_descriptor(self, prog: TileMonoidProgram) -> dict[str, Any]: return _lower_plan_desc(self, prog, "cuda_sm120", "num_warps", True)

@dataclass(frozen=True)
class AppleAirTileBackend:
    node: NodeArch = M5_MAX_NODE
    def mma_morphism(self, spec: MmaUnitSpec, lane_id: int) -> tuple[tuple[int, int], ...]:
        r, c, rs = lane_id // 8, lane_id % 8, max(1, int(spec.tile_m) // 2)
        return ((r, c), (r + rs, c))
    def derive_row_reduce_xor_masks(self, spec: MmaUnitSpec) -> tuple[int, ...]: return derive_row_reduce_xor_masks_from_morphism(self.node.primary_cu.warp_size, lambda l: self.mma_morphism(spec, l))
    def lower_plan_descriptor(self, prog: TileMonoidProgram) -> dict[str, Any]: return _lower_plan_desc(self, prog, "metal_air", "nsg", False)

__all__ = [
    "AS5_METAL4_TILE_ALGEBRA", "AffineGuard", "AliasSlice", "AppleAirTileBackend", "AsyncOp", "CanonicalEpiloguePlan",
    "ClusterCollectiveSpec", "CodecPhysicalProfile", "CodecStratumProfile", "CollectiveOp", "CollectiveStageToken", "ContractNode", "DomainPartition", "DualViewPayloadMorphism",
    "EpilogueNode", "FpContract", "HardwareTileAlgebra", "IndirectTileDomain", "InterconnectFabric", "InterconnectLink",
    "LayoutMorphism", "LinearTypestateError", "LoweringISA", "MapCoordNode", "MixedRadixSpec", "MonoidFoldNode", "MonoidSpec",
    "OrthoTransformKind", "ParetoTilePlan", "Placement", "RaggedExtent", "RowOpKind", "SM120TileBackend", "SM120_TILE_ALGEBRA",
    "SplitReductionPlan", "StratumMmaOp", "StratumPackKind", "SyncDomain", "TB5_MESH0_RDMA_LINK", "TensorType",
    "TileMonoidProgram", "TileOpExpr", "TileRegion", "TileStageToken", "TileTransferEdge",
    "TransferMechanism", "Uniformity",
    "adjoint_tile_monoid_program", "adjoint_tile_transfer_edge",
    "affine_scan_monoid", "compile_tile_monoid_program", "derive_row_reduce_xor_masks_from_morphism", "factorize_matmul_dims",
    "gumbel_max_monoid", "ir_ortho", "ir_pack", "ir_row_op", "ir_source", "is_apple_gpu_node", "lift_affine_scan_to_tile_ir",
    "lift_contract_to_tile_ir", "lift_matrix_scan_to_tile_ir", "lift_paged_attention_to_tile_ir", "lift_pointwise_to_tile_ir",
    "lift_recurrent_carry_to_tile_ir", "lift_repr_convert_to_tile_ir", "lift_rms_norm_to_tile_ir", "lift_rope_to_tile_ir",
    "lift_streaming_softmax_to_tile_ir", "lift_welford_to_tile_ir", "matrix_scan_monoid", "online_lse_monoid",
    "online_softmax_monoid", "pass_elaborate_multi_stratum_domains", "pass_elaborate_uniformity_and_lifetimes",
    "pass_select_pareto_tile_plans", "pass_solve_sram_swizzle", "pass_split_affine_domains",
    "pass_split_reduction_axis", "project_codec_physical_profile", "reject_dense_int8_materialization", "resolve_canonical_epilogue", "solve_zero_conflict_swizzle", "sparse_tile_max_tasks", "sum_monoid",
    "tile_algebra_for_target", "tile_quantum_for_op", "verify_disjoint_aliases", "verify_linear_collective_tokens",
    "verify_linear_tokens", "welford_monoid",
]
