"""Canonical Typed Contraction, Domain, & Online-Monoid Descriptor Library for ``MeshIRGraph``.

Provides purely geometric, domain-typed descriptors shared uniformly across all PyTorch
contraction operations (``aten::mm``, ``aten::bmm``, ``aten::matmul``, ``aten::linear``,
and frontend-desugared ``aten::einsum``) with zero frontend syntax strings in the IR:
  - ``TensorAtom``, ``StratumSpec``, ``MixedTensorDomain``: uniform & BlockSplit domains.
  - ``EpilogueSpec``: composable cooperative-tensor epilogue DAG.
  - ``TensorContract``: strided batched 2D tensor contraction
    ``O[B, M, N] = scale_a * sum_K A[B, M, K] * B[B, K, N] + scale_b * C[B, M, N]``.
  - ``StreamingSoftmaxContract`` / ``StreamingSoftmaxSchedule``: online-monoid FlashAttention
    derived algebraically from any ``C1(Q, K) -> softmax(L) -> C2(P, V)`` chain.
  - ``DualContractionActSpec``, ``ChunkedOnlineLSEContract``, ``StateUpdateContract``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace as _dc_replace
from enum import IntEnum
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple


class TensorAtom(IntEnum):
    """Canonical library storage / literal-MMA atom within a uniform or mixed-stratum tensor."""
    BF16 = 0
    FP8_E4M3 = 2
    INT8_SYM = 3
    INT4_SYM = 4
    NVFP4_E2M1 = 5
    FP32 = 6
    ZERO = 7
    STREAM_LUT_I8 = 8


def validate_library_compute_atom(atom: Any) -> TensorAtom:
    """Validate that a compute atom is a canonical library dtype (rejects FP16)."""
    if isinstance(atom, TensorAtom):
        return atom
    if isinstance(atom, str) and atom.strip().lower() in ("fp16", "float16", "half", "f16"):
        raise ValueError(
            "FP16 is not a canonical mesh_compiler library compute dtype; "
            "use BF16 or FP8_E4M3 with FP32 accumulation"
        )
    if isinstance(atom, int) and atom == 1:
        raise ValueError(
            "FP16 (atom=1) is not a canonical mesh_compiler library compute dtype; "
            "use BF16 or FP8_E4M3 with FP32 accumulation"
        )
    return TensorAtom(atom)


@dataclass(frozen=True)
class StratumSpec:
    """One codec/scale stratum inside a single logical tensor (supports BlockSplit / intra-tensor mixed codecs).

    Defaults to ``TensorAtom.STREAM_LUT_I8`` (bottom-of-lattice 2@4 SRAM-LUT -> INT@INT honest default)
    rather than silent ``BF16``.
    """
    col_start: int
    col_extent: int
    atom: TensorAtom = TensorAtom.STREAM_LUT_I8
    scale_group: int = -1  # 0=unscaled, -1=per-row f32, 16=nvfp4 blk16, 32=blk32, 64=blk64
    basis: str = "fwht64"  # "id" or "fwht64"
    buf_slot: int = 0
    scale_slot: int = -1
    codec_expr: Any = None


@dataclass(frozen=True)
class AlgebraicContract:
    """Representation-opaque bilinear contraction ``O[B, M, N] = A[B, M, K] @ B[B, N, K]^T``.

    Structurally carries ZERO ``TensorAtom``, ``buf_slot``, or ``scale_slot`` fields.
    """
    M: int
    N: int
    K: int
    B: int = 1
    scale_a: float = 1.0
    scale_b: float = 0.0
    has_bias: bool = False
    has_residual: bool = False
    layer_idx: int = 0


@dataclass(frozen=True)
class MixedTensorDomain:
    """Universal tensor domain covering uniform BF16/FP8/INT8/INT4/NVFP4 AND intra-tensor mixed strata."""
    strata: Tuple[StratumSpec, ...] = field(default_factory=tuple)
    perm_indices: Tuple[int, ...] = ()
    k_raw: int = 0

    @staticmethod
    def uniform(
        extent: int,
        atom: TensorAtom = TensorAtom.STREAM_LUT_I8,
        *,
        scale_group: int = 0,
        basis: str = "id",
        buf_slot: int = 0,
        scale_slot: int = -1,
        perm_indices: Tuple[int, ...] = (),
        k_raw: int = 0,
        codec_expr: Any = None,
    ) -> "MixedTensorDomain":
        ext = int(extent)
        return MixedTensorDomain(
            strata=(
                StratumSpec(
                    col_start=0,
                    col_extent=ext,
                    atom=atom,
                    scale_group=int(scale_group),
                    basis=basis,
                    buf_slot=int(buf_slot),
                    scale_slot=int(scale_slot),
                    codec_expr=codec_expr,
                ),
            ),
            perm_indices=tuple(int(i) for i in perm_indices),
            k_raw=int(k_raw) if k_raw > 0 else ext,
        )

    @property
    def k_pad(self) -> int:
        return sum(int(s.col_extent) for s in self.strata)

    @property
    def effective_k_raw(self) -> int:
        return int(self.k_raw) if self.k_raw > 0 else self.k_pad

    @property
    def has_perm(self) -> bool:
        return bool(self.perm_indices)

    @property
    def is_uniform(self) -> bool:
        return len(self.strata) <= 1

    @property
    def is_uniform_bf16(self) -> bool:
        return len(self.strata) == 1 and self.strata[0].atom == TensorAtom.BF16

    @property
    def primary_atom(self) -> TensorAtom:
        return self.strata[0].atom if self.strata else TensorAtom.STREAM_LUT_I8

    def mma_flavor(self, other: "MixedTensorDomain") -> str:
        if not self.is_uniform or not other.is_uniform:
            return "mixed_strata"
        a, b = self.primary_atom, other.primary_atom
        if a == TensorAtom.ZERO or b == TensorAtom.ZERO:
            return "zero_elided"
        if a == TensorAtom.STREAM_LUT_I8 or b == TensorAtom.STREAM_LUT_I8:
            return "2@4_lut_i8_nax"
        if a == TensorAtom.BF16 and b == TensorAtom.BF16:
            return "16@16_bf16"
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

    def to_codec_expr(self) -> Any:
        """Convert this ``MixedTensorDomain`` losslessly into a canonical ``CodecExpr``."""
        from .codec_algebra import (
            ATOM_FP4_E2M1, ATOM_FP8_E4M3, ATOM_FP32, ATOM_INT4, ATOM_INT8,
            ATOM_WIRE_BF16, ATOM_ZERO, DEFAULT_MINIMAL_WEIGHT_CODEC,
            BlockSplitSum, BlockStratum, CodecExpr, OrthoWrap, StreamLutCode,
        )
        from .codec_registry import RAD_FWHT64_BASIS

        atom_map: dict[TensorAtom, CodecExpr] = {
            TensorAtom.BF16: ATOM_WIRE_BF16,
            TensorAtom.FP8_E4M3: ATOM_FP8_E4M3,
            TensorAtom.INT8_SYM: ATOM_INT8,
            TensorAtom.INT4_SYM: ATOM_INT4,
            TensorAtom.NVFP4_E2M1: ATOM_FP4_E2M1,
            TensorAtom.FP32: ATOM_FP32,
            TensorAtom.ZERO: ATOM_ZERO,
            TensorAtom.STREAM_LUT_I8: StreamLutCode(bits_per_index=2, codebook_codomain="int8"),
        }

        def _s_expr(s: StratumSpec) -> Any:
            if s.codec_expr is not None:
                return s.codec_expr
            leaf = atom_map.get(s.atom, DEFAULT_MINIMAL_WEIGHT_CODEC)
            return OrthoWrap(RAD_FWHT64_BASIS, leaf) if s.basis == "fwht64" else leaf

        if not self.strata:
            return DEFAULT_MINIMAL_WEIGHT_CODEC
        if len(self.strata) == 1 and not self.perm_indices:
            return _s_expr(self.strata[0])
        return BlockSplitSum(
            strata=tuple(BlockStratum(f"s{i}", int(s.col_extent), _s_expr(s)) for i, s in enumerate(self.strata)),
            perm_indices=self.perm_indices,
            k_total=self.k_pad,
        )

    @classmethod
    def from_codec_expr(cls, expr: Any, k_total: int) -> "MixedTensorDomain":
        """Project any ``CodecExpr`` losslessly into ``MixedTensorDomain`` (zero silent BF16 fallback)."""
        from .codec_algebra import (
            AtomKind, BlockSplitSum, CodecAtom, SparseOutlierSplit,
            StreamLutCode, WireCodecExpr, unwrap_codec_transforms,
        )

        kind_map = {
            AtomKind.BF16: (TensorAtom.BF16, 0),
            AtomKind.FP8_E4M3: (TensorAtom.FP8_E4M3, -1),
            AtomKind.INT8: (TensorAtom.INT8_SYM, -1),
            AtomKind.INT4: (TensorAtom.INT4_SYM, -1),
            AtomKind.FP4_E2M1: (TensorAtom.NVFP4_E2M1, 16),
            AtomKind.FP32: (TensorAtom.FP32, 0),
            AtomKind.ZERO: (TensorAtom.ZERO, 0),
            AtomKind.STREAM_LUT_I8: (TensorAtom.STREAM_LUT_I8, -1),
        }

        def _unwrap(e: Any) -> Tuple[TensorAtom, int, str]:
            basis = "id"
            cur = e
            while True:
                unwrapped = unwrap_codec_transforms(cur)
                if any(b.is_hadamard for b in unwrapped.ortho_bases):
                    basis = "fwht64"
                cur = unwrapped.core
                if isinstance(cur, WireCodecExpr):
                    cur = cur.payload
                elif isinstance(cur, SparseOutlierSplit):
                    cur = cur.bulk
                else:
                    break
            if isinstance(cur, StreamLutCode):
                return TensorAtom.STREAM_LUT_I8, -1, basis
            if isinstance(cur, CodecAtom) and cur.kind in kind_map:
                at, sg = kind_map[cur.kind]
                return at, sg, basis
            return TensorAtom.STREAM_LUT_I8, -1, basis

        if isinstance(expr, BlockSplitSum):
            specs: List[StratumSpec] = []
            col = 0
            for idx, bs in enumerate(expr.strata):
                if bs.width <= 0:
                    continue
                at, sg, bas = _unwrap(bs.codec)
                specs.append(
                    StratumSpec(
                        col,
                        int(bs.width),
                        at,
                        sg,
                        bas,
                        buf_slot=idx,
                        scale_slot=2 if idx > 0 else -1,
                        codec_expr=bs.codec,
                    )
                )
                col += int(bs.width)
            return cls(tuple(specs), perm_indices=tuple(int(i) for i in expr.perm_indices), k_raw=int(k_total))
        at, sg, bas = _unwrap(expr)
        return cls.uniform(int(k_total), at, scale_group=sg, basis=bas, codec_expr=expr)


@dataclass(frozen=True)
class StreamingSoftmaxSchedule:
    """Unified FlashAttention-4-grade IR schedule lowered identically to Apple AIR and SM120 SASS."""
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
    p_quant_atom: TensorAtom = TensorAtom.BF16
    split_kv: int = 1
    swizzle_bits: int = 3
    tile_program: Any = None

    @property
    def log2e(self) -> float:
        return 1.4426950408889634


_ATOM_BPE: Dict[TensorAtom, float] = {
    TensorAtom.BF16: 16.0,
    TensorAtom.FP8_E4M3: 8.25,
    TensorAtom.INT8_SYM: 8.25,
    TensorAtom.INT4_SYM: 4.25,
    TensorAtom.NVFP4_E2M1: 4.5,
    TensorAtom.FP32: 32.0,
}


def row_major_strides(shape: Sequence[int]) -> Tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= int(shape[i])
    return tuple(strides)


@dataclass(frozen=True)
class EpilogueSpec:
    """Composable elementwise epilogue fused directly into cooperative-tensor store."""
    scale: float = 1.0
    accum_out: bool = False
    softcap: float = 0.0
    act: str = ""  # "", "silu", "gelu", "relu", "tanh"
    sym_upper_mirror: bool = False
    accum_src: Optional[str] = None
    scale_a: float = 1.0
    scale_b: float = 0.0
    debias_scheme: str = "none"

    @property
    def is_identity(self) -> bool:
        return (
            self.scale == 1.0
            and not self.accum_out
            and self.softcap == 0.0
            and self.act == ""
            and not self.sym_upper_mirror
            and self.accum_src is None
            and self.scale_a == 1.0
            and self.scale_b == 0.0
            and self.debias_scheme == "none"
        )

    def tag(self) -> str:
        parts: List[str] = []
        if self.accum_out:
            parts.append("acc")
        if self.sym_upper_mirror:
            parts.append("sym")
        if self.scale != 1.0:
            parts.append(f"sc{abs(hash(round(self.scale, 6))) % 100000}")
        if self.scale_a != 1.0 or self.scale_b != 0.0:
            parts.append(f"ab{abs(hash((round(self.scale_a, 6), round(self.scale_b, 6)))) % 100000}")
        if self.softcap != 0.0:
            parts.append(f"cap{abs(hash(round(self.softcap, 6))) % 100000}")
        if self.act:
            parts.append(self.act)
        if self.debias_scheme != "none":
            parts.append(self.debias_scheme)
        return "_".join(parts) if parts else "id"


@dataclass(frozen=True)
class TensorContract:
    """Canonical strided batched 2D tensor contraction shared uniformly by all contraction ops.

    Represents:
        O[b, m, n] = scale_a * sum_{k=0..K-1} A[b, m, k] * B[b, k, n] + scale_b * C[b, m, n]
    with exact element strides in A, B, and O (zero-copy for arbitrary transposes,
    interleaved BSHD/BHSD layouts, symmetric upper-triangle mirror, and GQA broadcast
    dimensions where stride == 0). Contains ZERO frontend syntax strings.
    """
    a_shape: Tuple[int, ...]
    b_shape: Tuple[int, ...]
    out_shape: Tuple[int, ...]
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
    m_dims: Tuple[int, ...] = ()
    m_strides_a: Tuple[int, ...] = ()
    m_strides_o: Tuple[int, ...] = ()
    epilogue: EpilogueSpec = field(default_factory=EpilogueSpec)
    a_domain: Optional[MixedTensorDomain] = None
    b_domain: Optional[MixedTensorDomain] = None
    sym_upper_mirror: bool = False
    accum_src: Optional[str] = None
    scale_a: float = 1.0
    scale_b: float = 0.0
    debias_scheme: str = "none"
    compute_atom: TensorAtom = TensorAtom.BF16

    @property
    def total_batch(self) -> int:
        return math.prod(self.batch_dims) if self.batch_dims else 1

    @property
    def flops(self) -> int:
        base = 2 * self.total_batch * self.M * self.N * self.K
        return base // 2 if self.sym_upper_mirror else base

    @classmethod
    def from_matmul(
        cls,
        a_shape: Sequence[int],
        b_shape: Sequence[int],
        *,
        a_strides: Optional[Sequence[int]] = None,
        b_strides: Optional[Sequence[int]] = None,
        trans_a: bool = False,
        trans_b: bool = False,
        epilogue: Optional[EpilogueSpec] = None,
        a_domain: Optional[MixedTensorDomain] = None,
        b_domain: Optional[MixedTensorDomain] = None,
    ) -> "TensorContract":
        """Directly build a canonical ``TensorContract`` for ``mm`` / ``bmm`` / ``matmul`` / ``linear``."""
        sh_a = tuple(int(x) for x in a_shape)
        sh_b = tuple(int(x) for x in b_shape)
        if len(sh_a) < 2 or len(sh_b) < 2:
            raise ValueError(f"TensorContract.from_matmul requires rank >= 2, got {sh_a} x {sh_b}")
        st_a = tuple(int(x) for x in a_strides) if a_strides is not None else row_major_strides(sh_a)
        st_b = tuple(int(x) for x in b_strides) if b_strides is not None else row_major_strides(sh_b)

        if trans_a:
            k_a, m_dim = sh_a[-2], sh_a[-1]
            s_ak, s_am = st_a[-2], st_a[-1]
        else:
            m_dim, k_a = sh_a[-2], sh_a[-1]
            s_am, s_ak = st_a[-2], st_a[-1]

        if trans_b:
            n_dim, k_b = sh_b[-2], sh_b[-1]
            s_bn, s_bk = st_b[-2], st_b[-1]
        else:
            k_b, n_dim = sh_b[-2], sh_b[-1]
            s_bk, s_bn = st_b[-2], st_b[-1]

        if k_a != k_b:
            raise ValueError(f"Matmul K mismatch: A={sh_a} (K={k_a}) vs B={sh_b} (K={k_b})")

        ba_sh, ba_st = sh_a[:-2], st_a[:-2]
        bb_sh, bb_st = sh_b[:-2], st_b[:-2]
        nb = max(len(ba_sh), len(bb_sh))
        pa_sh = (1,) * (nb - len(ba_sh)) + ba_sh
        pa_st = (0,) * (nb - len(ba_st)) + ba_st
        pb_sh = (1,) * (nb - len(bb_sh)) + bb_sh
        pb_st = (0,) * (nb - len(bb_st)) + bb_st

        b_dims: List[int] = []
        b_st_a: List[int] = []
        b_st_b: List[int] = []
        for da, sa_i, db, sb_i in zip(pa_sh, pa_st, pb_sh, pb_st):
            if da != db and da != 1 and db != 1:
                raise ValueError(f"Incompatible batch dims {ba_sh} vs {bb_sh}")
            b_dims.append(max(da, db))
            b_st_a.append(sa_i if da > 1 else 0)
            b_st_b.append(sb_i if db > 1 else 0)

        out_shape = tuple(b_dims) + (m_dim, n_dim)
        out_st = row_major_strides(out_shape)
        eff_ta = (s_am == 1 and s_ak != 1) if (m_dim > 1 and k_a > 1) else False
        eff_tb = (s_bk == 1 and s_bn != 1) if (n_dim > 1 and k_b > 1) else (s_bk <= s_bn)
        ep = epilogue or EpilogueSpec()
        return cls(
            a_shape=sh_a,
            b_shape=sh_b,
            out_shape=out_shape,
            batch_dims=tuple(b_dims),
            batch_strides_a=tuple(b_st_a),
            batch_strides_b=tuple(b_st_b),
            batch_strides_o=out_st[:-2],
            M=m_dim,
            N=n_dim,
            K=k_a,
            stride_a_m=s_am if m_dim > 1 else k_a,
            stride_a_k=s_ak if k_a > 1 else 1,
            stride_b_k=s_bk if k_b > 1 else 1,
            stride_b_n=s_bn if n_dim > 1 else k_b,
            stride_o_m=out_st[-2] if m_dim > 1 else n_dim,
            stride_o_n=out_st[-1] if n_dim > 1 else 1,
            trans_a=eff_ta,
            trans_b=eff_tb,
            m_dims=(m_dim,),
            m_strides_a=(s_am if m_dim > 1 else k_a,),
            m_strides_o=(out_st[-2] if m_dim > 1 else n_dim,),
            epilogue=ep,
            a_domain=a_domain,
            b_domain=b_domain,
            sym_upper_mirror=ep.sym_upper_mirror,
            accum_src=ep.accum_src,
            scale_a=ep.scale_a,
            scale_b=ep.scale_b,
            debias_scheme=ep.debias_scheme,
        )


def _resolve_node_arch(target: str, abi_version: int, node_arch: Any = None) -> Any:
    """Resolve ``NodeArch`` from ``hardware_model.py`` (single source of physical hardware truth)."""
    from .hardware_model import M4_PRO_NODE, M5_ULTRA_NODE, NodeArch, RTX_5090_NODE, get_node_arch

    if isinstance(node_arch, NodeArch):
        return node_arch
    if isinstance(node_arch, str) and node_arch.strip():
        try:
            return get_node_arch(node_arch)
        except KeyError:
            pass
    if target == "sm120_sass":
        return RTX_5090_NODE
    return M4_PRO_NODE if int(abi_version) < 2 else M5_ULTRA_NODE


def _stratum_hw_operand(atom_a: TensorAtom, atom_b: TensorAtom) -> Any:
    from .hardware_model import HwOperand

    if atom_a == TensorAtom.NVFP4_E2M1 and atom_b == TensorAtom.NVFP4_E2M1:
        return HwOperand.FP4
    if atom_a == TensorAtom.FP8_E4M3 and atom_b == TensorAtom.FP8_E4M3:
        return HwOperand.FP8
    if atom_a in (TensorAtom.INT8_SYM, TensorAtom.INT4_SYM) and atom_b in (TensorAtom.INT8_SYM, TensorAtom.INT4_SYM):
        return HwOperand.I8
    return HwOperand.BF16


def _estimate_fused_gemm_us(
    node: Any,
    M: int,
    N: int,
    a_dom: MixedTensorDomain,
    b_dom: MixedTensorDomain,
    *,
    dynamic_b: bool = False,
) -> float:
    """Unified ``TileMonoidProgram`` + ``NodeArch`` latency (us) for a contraction + dynamic pack."""
    from .tile_monoid_ir import compile_tile_monoid_program, lift_contract_to_tile_ir

    k_tot = max(1, int(a_dom.k_pad))
    ec = TensorContract.from_matmul(
        (int(M), k_tot),
        (int(N), k_tot),
        trans_b=True,
        a_domain=a_dom,
        b_domain=b_dom,
    )
    prog = compile_tile_monoid_program(lift_contract_to_tile_ir(ec), node)
    assert prog.selected_plan is not None
    eff_bw = max(node.total_dram_bw_gbs * node.mem_bw_efficiency, 1.0)
    t_pack = 0.0
    if not a_dom.is_uniform_bf16 or a_dom.has_perm or a_dom.k_pad != a_dom.effective_k_raw:
        a_out_bpe = sum(int(s.col_extent) * _ATOM_BPE[s.atom] for s in a_dom.strata) / max(1, a_dom.k_pad)
        pack_rows = float(M + (N if dynamic_b else 0))
        pack_bytes = pack_rows * float(a_dom.k_pad) * (16.0 + a_out_bpe) / 8.0
        t_pack = node.launch_alpha_us + (pack_bytes / (eff_bw * 1e9)) * 1e6
    t_strata = 0.35 * max(0, len(a_dom.strata) - 1)
    return float(prog.selected_plan.est_us) + t_pack + t_strata


def _eval_domain_snr(dom: MixedTensorDomain, raw_energies: Sequence[float]) -> float:
    """Evaluate exact ``CodecExpr`` composite SNR (dB) with per-row crest-factor distortion."""
    from .codec_algebra import evaluate_operator_moments

    expr = dom.to_codec_expr()
    e_use = raw_energies[: len(dom.perm_indices)] if dom.perm_indices else raw_energies
    if not e_use or not dom.strata:
        return float(evaluate_operator_moments(expr, channel_energies=e_use).snr_db)

    # Order channel energies into stratum order when a column permutation is applied.
    if dom.perm_indices:
        e_ord = [float(raw_energies[i]) if i < len(raw_energies) else 0.0 for i in dom.perm_indices]
    else:
        e_ord = [float(v) for v in e_use]
    if len(e_ord) < dom.k_pad:
        e_ord.extend([0.0] * (dom.k_pad - len(e_ord)))

    total_e = sum(e_ord)
    if total_e <= 1e-18:
        return float(evaluate_operator_moments(expr, channel_energies=e_use).snr_db)

    # Per-stratum noise energy accounting for exact per-row unrotated crest factor:
    # A per-row max-abs scale (scale_group == -1, basis == IDENTITY) over K_s columns
    # scales quantization step by max(c_col) * sqrt(ln(K_s) / ln(64)) relative to block-64.
    ln64 = math.log(64.0)
    noise_e = 0.0
    for st in dom.strata:
        s0 = int(st.col_start)
        s1 = s0 + int(st.col_extent)
        st_e_list = e_ord[s0:s1]
        st_e_sum = sum(st_e_list)
        if st_e_sum <= 1e-18:
            continue
        sub_dom = MixedTensorDomain(
            strata=(StratumSpec(0, int(st.col_extent), st.atom, st.scale_group, st.basis, codec_expr=st.codec_expr),),
            k_raw=int(st.col_extent),
        )
        base_snr = float(evaluate_operator_moments(sub_dom.to_codec_expr(), channel_energies=st_e_list).snr_db)
        crest_penalty_db = 0.0
        if (
            int(st.scale_group) < 0
            and st.basis == "id"
            and st.atom in (TensorAtom.INT8_SYM, TensorAtom.INT4_SYM, TensorAtom.FP8_E4M3)
        ):
            nz = [v for v in st_e_list if v > 1e-18]
            if nz:
                mean_e = sum(nz) / float(len(nz))
                max_e = max(nz)
                col_crest_sq = max(1.0, max_e / max(mean_e, 1e-18))
                ev_scale_sq = max(1.0, math.log(max(float(len(nz)), 64.0)) / ln64)
                crest_penalty_db = 10.0 * math.log10(col_crest_sq * ev_scale_sq)
        eff_snr = max(0.0, base_snr - crest_penalty_db)
        noise_e += st_e_sum * (10.0 ** (-eff_snr / 10.0))

    if noise_e <= 1e-18:
        return 120.0
    return float(10.0 * math.log10(total_e / noise_e))


def _compute_outlier_perm(
    raw_energies: Sequence[float],
    k_hp: int,
    has_real_norms: bool,
) -> Tuple[int, ...]:
    """Return descending-energy channel permutation when real outliers sit outside the leading prefix."""
    k_raw = len(raw_energies)
    if not has_real_norms or k_hp <= 0 or k_hp >= k_raw:
        return ()
    order = sorted(range(k_raw), key=lambda i: (-raw_energies[i], i))
    e_id = sum(raw_energies[:k_hp])
    e_perm = sum(raw_energies[i] for i in order[:k_hp])
    if e_perm > e_id * 1.05 + 1e-12:
        return tuple(order)
    return ()


def solve_optimal_gemm_domains(
    K: int,
    M: int,
    N: int,
    *,
    target: str = "apple_air",
    abi_version: int = 2,
    min_snr_db: float = 28.0,
    channel_norms: Optional[Sequence[float]] = None,
    can_mixed: bool = True,
    can_i8: bool = True,
    can_fp8: bool = True,
    node_arch: Any = None,
) -> Tuple[MixedTensorDomain, MixedTensorDomain, float, float]:
    """Unified ``CodecExpr`` + ``NodeArch`` + ``TileMonoidProgram`` Pareto domain solver."""
    node = _resolve_node_arch(target, abi_version, node_arch)
    k_raw = int(K)
    k_pad = ((k_raw + 63) // 64) * 64 if k_raw > 0 else 64
    has_real = channel_norms is not None and len(channel_norms) == k_raw
    if channel_norms is not None and has_real:
        raw_e = [float(v) * float(v) for v in channel_norms] + [0.0] * (k_pad - k_raw)
    else:
        raw_e = [1.0] * k_raw + [0.0] * (k_pad - k_raw)

    d_bf = MixedTensorDomain.uniform(k_raw, TensorAtom.BF16, k_raw=k_raw)
    bf_us = max(_estimate_fused_gemm_us(node, M, N, d_bf, d_bf), 1e-6)
    cands: List[Tuple[float, float, MixedTensorDomain, MixedTensorDomain]] = [(1.0, _eval_domain_snr(d_bf, raw_e[:k_raw]), d_bf, d_bf)]

    step = 64 if k_pad <= 512 else 256
    hp_grid = sorted(set([0, 64, 128, 256, 512, k_pad] + list(range(0, k_pad + 1, step))))

    if node.backend == "cuda_sm120":
        if can_mixed and k_pad >= 64:
            for k_hp in hp_grid:
                if k_hp > k_pad or ((k_pad - k_hp) % 64) != 0:
                    continue
                k_fp4 = k_pad - k_hp
                if k_fp4 == 0:
                    continue
                perm = _compute_outlier_perm(raw_e[:k_raw], min(k_hp, k_raw), has_real)
                if k_hp == 0:
                    dom = MixedTensorDomain.uniform(k_pad, TensorAtom.NVFP4_E2M1, scale_group=16, perm_indices=perm, k_raw=k_raw)
                else:
                    dom = MixedTensorDomain(
                        strata=(
                            StratumSpec(0, k_hp, TensorAtom.BF16, buf_slot=0),
                            StratumSpec(k_hp, k_fp4, TensorAtom.NVFP4_E2M1, scale_group=16, buf_slot=1, scale_slot=2),
                        ),
                        perm_indices=perm,
                        k_raw=k_raw,
                    )
                snr = _eval_domain_snr(dom, raw_e)
                rel = _estimate_fused_gemm_us(node, M, N, dom, dom) / bf_us
                cands.append((rel, snr, dom, dom))
        if can_fp8 and k_pad >= 32:
            k_fp8 = ((k_raw + 31) // 32) * 32
            d_fp8 = MixedTensorDomain.uniform(k_fp8, TensorAtom.FP8_E4M3, scale_group=-1, k_raw=k_raw)
            cands.append((_estimate_fused_gemm_us(node, M, N, d_fp8, d_fp8) / bf_us, _eval_domain_snr(d_fp8, raw_e[:k_raw]), d_fp8, d_fp8))
    else:
        if (can_mixed or can_i8) and k_pad >= 64:
            for k_hp in hp_grid:
                if k_hp > k_pad or ((k_pad - k_hp) % 64) != 0:
                    continue
                k_q = k_pad - k_hp
                if k_q == 0:
                    continue
                perm = _compute_outlier_perm(raw_e[:k_raw], min(k_hp, k_raw), has_real)
                if k_hp == 0 and can_i8:
                    d8 = MixedTensorDomain.uniform(k_pad, TensorAtom.INT8_SYM, scale_group=-1, k_raw=k_raw)
                    cands.append((_estimate_fused_gemm_us(node, M, N, d8, d8) / bf_us, _eval_domain_snr(d8, raw_e), d8, d8))
                elif k_hp > 0 and can_mixed:
                    d_a8 = MixedTensorDomain(
                        strata=(
                            StratumSpec(0, k_hp, TensorAtom.BF16, basis="id", buf_slot=0),
                            StratumSpec(k_hp, k_q, TensorAtom.INT8_SYM, scale_group=-1, basis="id", buf_slot=1, scale_slot=2),
                        ),
                        perm_indices=perm,
                        k_raw=k_raw,
                    )
                    cands.append((_estimate_fused_gemm_us(node, M, N, d_a8, d_a8) / bf_us, _eval_domain_snr(d_a8, raw_e), d_a8, d_a8))
                    d_b4 = MixedTensorDomain(
                        strata=(
                            StratumSpec(0, k_hp, TensorAtom.BF16, basis="id", buf_slot=0),
                            StratumSpec(k_hp, k_q, TensorAtom.INT4_SYM, scale_group=-1, basis="id", buf_slot=1, scale_slot=2),
                        ),
                        perm_indices=perm,
                        k_raw=k_raw,
                    )
                    cands.append((_estimate_fused_gemm_us(node, M, N, d_a8, d_b4) / bf_us, _eval_domain_snr(d_b4, raw_e), d_a8, d_b4))

    feasible = [c for c in cands if c[1] >= float(min_snr_db)]
    best = min(feasible, key=lambda c: (c[0], -c[1])) if feasible else max(cands, key=lambda c: c[1])
    return best[2], best[3], best[1], best[0]


def _estimate_attention_us(
    node: Any,
    sc: "StreamingSoftmaxContract",
    q_dom: MixedTensorDomain,
    k_dom: MixedTensorDomain,
    v_dom: MixedTensorDomain,
) -> float:
    """Pure ``NodeArch`` roofline latency (us) for online-monoid FlashAttention ``Q@K^T -> softmax -> P@V``."""
    B = max(1, int(sc.total_batch))
    Q, KV, Dk, Dv = int(sc.Q_len), int(sc.KV_len), int(sc.D_k), int(sc.D_v)
    c_mult = 0.5 if (sc.causal and Q == KV) else 1.0
    eff_bw = max(node.total_dram_bw_gbs * node.mem_bw_efficiency, 1.0)
    alu_tf = max(node.alu_f32_tflops, 0.1)

    attn_mma_eff = 0.55
    t_qk = 0.0
    for sq, sk in zip(q_dom.strata, k_dom.strata):
        op = _stratum_hw_operand(sq.atom, sk.atom)
        flops = 2.0 * B * Q * KV * int(sq.col_extent) * c_mult
        tf = (node.mma_tflops(op) * attn_mma_eff) if (node.primary_cu.mma_for(op) is not None) else alu_tf
        t_qk += (flops / (max(tf, 0.1) * 1e12)) * 1e6

    pv_op = _stratum_hw_operand(v_dom.primary_atom, v_dom.primary_atom)
    pv_flops = 2.0 * B * Q * KV * Dv * c_mult
    pv_tf = (node.mma_tflops(pv_op) * attn_mma_eff) if (node.primary_cu.mma_for(pv_op) is not None) else alu_tf
    t_pv = (pv_flops / (max(pv_tf, 0.1) * 1e12)) * 1e6

    q_bpe = sum(int(s.col_extent) * _ATOM_BPE[s.atom] for s in q_dom.strata) / max(1, Dk)
    k_bpe = sum(int(s.col_extent) * _ATOM_BPE[s.atom] for s in k_dom.strata) / max(1, Dk)
    v_bpe = _ATOM_BPE[v_dom.primary_atom]
    hbm_bytes = B * (Q * Dk * q_bpe + KV * Dk * k_bpe + KV * Dv * v_bpe + Q * Dv * 16.0) / 8.0
    t_mem = (hbm_bytes / (eff_bw * 1e9)) * 1e6

    t_pack = 0.0
    if not q_dom.is_uniform_bf16:
        t_pack += node.launch_alpha_us + (B * (Q + KV) * Dk * (16.0 + q_bpe) / 8.0) / (eff_bw * 1e9) * 1e6
    if not v_dom.is_uniform_bf16:
        t_pack += node.launch_alpha_us + (B * KV * Dv * (16.0 + v_bpe) / 8.0) / (eff_bw * 1e9) * 1e6
    return node.launch_alpha_us + max(t_mem, t_qk + t_pv) + t_pack


def solve_optimal_attention_domains(
    sc: "StreamingSoftmaxContract",
    *,
    target: str = "apple_air",
    abi_version: int = 2,
    min_snr_db: float = 28.0,
    channel_norms: Optional[Sequence[float]] = None,
    node_arch: Any = None,
) -> Tuple[MixedTensorDomain, MixedTensorDomain, MixedTensorDomain, float, float]:
    """Unified ``CodecExpr`` + ``NodeArch`` Pareto solver for ANY ``StreamingSoftmaxContract``."""
    from .hardware_model import HwOperand

    node = _resolve_node_arch(target, abi_version, node_arch)
    dk, dv = int(sc.D_k), int(sc.D_v)
    has_real = channel_norms is not None and len(channel_norms) == dk
    raw_e = (
        [float(v) * float(v) for v in channel_norms]
        if (channel_norms is not None and has_real)
        else [1.0] * dk
    )
    d_bf_k = MixedTensorDomain.uniform(dk, TensorAtom.BF16)
    d_bf_v = MixedTensorDomain.uniform(dv, TensorAtom.BF16)
    bf_us = max(_estimate_attention_us(node, sc, d_bf_k, d_bf_k, d_bf_v), 1e-6)
    bf_snr = _eval_domain_snr(d_bf_k, raw_e)
    cands: List[Tuple[float, float, MixedTensorDomain, MixedTensorDomain, MixedTensorDomain]] = [
        (1.0, bf_snr, d_bf_k, d_bf_k, d_bf_v)
    ]

    def _pair_snr(qd: MixedTensorDomain, vd: MixedTensorDomain) -> float:
        e_qk = 10.0 ** (-_eval_domain_snr(qd, raw_e) / 10.0)
        e_pv = 10.0 ** (-_eval_domain_snr(vd, [1.0] * dv) / 10.0)
        return round(10.0 * math.log10(1.0 / max(e_qk + e_pv, 1e-30)), 2)

    can_typed = dk == 128 and dv == 128 and sc.softcap == 0.0 and sc.window_size == 0 and not sc.save_lse
    if can_typed and node.backend == "cuda_sm120":
        d_fp8 = MixedTensorDomain.uniform(dk, TensorAtom.FP8_E4M3, scale_group=-1)
        cands.append((_estimate_attention_us(node, sc, d_fp8, d_fp8, d_fp8) / bf_us, _pair_snr(d_fp8, d_fp8), d_fp8, d_fp8, d_fp8))
        cands.append((_estimate_attention_us(node, sc, d_fp8, d_fp8, d_bf_v) / bf_us, _pair_snr(d_fp8, d_bf_v), d_fp8, d_fp8, d_bf_v))
        d_fp4 = MixedTensorDomain.uniform(dk, TensorAtom.NVFP4_E2M1, scale_group=16)
        cands.append((_estimate_attention_us(node, sc, d_fp4, d_fp4, d_bf_v) / bf_us, _pair_snr(d_fp4, d_bf_v), d_fp4, d_fp4, d_bf_v))
        d_i8 = MixedTensorDomain.uniform(dk, TensorAtom.INT8_SYM, scale_group=-1)
        cands.append((_estimate_attention_us(node, sc, d_i8, d_i8, d_bf_v) / bf_us, _pair_snr(d_i8, d_bf_v), d_i8, d_i8, d_bf_v))
        d_mx = MixedTensorDomain(
            strata=(
                StratumSpec(0, 64, TensorAtom.BF16, buf_slot=0),
                StratumSpec(64, 64, TensorAtom.NVFP4_E2M1, scale_group=16, buf_slot=1, scale_slot=2),
            ),
            perm_indices=_compute_outlier_perm(raw_e, 64, has_real),
            k_raw=dk,
        )
        cands.append((_estimate_attention_us(node, sc, d_mx, d_mx, d_bf_v) / bf_us, _pair_snr(d_mx, d_bf_v), d_mx, d_mx, d_bf_v))
    elif can_typed and (node.primary_cu.mma_for(HwOperand.I8) is not None):
        d_i8 = MixedTensorDomain.uniform(dk, TensorAtom.INT8_SYM, scale_group=-1)
        cands.append((_estimate_attention_us(node, sc, d_i8, d_i8, d_bf_v) / bf_us, _pair_snr(d_i8, d_bf_v), d_i8, d_i8, d_bf_v))

    feasible = [c for c in cands if c[1] >= float(min_snr_db)]
    best = min(feasible, key=lambda c: (c[0], -c[1])) if feasible else max(cands, key=lambda c: c[1])
    return best[2], best[3], best[4], best[1], best[0]


class AttentionSramTiling(NamedTuple):
    """Exact SRAM-packed FlashAttention tile plan derived from ``ComputeUnitArch``."""
    bq: int
    bkv: int
    full_dv_resident: bool
    sram_bytes: int
    ctas_per_cu: int
    arithmetic_intensity: float


def _ceil_pow2(val: int) -> int:
    v = int(val)
    return 1 if v <= 1 else 1 << (v - 1).bit_length()


def _floor_pow2(val: int) -> int:
    v = int(val)
    return 1 if v <= 1 else 1 << (v.bit_length() - 1)


def solve_attention_sram_tiling(
    cu: Any,
    head_dim: int,
    elem_bytes: float,
    plan_bm: int,
    *,
    d_v: Optional[int] = None,
    plan_bk: Optional[int] = None,
    num_warps: Optional[int] = None,
) -> AttentionSramTiling:
    """Closed-form SRAM bin-packing DP for FlashAttention Q/K/V/O tiling on ``ComputeUnitArch``.

    Enforces ``(bq * d_k + bkv * (d_k + bv)) * elem_bytes + bq * bkv * 4 <= cu.usable_sram_bytes``
    and register-file capacity via ``cu.max_regs_per_thread_for``, maximizing effective
    arithmetic intensity, compute efficiency, and CU warp residency across power-of-2 tiles.
    """
    from .hardware_model import HwOperand

    dk = max(1, int(head_dim))
    dv = max(1, int(head_dim if d_v is None else d_v))
    eb = max(0.5, float(elem_bytes))
    usable_sram = max(1, int(cu.usable_sram_bytes))
    warp_size = max(1, int(cu.warp_size))
    sched = max(1, int(cu.warp_schedulers))
    warps_cta = max(sched, int(num_warps)) if (num_warps is not None and int(num_warps) > 0) else sched
    cta_threads = warps_cta * warp_size

    min_mma_m = min((int(m.tile_m) for m in cu.mma_units), default=sched)
    min_mma_n = min((int(m.tile_n) for m in cu.mma_units), default=sched)
    min_bq = _ceil_pow2(max(min_mma_m, sched))
    min_bkv = _ceil_pow2(max(warp_size, min_mma_n))

    sram_bq_cap = _floor_pow2(max(min_bq, int(usable_sram // max(1.0, dk * eb))))
    max_bq = min(_floor_pow2(max(min_bq, int(plan_bm))), sram_bq_cap) if int(plan_bm) > 0 else sram_bq_cap
    sram_bkv_cap = _floor_pow2(max(min_bkv, int(usable_sram // max(1.0, dk * eb))))
    if plan_bk is not None and int(plan_bk) > 0:
        max_bkv = min(_floor_pow2(max(min_bkv, int(plan_bk))), sram_bkv_cap)
    else:
        max_bkv = sram_bkv_cap

    bq_cands: List[int] = []
    v = min_bq
    while v <= max_bq:
        bq_cands.append(v)
        v <<= 1
    if not bq_cands:
        bq_cands = [min_bq]

    bkv_cands: List[int] = []
    v = min_bkv
    while v <= max_bkv:
        bkv_cands.append(v)
        v <<= 1
    if not bkv_cands:
        bkv_cands = [min_bkv]

    min_bv = min(dv, _ceil_pow2(max(warp_size, min_mma_n)))
    bv_cands: List[int] = [dv]
    bv_cur = _floor_pow2(dv - 1) if dv > 1 else 1
    while bv_cur >= min_bv:
        if bv_cur not in bv_cands:
            bv_cands.append(bv_cur)
        bv_cur >>= 1

    mma_ops = max(
        (float(m.ops_per_cycle) for m in cu.mma_units if m.operand == HwOperand.BF16),
        default=max(float(cu.alu_f32_ops_per_cycle), 1.0),
    )
    sfu_ops = max(float(cu.sfu_ops_per_cycle), 1.0)
    alu_ops = max(float(cu.alu_f32_ops_per_cycle), 1.0)
    max_ctas_by_warps = max(1, min(int(cu.max_resident_tgs_per_cu), int(cu.max_warps_per_cu) // warps_cta))
    addr_regs = 2 * max(1, int(cu.reg_alloc_granularity))

    best_key: Optional[Tuple[float, bool, float, int, int, int]] = None
    best_plan: Optional[AttentionSramTiling] = None

    for bq in bq_cands:
        for bkv in bkv_cands:
            score_sram = bq * bkv * 4
            for bv in bv_cands:
                sram_req = int(math.ceil((bq * dk + bkv * (dk + bv)) * eb)) + score_sram
                if sram_req > usable_sram:
                    continue
                o_words = (bq * bv + 2 * bq + cta_threads - 1) // cta_threads
                sp_words = (bq * bkv + cta_threads - 1) // cta_threads
                regs_req = o_words + sp_words + addr_regs
                if regs_req > cu.max_regs_per_thread_for(warps_cta, 1):
                    continue
                ctas = 1
                for c in range(2, max_ctas_by_warps + 1):
                    if sram_req <= cu.sram_per_cta(c) and regs_req <= cu.max_regs_per_thread_for(warps_cta, c):
                        ctas = c
                    else:
                        break
                v_passes = (dv + bv - 1) // bv
                useful_flops = 2.0 * bq * bkv * (dk + dv)
                eff_hbm_bytes = (v_passes * (bq * dk + bkv * dk) + bkv * dv) * eb
                ai = useful_flops / max(eff_hbm_bytes, 1.0)
                t_mma = (2.0 * bq * bkv * (v_passes * dk + dv)) / mma_ops
                t_sfu = (bq * bkv * v_passes) / sfu_ops
                t_alu = (bq * dv + 2.0 * bq * bkv * v_passes) / alu_ops
                compute_eff = t_mma / max(t_mma + t_sfu + t_alu, 1e-9)
                res_warps = ctas * warps_cta
                hiding = res_warps / (res_warps + float(sched))
                score = ai * compute_eff * hiding
                full_dv = bv == dv
                key = (score, full_dv, ai, bkv, bq, -regs_req)
                if best_key is None or key > best_key:
                    best_key = key
                    best_plan = AttentionSramTiling(
                        bq=bq,
                        bkv=bkv,
                        full_dv_resident=full_dv,
                        sram_bytes=sram_req,
                        ctas_per_cu=ctas,
                        arithmetic_intensity=round(ai, 4),
                    )

    if best_plan is not None:
        return best_plan

    # Fallback when head_dim itself exceeds usable SRAM: stream along d_k sub-tiles
    bk_d = _floor_pow2(dk - 1) if dk > 1 else 1
    score_sram = min_bq * min_bkv * 4
    while bk_d > min_bv:
        sram_req = int(math.ceil((min_bq * bk_d + min_bkv * (bk_d + min_bv)) * eb)) + score_sram
        if sram_req <= usable_sram:
            break
        bk_d >>= 1
    sram_req = int(math.ceil((min_bq * bk_d + min_bkv * (bk_d + min_bv)) * eb)) + score_sram
    useful_flops = 2.0 * min_bq * min_bkv * (bk_d + min_bv)
    eff_hbm_bytes = max((min_bq * bk_d + min_bkv * (bk_d + min_bv)) * eb, 1.0)
    return AttentionSramTiling(
        bq=min_bq,
        bkv=min_bkv,
        full_dv_resident=False,
        sram_bytes=sram_req,
        ctas_per_cu=1,
        arithmetic_intensity=round(useful_flops / eff_hbm_bytes, 4),
    )


def select_streaming_softmax_schedule(
    sc: "StreamingSoftmaxContract",
    *,
    target: str = "apple_air",
    abi_version: int = 2,
    min_snr_db: float = 28.0,
    q_domain: Optional[MixedTensorDomain] = None,
    k_domain: Optional[MixedTensorDomain] = None,
    v_domain: Optional[MixedTensorDomain] = None,
    p_quant_atom: Optional[TensorAtom] = None,
    node_arch: Any = None,
) -> StreamingSoftmaxSchedule:
    """Select the canonical FA4-grade IR schedule for any StreamingSoftmaxContract & backend."""
    node = _resolve_node_arch(target, abi_version, node_arch)
    if q_domain is None and sc.q_domain is None and k_domain is None and sc.k_domain is None:
        qd, kd, vd_auto, _, _ = solve_optimal_attention_domains(
            sc, target=target, abi_version=abi_version, min_snr_db=min_snr_db, node_arch=node
        )
        vd = v_domain or sc.v_domain or vd_auto
    else:
        qd = q_domain or sc.q_domain or MixedTensorDomain.uniform(sc.D_k, TensorAtom.BF16)
        kd = k_domain or sc.k_domain or qd
        vd = v_domain or sc.v_domain or MixedTensorDomain.uniform(sc.D_v, TensorAtom.BF16)

    if p_quant_atom is not None:
        pa = p_quant_atom
    elif vd.is_uniform and vd.primary_atom in (TensorAtom.FP8_E4M3, TensorAtom.INT8_SYM, TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM):
        pa = vd.primary_atom
    else:
        pa = TensorAtom.BF16

    from .tile_monoid_ir import compile_tile_monoid_program, lift_streaming_softmax_to_tile_ir

    sc_typed = _dc_replace(sc, q_domain=qd, k_domain=kd, v_domain=vd)
    prog = compile_tile_monoid_program(lift_streaming_softmax_to_tile_ir(sc_typed), node)
    plan = prog.selected_plan
    assert plan is not None, "TileMonoidIR failed to produce a feasible ParetoTilePlan"

    cu = node.primary_cu
    q_bpe = sum(int(s.col_extent) * _ATOM_BPE.get(s.atom, 16.0) for s in qd.strata) / max(1, int(sc.D_k))
    k_bpe = sum(int(s.col_extent) * _ATOM_BPE.get(s.atom, 16.0) for s in kd.strata) / max(1, int(sc.D_k))
    v_bpe = sum(int(s.col_extent) * _ATOM_BPE.get(s.atom, 16.0) for s in vd.strata) / max(1, int(sc.D_v))
    elem_bytes = max(q_bpe, k_bpe, v_bpe) / 8.0
    tiling = solve_attention_sram_tiling(
        cu,
        int(sc.D_k),
        elem_bytes,
        int(plan.bm),
        d_v=int(sc.D_v),
        plan_bk=int(plan.bk),
        num_warps=int(plan.num_subgroups),
    )

    return StreamingSoftmaxSchedule(
        bq=tiling.bq,
        bkv=tiling.bkv,
        full_dv_resident=tiling.full_dv_resident,
        use_exp2=True,
        split_causal_loops=True,
        conditional_rescale=True,
        rescale_threshold=0.0,
        reverse_causal_grid=sc.causal,
        pipeline_stages=int(plan.stages),
        num_warps=int(plan.num_subgroups),
        q_domain=qd,
        k_domain=kd,
        v_domain=vd,
        p_quant_atom=pa,
        split_kv=int(prog.fold.split_factor),
        swizzle_bits=int(plan.swizzle_bits),
        tile_program=prog,
    )


@dataclass(frozen=True)
class IndexGatherSpec:
    """Indexed KV-pool gather + local self-KV topology for StreamingSoftmaxContract."""
    ctx_idx_name: str = "ctx_idx"
    ctx_valid_name: str = "ctx_valid"
    ctx_len: int = 0
    kv_head_stride: int = 0
    topology: str = "parallel"
    block_size: int = 1
    sub_block_size: int = 1
    has_self_kv: bool = True
    far_bias_mode: int = 0
    k_base: int = 0

    @property
    def topology_id(self) -> int:
        t = self.topology.strip().lower()
        if t == "parallel":
            return 0
        if t == "causal":
            return 1
        if t == "block_recurrent":
            return 2
        raise ValueError(f"Unsupported IndexGatherSpec topology: {self.topology!r}")


@dataclass(frozen=True)
class StreamingSoftmaxContract:
    """Fused online-monoid streaming contraction chain ``C1(Q, K) -> softmax(L) -> C2(P, V)``."""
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
    causal_diag: int = 1
    window_size: int = 0
    save_lse: bool = False
    q_domain: Optional[MixedTensorDomain] = None
    k_domain: Optional[MixedTensorDomain] = None
    v_domain: Optional[MixedTensorDomain] = None
    schedule: Optional[StreamingSoftmaxSchedule] = None
    index_gather: Optional[IndexGatherSpec] = None
    adjoint_scatter: bool = False

    @property
    def total_batch(self) -> int:
        return math.prod(self.batch_dims) if self.batch_dims else 1

    @property
    def flops(self) -> int:
        base = 2 * self.total_batch * self.Q_len * self.KV_len * (self.D_k + self.D_v)
        return base // 2 if (self.causal and self.Q_len == self.KV_len) else base


@dataclass(frozen=True)
class ChunkedOnlineLSEContract:
    """Zero-[N, V] logits HBM streaming LM-head CE / Top-K KL distillation fwd+bwd."""
    N: int
    D: int
    V: int
    K: int = 1
    softcap: float = 0.0
    compute_dh: bool = True
    compute_dw: bool = False
    save_lse: bool = False
    compute_atom: TensorAtom = TensorAtom.BF16
    debias_scheme: str = "none"

    def __post_init__(self) -> None:
        validate_library_compute_atom(self.compute_atom)

    @property
    def flops(self) -> int:
        mult = 2 + (2 if self.compute_dh else 0) + (2 if self.compute_dw else 0)
        return mult * self.N * self.V * self.D


@dataclass(frozen=True)
class StateUpdateContract:
    """Vectorized single-launch fused optimizer & moment state update."""
    op_kind: str = "adamw"
    num_tensors: int = 1
    total_numel: int = 0
    lr: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.01
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 3
    rms_scale: float = 0.0
    max_grad_norm: float = 0.0
    zero_grad_after: bool = False
    moments_atom: TensorAtom = TensorAtom.FP32
    compute_atom: TensorAtom = TensorAtom.BF16
    debias_scheme: str = "dynamic_po2_gauge"

    def __post_init__(self) -> None:
        validate_library_compute_atom(self.moments_atom)
        validate_library_compute_atom(self.compute_atom)
        valid = ("adamw", "muon_mom_prep", "muon_ns", "grad_norm_clip", "polyak_ema")
        if self.op_kind not in valid:
            raise ValueError(f"Unsupported StateUpdateContract op_kind={self.op_kind!r}; expected one of {valid}")


@dataclass(frozen=True)
class DualContractionActSpec:
    """Register-fused dual-accumulator contraction: O = act(X @ Wg^T) * (X @ Wu^T)."""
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
    x_domain: Optional[MixedTensorDomain] = None
    wg_domain: Optional[MixedTensorDomain] = None
    wu_domain: Optional[MixedTensorDomain] = None


def match_streaming_softmax_pair(
    c1: TensorContract,
    c2: TensorContract,
    softmax_dim: int,
    *,
    scale: float = 1.0,
    softcap: float = 0.0,
    causal: bool = False,
    causal_diag: int = 1,
    window_size: int = 0,
    save_lse: bool = False,
) -> Optional[StreamingSoftmaxContract]:
    """Algebraically verify ``C1(Q, K) -> softmax(dim) -> C2(P, V)`` purely from tensor geometry."""
    ndim_s = len(c1.out_shape)
    sm_ax = softmax_dim if softmax_dim >= 0 else (ndim_s + softmax_dim)
    # Softmax must act on C1's innermost unit-stride N axis (which equals C2's innermost unit-stride K axis)
    if sm_ax != ndim_s - 1 or c1.out_shape != c2.a_shape:
        return None
    if int(c1.out_shape[sm_ax]) != c1.N or c1.N != c2.K:
        return None
    if c1.batch_dims != c2.batch_dims or c1.M != c2.M:
        return None
    if c1.trans_a or not c1.trans_b:
        return None
    if c2.trans_a or c2.trans_b:
        return None
    if c1.stride_o_n != 1 or c2.stride_o_n != 1 or c2.stride_a_k != 1:
        return None

    b_dims = list(c1.batch_dims)
    b_sq = list(c1.batch_strides_a)
    b_sk = list(c1.batch_strides_b)
    b_sv = list(c2.batch_strides_b)
    b_so = list(c2.batch_strides_o)
    q_len = c1.M
    # Promote outer M dims (e.g. GQA group heads) into batch with stride_k=stride_v=0 when causal/windowed
    if len(c1.m_dims) > 1 and (causal or window_size > 0):
        q_len = int(c1.m_dims[-1])
        for d_outer, st_a_o, st_o_o in zip(c1.m_dims[:-1], c1.m_strides_a[:-1], c2.m_strides_o[:-1]):
            b_dims.append(int(d_outer))
            b_sq.append(int(st_a_o))
            b_sk.append(0)
            b_sv.append(0)
            b_so.append(int(st_o_o))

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
