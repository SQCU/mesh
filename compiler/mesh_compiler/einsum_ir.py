"""Algebraic Contraction & Tile-Schedule Descriptor Library for ``MeshIRGraph``.

NOTE: This module is NOT a standalone IR and does NOT replace general PyTorch FX
graph parsing. General ``torch.fx.GraphModule`` / ``ExportedProgram`` graphs are
always lifted into the single canonical ``MeshIRGraph`` first; this library provides
pure algebraic contraction, epilogue, online-monoid streaming softmax, and
mixed-stratum tile-schedule descriptors consumed by ``MeshIRGraph`` lowering passes
(``PassFuseEinsumAndStreamingChains``, ``PassSynthesizeBlockSplitDomains``, ``PassVerifyTypedDomains``):
  - ``EinsumContract``: arbitrary strided batched 2-tensor contraction
    ``O[B, M, N] = sum_K A[B, M, K] * B[B, K, N]`` supporting zero-copy
    transposes, interleaved head layouts (BSHD / BHSD), and GQA broadcasts
    (stride = 0 along group-shared axes).
  - ``EpilogueSpec``: composable cooperative-tensor epilogue DAG
    (scale, residual accumulation, softcap, SiLU/GeLU/ReLU/tanh).
  - ``StreamingSoftmaxContract``: algebraic derivation of online-monoid
    FlashAttention from ANY producer-consumer chain inside ``MeshIRGraph``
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
    """Canonical library storage / literal-MMA atom within a uniform or mixed-stratum tensor.

    Non-library FP16 compute is intentionally excluded; use BF16 or FP8_E4M3 with
    FP32 accumulation.
    """
    BF16 = 0
    FP8_E4M3 = 2
    INT8_SYM = 3
    INT4_SYM = 4
    NVFP4_E2M1 = 5
    FP32 = 6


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

    Isomorphic to ``codec_algebra.BlockSplitSum`` / ``CodecAtom``: carries exact channel permutation
    ``perm_indices`` and logical unpadded width ``k_raw`` (zero-padded to ``k_pad`` inside ``pack_domain``).
    All strata along the contracted axis accumulate directly into the same FP32 register tile.
    """
    strata: Tuple[StratumSpec, ...] = field(default_factory=tuple)
    perm_indices: Tuple[int, ...] = ()
    k_raw: int = 0

    @staticmethod
    def uniform(
        extent: int,
        atom: TensorAtom = TensorAtom.BF16,
        *,
        scale_group: int = 0,
        basis: str = "id",
        buf_slot: int = 0,
        scale_slot: int = -1,
        perm_indices: Tuple[int, ...] = (),
        k_raw: int = 0,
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
            ATOM_FP4_E2M1, ATOM_FP8_E4M3, ATOM_FP32, ATOM_INT4, ATOM_INT8, ATOM_WIRE_BF16,
            BlockSplitSum, BlockStratum, OrthoWrap,
        )
        from .codec_registry import RAD_FWHT64_BASIS

        atom_map = {
            TensorAtom.BF16: ATOM_WIRE_BF16,
            TensorAtom.FP8_E4M3: ATOM_FP8_E4M3,
            TensorAtom.INT8_SYM: ATOM_INT8,
            TensorAtom.INT4_SYM: ATOM_INT4,
            TensorAtom.NVFP4_E2M1: ATOM_FP4_E2M1,
            TensorAtom.FP32: ATOM_FP32,
        }

        def _s_expr(s: StratumSpec) -> Any:
            leaf = atom_map.get(s.atom, ATOM_WIRE_BF16)
            return OrthoWrap(RAD_FWHT64_BASIS, leaf) if s.basis == "fwht64" else leaf

        if not self.strata:
            return ATOM_WIRE_BF16
        if len(self.strata) == 1 and not self.perm_indices:
            return _s_expr(self.strata[0])
        return BlockSplitSum(
            strata=tuple(BlockStratum(f"s{i}", int(s.col_extent), _s_expr(s)) for i, s in enumerate(self.strata)),
            perm_indices=self.perm_indices,
            k_total=self.k_pad,
        )

    @classmethod
    def from_codec_expr(cls, expr: Any, k_total: int) -> "MixedTensorDomain":
        """Project a ``CodecExpr`` (``CodecAtom``, ``OrthoWrap``, or ``BlockSplitSum``) into ``MixedTensorDomain``."""
        from .codec_algebra import AtomKind, BlockSplitSum, CodecAtom, DiagonalGauge, OrthoWrap

        kind_map = {
            AtomKind.BF16: (TensorAtom.BF16, 0),
            AtomKind.FP8_E4M3: (TensorAtom.FP8_E4M3, -1),
            AtomKind.INT8: (TensorAtom.INT8_SYM, -1),
            AtomKind.INT4: (TensorAtom.INT4_SYM, -1),
            AtomKind.FP4_E2M1: (TensorAtom.NVFP4_E2M1, 16),
            AtomKind.FP32: (TensorAtom.FP32, 0),
        }

        def _unwrap(e: Any) -> Tuple[TensorAtom, int, str]:
            basis = "id"
            cur = e
            while isinstance(cur, (DiagonalGauge, OrthoWrap)):
                if isinstance(cur, OrthoWrap) and cur.basis.is_hadamard:
                    basis = "fwht64"
                cur = cur.inner
            if isinstance(cur, CodecAtom) and cur.kind in kind_map:
                at, sg = kind_map[cur.kind]
                return at, sg, basis
            return TensorAtom.BF16, 0, basis

        if isinstance(expr, BlockSplitSum):
            specs: List[StratumSpec] = []
            col = 0
            for idx, bs in enumerate(expr.strata):
                if bs.width <= 0:
                    continue
                at, sg, bas = _unwrap(bs.codec)
                specs.append(StratumSpec(col, int(bs.width), at, sg, bas, buf_slot=idx, scale_slot=2 if idx > 0 else -1))
                col += int(bs.width)
            return cls(tuple(specs), perm_indices=tuple(int(i) for i in expr.perm_indices), k_raw=int(k_total))
        at, sg, bas = _unwrap(expr)
        return cls.uniform(int(k_total), at, scale_group=sg, basis=bas)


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
    """Pure ``NodeArch`` roofline latency (us) for a single fused multi-stratum contraction + dynamic pack."""
    eff_bw = max(node.total_dram_bw_gbs * node.mem_bw_efficiency, 1.0)
    alu_tf = max(node.alu_f32_tflops, 0.1)
    t_body = 0.0
    for sa, sb in zip(a_dom.strata, b_dom.strata):
        ks = int(sa.col_extent)
        if ks <= 0:
            continue
        op = _stratum_hw_operand(sa.atom, sb.atom)
        mma = node.primary_cu.mma_for(op)
        bpe_a, bpe_b = _ATOM_BPE[sa.atom], _ATOM_BPE[sb.atom]
        mem_bytes = (float(M) * bpe_a + float(N) * bpe_b) * float(ks) / 8.0
        t_mem = (mem_bytes / (eff_bw * 1e9)) * 1e6
        if mma is not None:
            m_pad = ((M + mma.tile_m - 1) // mma.tile_m) * mma.tile_m
            flops = 2.0 * float(m_pad) * float(N) * float(ks)
            t_mma = (flops / (max(node.mma_tflops(op), 0.1) * 1e12)) * 1e6
        else:
            # No native hardware MMA for this operand on this SKU (e.g. M4 Pro INT8) -> ALU path.
            flops = 2.0 * float(M) * float(N) * float(ks)
            t_mma = (flops / (alu_tf * 1e12)) * 1e6
        # In-register 4-bit->8-bit unpack ALU overhead on Apple NAX (zero on SM120 native FP4)
        unpack_ops = 1.5 if (sb.atom == TensorAtom.INT4_SYM and mma is not None) else 0.0
        t_unpack = (float(N) * float(ks) * unpack_ops / (alu_tf * 1e12)) * 1e6 if unpack_ops > 0.0 else 0.0
        t_body += max(t_mem, t_mma, t_unpack)
    # Output write + dynamic activation pack (static weights fold at compile time -> 0 us)
    o_bytes = float(M) * float(N) * 2.0
    t_out = (o_bytes / (eff_bw * 1e9)) * 1e6
    t_pack = 0.0
    if not a_dom.is_uniform_bf16 or a_dom.has_perm or a_dom.k_pad != a_dom.effective_k_raw:
        a_out_bpe = sum(int(s.col_extent) * _ATOM_BPE[s.atom] for s in a_dom.strata) / max(1, a_dom.k_pad)
        pack_rows = float(M + (N if dynamic_b else 0))
        pack_bytes = pack_rows * float(a_dom.k_pad) * (16.0 + a_out_bpe) / 8.0
        t_pack = node.launch_alpha_us + (pack_bytes / (eff_bw * 1e9)) * 1e6
    # Small multi-stratum register-transition overhead (no HBM roundtrip)
    t_strata = 0.35 * max(0, len(a_dom.strata) - 1)
    return node.launch_alpha_us + t_body + t_out + t_pack + t_strata


def _eval_domain_snr(dom: MixedTensorDomain, raw_energies: Sequence[float]) -> float:
    """Evaluate exact ``CodecExpr`` composite SNR (dB) via ``codec_algebra.evaluate_operator_moments``."""
    from .codec_algebra import evaluate_operator_moments

    expr = dom.to_codec_expr()
    e_use = raw_energies[: len(dom.perm_indices)] if dom.perm_indices else raw_energies
    return float(evaluate_operator_moments(expr, channel_energies=e_use).snr_db)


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
    """Unified ``CodecExpr`` + ``NodeArch`` Pareto solver for ANY contraction.

    Returns ``(a_domain, b_domain, predicted_snr_db, rel_cost)`` minimizing physical ``NodeArch``
    roofline latency subject to ``CodecExpr`` composite ``SNR >= min_snr_db`` using real per-channel
    weight energy norms (and computing exact ``perm_indices`` + ``K_raw -> K_pad`` alignment).
    """
    node = _resolve_node_arch(target, abi_version, node_arch)
    k_raw = int(K)
    k_pad = ((k_raw + 63) // 64) * 64 if k_raw > 0 else 64
    has_real = channel_norms is not None and len(channel_norms) == k_raw
    if has_real:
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
        from .hardware_model import HwOperand

        has_nax_i8 = node.primary_cu.mma_for(HwOperand.I8) is not None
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
                elif k_hp > 0 and can_mixed and has_nax_i8:
                    d_a8 = MixedTensorDomain(
                        strata=(
                            StratumSpec(0, k_hp, TensorAtom.BF16, buf_slot=0),
                            StratumSpec(k_hp, k_q, TensorAtom.INT8_SYM, scale_group=-1, buf_slot=1, scale_slot=2),
                        ),
                        perm_indices=perm,
                        k_raw=k_raw,
                    )
                    cands.append((_estimate_fused_gemm_us(node, M, N, d_a8, d_a8) / bf_us, _eval_domain_snr(d_a8, raw_e), d_a8, d_a8))
                    d_b4 = MixedTensorDomain(
                        strata=(
                            StratumSpec(0, k_hp, TensorAtom.BF16, buf_slot=0),
                            StratumSpec(k_hp, k_q, TensorAtom.INT4_SYM, scale_group=-1, buf_slot=1, scale_slot=2),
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

    # Attention MMA duty cycle (~0.55 due to interleaved softmax SFU, rescale, and tile sync)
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

    # Dynamic Q/K/(V) pack cost (reads BF16, writes packed bytes)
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
    raw_e = [float(v) * float(v) for v in channel_norms] if has_real else [1.0] * dk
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
) -> StreamingSoftmaxSchedule:
    """Select the canonical FA4-grade IR schedule for any StreamingSoftmaxContract & backend.

    Never defaults silently to unsplit BF16: if operand domains were not already solved by
    ``PassSynthesizeBlockSplitDomains``, invokes ``solve_optimal_attention_domains`` directly.
    """
    if q_domain is None and sc.q_domain is None and k_domain is None and sc.k_domain is None:
        qd, kd, vd_auto, _, _ = solve_optimal_attention_domains(
            sc, target=target, abi_version=abi_version, min_snr_db=min_snr_db
        )
        vd = v_domain or sc.v_domain or vd_auto
    else:
        qd = q_domain or sc.q_domain or MixedTensorDomain.uniform(sc.D_k, TensorAtom.BF16)
        kd = k_domain or sc.k_domain or qd
        vd = v_domain or sc.v_domain or MixedTensorDomain.uniform(sc.D_v, TensorAtom.BF16)

    # Choose P quantization atom to match V's literal MMA flavor (e.g. 4@4, 8@8, or 16@16)
    if p_quant_atom is not None:
        pa = p_quant_atom
    elif vd.is_uniform and vd.primary_atom in (TensorAtom.FP8_E4M3, TensorAtom.INT8_SYM, TensorAtom.NVFP4_E2M1, TensorAtom.INT4_SYM):
        pa = vd.primary_atom
    else:
        pa = TensorAtom.BF16

    from dataclasses import replace as _dc_replace
    from .tile_monoid_ir import (
        compile_tile_monoid_program,
        lift_streaming_softmax_to_tile_ir,
    )

    node = _resolve_node_arch(target, abi_version, None)
    sc_typed = _dc_replace(sc, q_domain=qd, k_domain=kd, v_domain=vd)
    prog = compile_tile_monoid_program(lift_streaming_softmax_to_tile_ir(sc_typed), node)
    plan = prog.selected_plan
    assert plan is not None, "TileMonoidIR failed to produce a feasible ParetoTilePlan"

    cu = node.primary_cu
    full_dv_cap = 256 if cu.usable_sram_bytes >= 64 * 1024 else 128
    bq = int(plan.bm)
    bkv = int(plan.bk)
    # Constrain to hardware kernel tile bounds when SRAM is tight
    if cu.usable_sram_bytes < 64 * 1024:
        bq = min(bq, 32)
        bkv = 64 if sc.KV_len >= 64 else 32
    else:
        bq = min(bq, 64)
        bkv = 64 if sc.D_k <= 128 else 32

    return StreamingSoftmaxSchedule(
        bq=bq,
        bkv=bkv,
        full_dv_resident=(sc.D_v <= full_dv_cap),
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
    sym_upper_mirror: bool = False
    accum_src: Optional[str] = None
    scale_a: float = 1.0
    scale_b: float = 0.0
    debias_scheme: str = "none"  # "none", "dynamic_po2_gauge", "per_tile_absmax"

    @property
    def is_identity(self) -> bool:
        return (
            self.scale == 1.0
            and not self.accum_out
            and self.softcap == 0.0
            and not self.act
            and not self.sym_upper_mirror
            and self.accum_src is None
            and self.scale_a == 1.0
            and self.scale_b == 0.0
            and self.debias_scheme == "none"
        )

    def tag(self) -> str:
        parts = []
        if self.accum_out:
            parts.append("a1")
        if self.sym_upper_mirror:
            parts.append("sym")
        if self.scale != 1.0:
            parts.append(f"sc{abs(hash(round(self.scale, 8))) % 100000}")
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
class EinsumContract:
    """Canonical strided batched 2D tensor contraction parsed from any Einstein equation.

    Represents:
        O[b, m, n] = scale_a * sum_{k=0..K-1} A[b, m, k] * B[b, k, n] + scale_b * C[b, m, n]
    with exact element strides in A, B, and O (zero-copy for arbitrary transposes,
    interleaved BSHD/BHSD layouts, symmetric upper-triangle mirror for SYRK / Polar-Express,
    and GQA broadcast dimensions where stride == 0).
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

        ep = epilogue or EpilogueSpec()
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
class IndexGatherSpec:
    """Indexed KV-pool gather + local self-KV topology for StreamingSoftmaxContract."""
    ctx_idx_name: str = "ctx_idx"
    ctx_valid_name: str = "ctx_valid"
    ctx_len: int = 0
    kv_head_stride: int = 0
    topology: str = "parallel"  # "parallel" | "causal" | "block_recurrent"
    block_size: int = 1
    sub_block_size: int = 1
    has_self_kv: bool = True
    far_bias_mode: int = 0  # 0=none, 1=per_head_full, 2=shared_tail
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
    """Fused online-monoid streaming contraction chain (derived algebraically from einsum).

    Represents:
        S[b, q, k] = E1(sum_d Q[b, q, d] * K[b, k, d])
        P[b, q, k] = softmax_k(S[b, q, k])
        O[b, q, v] = sum_k P[b, q, k] * V[b, k, v]
    compiled into ONE zero-O(Q*KV) HBM kernel (dense FA4 or indexed gather-GQA fwd/bwd).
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
    index_gather: Optional[IndexGatherSpec] = None
    adjoint_scatter: bool = False

    @property
    def total_batch(self) -> int:
        return math.prod(self.batch_dims) if self.batch_dims else 1

    @property
    def flops(self) -> int:
        # 2 * B * Q * KV * (D_k + D_v), halved when causal & Q == KV
        base = 2 * self.total_batch * self.Q_len * self.KV_len * (self.D_k + self.D_v)
        return base // 2 if (self.causal and self.Q_len == self.KV_len) else base


@dataclass(frozen=True)
class ChunkedOnlineLSEContract:
    """Zero-[N, V] logits HBM streaming LM-head CE / Top-K KL distillation fwd+bwd.

    Streams the vocabulary axis V in L2-resident chunks using library BF16 or FP8_E4M3
    MMA with FP32 online-LSE accumulation, producing exact FP32 ``loss`` / ``lse``,
    ``dH``, and optional ``dW`` without ever materializing an ``[N, V]`` logits tensor.
    """
    N: int
    D: int
    V: int
    K: int = 1
    softcap: float = 0.0
    compute_dh: bool = True
    compute_dw: bool = False
    save_lse: bool = False
    compute_atom: TensorAtom = TensorAtom.BF16
    debias_scheme: str = "none"  # "none", "dynamic_po2_gauge"

    def __post_init__(self) -> None:
        validate_library_compute_atom(self.compute_atom)

    @property
    def flops(self) -> int:
        mult = 2 + (2 if self.compute_dh else 0) + (2 if self.compute_dw else 0)
        return mult * self.N * self.V * self.D


@dataclass(frozen=True)
class StateUpdateContract:
    """Vectorized single-launch fused optimizer & moment state update.

    Operates over a device descriptor table of ``num_tensors`` parameters so Python
    never loops per parameter. Supports:
      - ``"adamw"``: decoupled AdamW + bias correction + optional on-device grad-norm clip
      - ``"muon_mom_prep"``: Nesterov momentum prep + Frobenius norm^2
      - ``"muon_ns"``: batched Polar-Express / Newton-Schulz orthogonalized weight update
      - ``"grad_norm_clip"``: global L2 grad-norm^2 reduction
      - ``"polyak_ema"``: exponential moving average parameter shadow update
    """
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
    x_domain: Optional[MixedTensorDomain] = None
    wg_domain: Optional[MixedTensorDomain] = None
    wu_domain: Optional[MixedTensorDomain] = None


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
