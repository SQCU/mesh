"""Algebraic Contraction & Tile-Schedule Descriptor Library for ``MeshIRGraph``.

NOTE: This module is NOT a standalone IR and does NOT replace general PyTorch FX
graph parsing. General ``torch.fx.GraphModule`` / ``ExportedProgram`` graphs are
always lifted into the single canonical ``MeshIRGraph`` first; this library provides
pure algebraic contraction, epilogue, online-monoid streaming softmax, and
mixed-stratum tile-schedule descriptors consumed by ``MeshIRGraph`` lowering passes
(``PassFuseEinsumAndStreamingChains``, ``PassSolveOptimalBlockSplitDtypes``, etc.):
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


def _zipf_channel_energies(k_total: int, channel_norms: Optional[Sequence[float]] = None) -> List[float]:
    if channel_norms is not None and len(channel_norms) == k_total:
        e = [float(v) * float(v) for v in channel_norms]
    else:
        e = [10.0 / ((i + 1) ** 1.15) for i in range(k_total)]
    return sorted(e, reverse=True)


def solve_optimal_gemm_domains(
    K: int,
    M: int,
    N: int,
    *,
    target: str = "apple_air",
    abi_version: int = 2,
    min_snr_db: float = 28.0,
    channel_norms: Optional[Sequence[float]] = None,
) -> Tuple[MixedTensorDomain, MixedTensorDomain, float, float]:
    """Solve the Pareto-optimal intra-tensor BlockSplit ``(a_domain, b_domain)`` for ANY contraction.

    Returns ``(a_domain, b_domain, predicted_snr_db, rel_cost)`` minimizing hardware execution time
    subject to Zipf/channel-energy composite ``SNR >= min_snr_db``. Uniform BF16 is ONLY returned
    when the Pareto solver proves it is the fastest feasible composition for the requested SNR bound.
    """
    kt = int(K)
    energies = _zipf_channel_energies(kt, channel_norms)
    tot_e = max(sum(energies), 1e-12)
    pref = [0.0] * (kt + 1)
    for i, ev in enumerate(energies):
        pref[i + 1] = pref[i] + ev

    eps_bf16 = 10.0 ** (-53.6 / 10.0)
    eps_i8 = 10.0 ** (-44.0 / 10.0)
    eps_fp8 = 10.0 ** (-35.0 / 10.0)
    eps_fp4 = 10.0 ** (-26.5 / 10.0)
    eps_i4 = 10.0 ** (-18.5 / 10.0)

    def _comp_snr(k_hi: int, eps_hi: float, k_lo: int, eps_lo: float) -> float:
        e_hi = pref[k_hi]
        e_lo = tot_e - e_hi
        noise = e_hi * eps_hi + e_lo * eps_lo
        return 10.0 * math.log10(tot_e / max(noise, 1e-30))

    cands: List[Tuple[float, float, MixedTensorDomain, MixedTensorDomain]] = []

    if target == "sm120_sass":
        # Candidate 1: Every [BF16_hi + 4@4 NVFP4_lo] BlockSplit (including pure 4@4 NVFP4 and pure 16@16 BF16!)
        # Calibrated to live RTX 5090 sm_120a OMMA.SF.16864 vs HMMA.16816 throughput.
        if kt >= 64 and (kt % 64) == 0:
            step = 64 if kt <= 512 else 256
            hp_grid = sorted(set([0, 64, 128, 256, 512, kt] + list(range(0, kt + 1, step))))
            for k_hp in hp_grid:
                if k_hp > kt or ((kt - k_hp) % 64) != 0:
                    continue
                k_fp4 = kt - k_hp
                snr = _comp_snr(k_hp, eps_bf16, k_fp4, eps_fp4)
                # Relative cost per K element: NVFP4 = 0.56, BF16 = 1.00 (+0.03 split overhead if 2 strata)
                rel = (k_hp * 1.0 + k_fp4 * 0.56) / max(kt, 1) + (0.03 if (k_hp > 0 and k_fp4 > 0) else 0.0)
                if k_hp == 0:
                    dom = MixedTensorDomain.uniform(kt, TensorAtom.NVFP4_E2M1, scale_group=16)
                elif k_fp4 == 0:
                    dom = MixedTensorDomain.uniform(kt, TensorAtom.BF16)
                else:
                    dom = MixedTensorDomain((
                        StratumSpec(0, k_hp, TensorAtom.BF16, buf_slot=0),
                        StratumSpec(k_hp, k_fp4, TensorAtom.NVFP4_E2M1, scale_group=16, buf_slot=1, scale_slot=2),
                    ))
                cands.append((rel, snr, dom, dom))
        # Candidate 2: Pure 8@8 FP8 (QMMA.16832 via sm120_einsum_gemm_fp8_e4m3)
        if kt >= 32 and (kt % 32) == 0:
            d_fp8 = MixedTensorDomain.uniform(kt, TensorAtom.FP8_E4M3)
            cands.append((0.64, _comp_snr(0, eps_bf16, kt, eps_fp8), d_fp8, d_fp8))
        # Candidate 3: Pure 16@16 BF16 (full-precision reference stratum at 53.6 dB)
        d_bf = MixedTensorDomain.uniform(kt, TensorAtom.BF16)
        cands.append((1.00, 53.6, d_bf, d_bf))
    else:
        # Apple AIR (M5 Ultra ABI v2: BF16=80 T/s, Mixed[BF16+8@8 INT8]=98.7 T/s, Mixed[BF16+8@4 INT4]=104.6 T/s;
        # M4 Pro ABI v1: BF16 NAX faster than i8 scatter on large compute-bound tiles, i8 faster on BW-bound)
        if kt >= 64 and (kt % 64) == 0:
            step = 64 if kt <= 512 else 256
            hp_grid = sorted(set([0, 64, 128, 256, 512, kt] + list(range(0, kt + 1, step))))
            for k_hp in hp_grid:
                if k_hp > kt or ((kt - k_hp) % 64) != 0:
                    continue
                k_q = kt - k_hp
                # [BF16_hi + 8@8 INT8_lo] (ABI v1 & v2)
                snr8 = _comp_snr(k_hp, eps_bf16, k_q, eps_i8)
                q8_cost = 0.81 if abi_version >= 2 else (0.72 if M <= 64 else 1.25)
                rel8 = (k_hp * 1.0 + k_q * q8_cost) / max(kt, 1) + (0.04 if (k_hp > 0 and k_q > 0) else 0.0)
                if k_hp == 0:
                    d8 = MixedTensorDomain.uniform(kt, TensorAtom.INT8_SYM)
                    cands.append((rel8, snr8, d8, d8))
                elif k_q > 0:
                    d_a = MixedTensorDomain((
                        StratumSpec(0, k_hp, TensorAtom.BF16, buf_slot=0),
                        StratumSpec(k_hp, k_q, TensorAtom.INT8_SYM, buf_slot=1, scale_slot=2),
                    ))
                    cands.append((rel8, snr8, d_a, d_a))
                # [BF16_hi + 8@4 direct-HW INT4_lo] (ABI v2 M5 Ultra/Max!)
                if abi_version >= 2 and k_q > 0:
                    snr4 = _comp_snr(k_hp, eps_bf16, k_q, eps_i4)
                    rel4 = (k_hp * 1.0 + k_q * 0.64) / max(kt, 1) + (0.03 if k_hp > 0 else 0.0)
                    if k_hp == 0:
                        d_a4 = MixedTensorDomain.uniform(kt, TensorAtom.INT8_SYM)
                        d_b4 = MixedTensorDomain.uniform(kt, TensorAtom.INT4_SYM)
                    else:
                        d_a4 = MixedTensorDomain((
                            StratumSpec(0, k_hp, TensorAtom.BF16, buf_slot=0),
                            StratumSpec(k_hp, k_q, TensorAtom.INT8_SYM, buf_slot=1, scale_slot=2),
                        ))
                        d_b4 = MixedTensorDomain((
                            StratumSpec(0, k_hp, TensorAtom.BF16, buf_slot=0),
                            StratumSpec(k_hp, k_q, TensorAtom.INT4_SYM, buf_slot=1, scale_slot=2),
                        ))
                    cands.append((rel4, snr4, d_a4, d_b4))
        d_bf = MixedTensorDomain.uniform(kt, TensorAtom.BF16)
        cands.append((1.00, 53.6, d_bf, d_bf))

    feasible = [c for c in cands if c[1] >= float(min_snr_db)]
    best = min(feasible, key=lambda c: (c[0], -c[1])) if feasible else max(cands, key=lambda c: c[1])
    return best[2], best[3], best[1], best[0]


def solve_optimal_attention_domains(
    sc: "StreamingSoftmaxContract",
    *,
    target: str = "apple_air",
    abi_version: int = 2,
    min_snr_db: float = 28.0,
    channel_norms: Optional[Sequence[float]] = None,
) -> Tuple[MixedTensorDomain, MixedTensorDomain, MixedTensorDomain, float, float]:
    """Solve the Pareto-optimal BlockSplit ``(q_domain, k_domain, v_domain)`` for ANY
    ``StreamingSoftmaxContract``, calibrated to live SM120 SASS & Apple AIR measurements."""
    dk, dv = int(sc.D_k), int(sc.D_v)
    d_bf_k = MixedTensorDomain.uniform(dk, TensorAtom.BF16)
    d_bf_v = MixedTensorDomain.uniform(dv, TensorAtom.BF16)
    cands: List[Tuple[float, float, MixedTensorDomain, MixedTensorDomain, MixedTensorDomain]] = []

    if target == "sm120_sass":
        # Live RTX 5090 sm_120a measured throughput & SNR:
        #  - Full 8@8 FP8 (QMMA both Q@K^T and P@V): 338 T/s (rel 0.61), 28.5 dB
        #  - Literal 4@4 NVFP4 (OMMA.SF.16864):     285 T/s (rel 0.72), 30.3 dB
        #  - Literal 8@8 INT8 (IMMA.16832):         237 T/s (rel 0.87), 49.0 dB
        #  - Mixed [BF16:64 + 4@4 NVFP4:64]:        206 T/s (rel 0.99), Zipf-weighted ~36.5 dB
        #  - TMA 4D 16@16 BF16 (HMMA.16816):        207 T/s (rel 1.00), 53.6 dB
        if dk == 128 and dv == 128 and sc.softcap == 0.0 and sc.window_size == 0 and not sc.save_lse:
            d_fp8 = MixedTensorDomain.uniform(dk, TensorAtom.FP8_E4M3)
            cands.append((0.61, 28.5, d_fp8, d_fp8, d_fp8))
            d_fp4 = MixedTensorDomain.uniform(dk, TensorAtom.NVFP4_E2M1, scale_group=16)
            cands.append((0.72, 30.3, d_fp4, d_fp4, d_bf_v))
            d_i8 = MixedTensorDomain.uniform(dk, TensorAtom.INT8_SYM)
            cands.append((0.87, 49.0, d_i8, d_i8, d_bf_v))
            # Intra-tensor mixed [BF16:64 + 4@4 NVFP4:64]
            energies = _zipf_channel_energies(dk, channel_norms)
            tot_e = max(sum(energies), 1e-12)
            e_hi = sum(energies[:64])
            e_lo = tot_e - e_hi
            mx_snr = 10.0 * math.log10(tot_e / max(e_hi * (10.0 ** -5.36) + e_lo * (10.0 ** -3.03), 1e-30))
            d_mx = MixedTensorDomain((
                StratumSpec(0, 64, TensorAtom.BF16, buf_slot=0),
                StratumSpec(64, 64, TensorAtom.NVFP4_E2M1, scale_group=16, buf_slot=1, scale_slot=2),
            ))
            cands.append((0.99, mx_snr, d_mx, d_mx, d_bf_v))
        cands.append((1.00, 53.6, d_bf_k, d_bf_k, d_bf_v))
    else:
        # Live Apple M5 Ultra (ABI v2) & M4 Pro (ABI v1) measured throughput & SNR:
        #  - M5 Ultra literal 8@8 INT8 (dv_i8_dv_i8_i32_v2 + TG-SRAM): 65.4-79.0 T/s (rel 0.96), 49.8 dB
        #  - M5 Ultra 16@16 BF16 (dv_b16_dv_b16_f32_v2 + alpha_skip): 63.9-75.5 T/s (rel 1.00), 52.7 dB
        #  - M4 Pro (ABI v1): BF16 5.47 T/s (rel 1.00) vs INT8 1.70 T/s (rel 3.20)
        if dk == 128 and dv == 128 and sc.softcap == 0.0 and sc.window_size == 0 and not sc.save_lse:
            d_i8 = MixedTensorDomain.uniform(dk, TensorAtom.INT8_SYM)
            i8_cost = 0.96 if abi_version >= 2 else 3.20
            cands.append((i8_cost, 49.8, d_i8, d_i8, d_bf_v))
        cands.append((1.00, 52.7, d_bf_k, d_bf_k, d_bf_v))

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
    ``PassSolveOptimalBlockSplitDtypes``, invokes ``solve_optimal_attention_domains`` directly.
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

    # Apple AIR (M5 Ultra / M5 Max / M4 Pro): BQ=32, BKV=64 + full D_v residency -> 12.4 KB TG SRAM
    # (2 concurrent TGs/core on Apple GPU, zero 2x Q@K^T redundancy, beats Apple MPS SDPA causal!).
    bq = 32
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
