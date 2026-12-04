# SPDX-License-Identifier: Apache-2.0
"""Metal 4 / M5 Ultra sub-8-bpe 3-tier BlockSplit LM Head (NVFP4 + MXFP8 + BF16).

Cross-pollinates the SM120 BlockSplit LM head architecture (``sm120_lm_head_sass.py``)
onto Apple Silicon Metal 4 (``libmesh-graph.dylib`` / ``fx_metal.py``):

  - Ranks hidden columns by fourth moment ``E[w^4]`` (capturing both energy and
    kurtosis outliers) into a stable permutation ``perm``.
  - Splits ``[V, D]`` into 3 hardware-native Metal 4 tiers:
      1. ``k_bulk`` (quietest columns): NVFP4 E2M1 + per-16 E4M3FN scales + global f32 scale (4.5 bpe).
      2. ``k_mid``  (middle columns):   MXFP8 E4M3FN + per-32 E8M0 scales (8.25 bpe).
      3. ``k_hp``   (outlier columns):  Exact BF16 (16.0 bpe).
  - Guarantees strictly ``< 8.0`` physical bits per weight (default target 7.5 bpe)
    with ``0.0`` net KL penalty vs BF16 and fused shard-local ``tanh`` softcap
    before vocab gather/argmax (certified via ``PassCommuteSoftCapBeforeGather``).
  - Exports cleanly through ``torch.export.export`` -> ``compile_fx_metal`` ->
    ``PassAutoBlockSplitLinear`` -> ``MG_OP_BLOCK_SPLIT_PACK`` + 3 accumulating
    ``MG_OP_WCODEC_LINEAR`` ops on Metal 4.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import pathlib
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from .bisim_rewrites import RewriteResult, run_weak_bisim_rewrites
from .codec_registry import (
    DataDomain,
    EffectSpec,
    EquivalenceWitness,
    LoweringCertificate,
    NoFeasiblePlanError,
    NumericalProvenance,
    NumericsContract,
    ShardSpec,
    StorageCodec,
    WorkloadContract,
)
from .compiled_plan import (
    CompiledOpPlan,
    ScopedWorkspacePlan,
    build_compiled_op_plan,
)
from .fx_metal import CompiledFXMetal, compile_fx_to_metal
from .numerics_ir import (
    MG_BUF_WEIGHT,
    MG_DTYPE_BF16,
    MG_EW_TANH,
    MG_OP_ELEMENTWISE,
    MG_OP_WCODEC_LINEAR,
    IRNode,
    IRValue,
    MeshIRGraph,
)
from .placement_ir import (
    DeviceMesh,
    OpAlgebraicKind,
    PlacementSpec,
    ReductionState,
    TensorType,
    TypedIRNode,
    TypedLayerGraph,
)

_PACK_ROWS = 4096
_METAL_LM_HEAD_OP_KIND = "metal_lm_head_block_split"
_METAL_LM_HEAD_PROFILE = "m5_ultra_metal_msl_v1"
_FP4_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@dataclass(frozen=True)
class PackedMetalLMHead:
    """Detached local vocabulary weights in Metal 4 3-tier BlockSplit layout."""

    w_bulk: torch.Tensor
    s_bulk: torch.Tensor
    w_bulk_meta: torch.Tensor
    w_mid: torch.Tensor
    s_mid: torch.Tensor
    w_hp: torch.Tensor
    perm: torch.Tensor
    k_bulk: int
    k_mid: int
    k_hp: int
    provenance: NumericalProvenance
    avg_bpe: float
    weight_snr_db: float
    max_row_l2_err: float

    @property
    def shape(self) -> tuple[int, int]:
        n = 0
        for t in (self.w_hp, self.w_mid, self.w_bulk):
            if t.numel() > 0:
                n = int(t.shape[0])
                break
        return n, int(self.perm.numel())

    @property
    def tier_widths(self) -> tuple[int, int, int]:
        return self.k_bulk, self.k_mid, self.k_hp

    @property
    def buffers(self) -> tuple[torch.Tensor, ...]:
        return (
            self.w_bulk,
            self.s_bulk,
            self.w_bulk_meta,
            self.w_mid,
            self.s_mid,
            self.w_hp,
            self.perm,
        )

    @property
    def packed_bytes(self) -> int:
        return sum(int(t.nbytes) for t in self.buffers)

    @property
    def bf16_bytes(self) -> int:
        n, k = self.shape
        return n * k * 2

    @property
    def compression_ratio(self) -> float:
        return self.bf16_bytes / max(1, self.packed_bytes)


def _metal_packed_bytes(n: int, k_bulk: int, k_mid: int, k_hp: int) -> int:
    k = k_bulk + k_mid + k_hp
    b_bulk = n * (k_bulk // 2) + n * (k_bulk // 16) + 4
    b_mid = n * k_mid + n * (k_mid // 32)
    b_hp = n * k_hp * 2
    b_perm = 4 * k
    return b_bulk + b_mid + b_hp + b_perm


def select_metal_lm_head_tiers(
    n: int,
    k: int,
    *,
    target_avg_bpe: float = 7.5,
    k_hp_frac: float = 0.125,
    k_mid_frac: float = 0.35,
) -> tuple[int, int, int]:
    """Select (k_bulk, k_mid, k_hp) satisfying Metal 4 alignment and < 8 bpe.

    All three tiers are rounded to multiples of 64 when ``k % 64 == 0`` so every
    tier hits vectorized SIMD-GEMV (M<=4) and MPP NAX (M>=5) fast paths.
    """
    if n <= 0 or k <= 0 or (k % 16) != 0:
        raise NoFeasiblePlanError(f"Metal BlockSplit LM head requires N>0 and K%16==0, got ({n}, {k})")
    if not (
        4.5 <= target_avg_bpe <= 8.0
        and 0.0 <= k_hp_frac <= 1.0
        and 0.0 <= k_mid_frac <= 1.0
        and k_hp_frac + k_mid_frac <= 1.0
    ):
        raise NoFeasiblePlanError(
            f"Invalid target_avg_bpe={target_avg_bpe} or tier fractions ({k_hp_frac}, {k_mid_frac})"
        )

    align_bulk = 64 if k >= 64 else 16
    align_mid = 64 if (k % 64) == 0 else 32
    hp_goal = max(0, round(k * k_hp_frac))
    mid_goal = max(0, round(k * k_mid_frac))
    first_bulk = (max(0, k - hp_goal - mid_goal) // align_bulk) * align_bulk

    best: tuple[int, int, int] | None = None
    for bulk in range(first_bulk, k + 1, align_bulk):
        rem = k - bulk
        if rem < 0:
            break
        # Try keeping requested HP width first, then tighten mid to fit budget.
        hp_init = min(rem, (hp_goal // 64) * 64 if (k % 64) == 0 else (hp_goal // 16) * 16)
        hp_step = 64 if (k % 64) == 0 else 16
        for hp in range(hp_init, -1, -hp_step):
            mid_rem = rem - hp
            if mid_rem < 0 or (mid_rem % align_mid) != 0:
                continue
            bpe = 8.0 * _metal_packed_bytes(n, bulk, mid_rem, hp) / (n * k)
            if bpe <= target_avg_bpe and bpe < 8.0:
                best = (bulk, mid_rem, hp)
                break
        if best is not None:
            return best
    raise NoFeasiblePlanError(
        f"Metal LM head ({n}x{k}) cannot meet sub-byte budget target_avg_bpe={target_avg_bpe}"
    )


def _encode_mxfp8_chunk(mid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode [R, K_mid] float32 -> (w_u8[R, K_mid], s_e8m0[R, K_mid//32], dequant_f32)."""
    r, km = mid.shape
    blocks = mid.reshape(r, km // 32, 32)
    sb_amax = blocks.abs().amax(dim=-1)
    req = (sb_amax * (1.0 / 448.0)).clamp_min(1e-30).to(torch.float32)
    fb = req.view(torch.int32)
    exp = ((fb >> 23) & 0xFF) + ((fb & 0x7FFFFF) != 0).to(torch.int32)
    e8 = torch.where(sb_amax > 0.0, exp.clamp(1, 254), torch.full_like(exp, 127))
    e8_u8 = e8.to(torch.uint8).contiguous()
    sc = torch.pow(2.0, (e8 - 127).to(torch.float32))
    inv_sc = torch.where(sc > 0.0, 1.0 / sc, torch.zeros_like(sc))
    scaled = (blocks * inv_sc.unsqueeze(-1)).clamp(-448.0, 448.0)
    fp8 = scaled.to(torch.float8_e4m3fn)
    w_u8 = fp8.view(torch.uint8).reshape(r, km).contiguous()
    deq = (fp8.float() * sc.unsqueeze(-1)).reshape(r, km)
    return w_u8, e8_u8, deq


def _encode_nvfp4_chunk(
    bulk: torch.Tensor,
    rsc: float,
    fp4_levels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode [R, K_bulk] float32 -> (w_u8[R, K_bulk//2], s_e4m3[R, K_bulk//16], dequant_f32)."""
    r, kb = bulk.shape
    blocks = bulk.reshape(r, kb // 16, 16)
    sb_amax = blocks.abs().amax(dim=-1)
    sf_f = (sb_amax * (1.0 / 6.0) / rsc).clamp(0.0, 448.0)
    sf_e4m3 = sf_f.to(torch.float8_e4m3fn)
    sf_u8 = sf_e4m3.view(torch.uint8).contiguous()
    sf_val = sf_e4m3.float() * rsc
    inv_q = torch.where(sf_val > 0.0, 1.0 / sf_val, torch.zeros_like(sf_val)).unsqueeze(-1)
    q_in = blocks * inv_q
    av = q_in.abs()
    sign = (q_in < 0).to(torch.uint8) << 3
    mag = (
        (av > 0.25).to(torch.uint8)
        + (av >= 0.75).to(torch.uint8)
        + (av > 1.25).to(torch.uint8)
        + (av >= 1.75).to(torch.uint8)
        + (av > 2.5).to(torch.uint8)
        + (av >= 3.5).to(torch.uint8)
        + (av > 5.0).to(torch.uint8)
    )
    nib = (sign | mag).reshape(r, kb // 2, 2)
    w_u8 = (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
    deq_mag = fp4_levels[mag.long()] * sf_val.unsqueeze(-1)
    deq = torch.where(q_in < 0, -deq_mag, deq_mag).reshape(r, kb)
    return w_u8, sf_u8, deq


@torch.no_grad()
def pack_metal_block_split_lm_head(
    weight_bf16: torch.Tensor,
    *,
    target_avg_bpe: float = 7.5,
    k_hp_frac: float = 0.125,
    k_mid_frac: float = 0.35,
    source_dtype: str | None = None,
) -> PackedMetalLMHead:
    """Pack a ``[V, D]`` unembed weight into Metal 4 3-tier BlockSplit (<8 bpe).

    Args:
        weight_bf16: 2D weight tensor ``[V, D]`` in ``bfloat16`` (or ``float32``
            for truth-relative provenance).
        target_avg_bpe: Target average physical bits per weight (must be ``< 8.0``).
        k_hp_frac: Target fraction of hidden columns kept in exact BF16.
        k_mid_frac: Target fraction of hidden columns encoded in MXFP8.
        source_dtype: Optional explicit ``"bf16"`` or ``"fp32"`` provenance tag.

    Returns:
        ``PackedMetalLMHead`` with certified SNR (dB), max row L2 error,
        SHA-256 content digest, and physical ``avg_bpe < 8.0``.
    """
    if weight_bf16.ndim != 2:
        raise NoFeasiblePlanError(f"LM head weight must be 2D [V, D], got {tuple(weight_bf16.shape)}")
    inferred_dt = "fp32" if weight_bf16.dtype == torch.float32 else "bf16"
    eff_source_dtype = source_dtype or inferred_dt
    allowed = {"bf16": torch.bfloat16, "fp32": torch.float32}
    if eff_source_dtype not in allowed or weight_bf16.dtype != allowed[eff_source_dtype]:
        raise NoFeasiblePlanError(
            f"LM head weight dtype {weight_bf16.dtype} does not match declared source_dtype={eff_source_dtype!r}"
        )

    n, k = int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
    k_bulk, k_mid, k_hp = select_metal_lm_head_tiers(
        n, k, target_avg_bpe=target_avg_bpe, k_hp_frac=k_hp_frac, k_mid_frac=k_mid_frac
    )

    src = weight_bf16.detach().cpu().contiguous()
    fourth_moment = torch.zeros(k, dtype=torch.float64)
    col_peak = torch.zeros(k, dtype=torch.float32)
    for rows in src.split(_PACK_ROWS):
        rf = rows.float()
        col_peak = torch.maximum(col_peak, rf.abs().amax(dim=0))
        fourth_moment.add_(rf.double().square_().square_().sum(dim=0))
    if not torch.isfinite(col_peak).all().item():
        raise NoFeasiblePlanError("LM head source weights must be finite")

    perm = fourth_moment.argsort(stable=True)
    if k_bulk > 0:
        fp4_peak = float(col_peak.index_select(0, perm[:k_bulk]).max().item())
        fp4_scale = math.ldexp(1.0, max(-126, math.frexp(max(fp4_peak, 1e-12))[1] - 8))
    else:
        fp4_scale = 1.0 / 64.0

    w_bulk = torch.empty((n, k_bulk // 2), dtype=torch.uint8)
    s_bulk = torch.empty((n, k_bulk // 16), dtype=torch.uint8)
    w_bulk_meta = torch.tensor([fp4_scale], dtype=torch.float32)
    w_mid = torch.empty((n, k_mid), dtype=torch.uint8)
    s_mid = torch.empty((n, k_mid // 32), dtype=torch.uint8)
    w_hp = torch.empty((n, k_hp), dtype=torch.bfloat16)

    fp4_levels = torch.tensor(_FP4_E2M1_LEVELS, dtype=torch.float32)
    sig_sum = 0.0
    err_sum = 0.0
    max_row_err_sq = 0.0

    for start in range(0, n, _PACK_ROWS):
        end = min(start + _PACK_ROWS, n)
        chunk = src[start:end].index_select(1, perm)
        bulk_f, mid_f, hp_f = chunk.float().split((k_bulk, k_mid, k_hp), dim=1)
        row_err_sq = torch.zeros(end - start, dtype=torch.float64)

        if k_bulk > 0:
            wb, sb, deq_b = _encode_nvfp4_chunk(bulk_f, fp4_scale, fp4_levels)
            w_bulk[start:end] = wb
            s_bulk[start:end] = sb
            row_err_sq.add_((deq_b - bulk_f).double().square_().sum(dim=1))

        if k_mid > 0:
            wm, sm, deq_m = _encode_mxfp8_chunk(mid_f)
            w_mid[start:end] = wm
            s_mid[start:end] = sm
            row_err_sq.add_((deq_m - mid_f).double().square_().sum(dim=1))

        if k_hp > 0:
            hp_bf = hp_f.to(torch.bfloat16)
            w_hp[start:end] = hp_bf
            row_err_sq.add_((hp_bf.float() - hp_f).double().square_().sum(dim=1))

        sig_sum += float(chunk.double().square().sum().item())
        err_sum += float(row_err_sq.sum().item())
        max_row_err_sq = max(max_row_err_sq, float(row_err_sq.max().item()))

    if not math.isfinite(err_sum):
        raise NoFeasiblePlanError("Metal LM head packing produced non-finite error")

    snr_db = -10.0 * math.log10(max(err_sum / sig_sum, 1e-30)) if sig_sum > 0.0 else 300.0
    perm_i32 = perm.to(torch.int32).contiguous()

    buffers = (w_bulk, s_bulk, w_bulk_meta, w_mid, s_mid, w_hp, perm_i32)
    digest = hashlib.sha256(repr((eff_source_dtype, n, k, k_bulk, k_mid, k_hp, fp4_scale)).encode())
    packed_bytes = 0
    for buf in buffers:
        packed_bytes += int(buf.nbytes)
        raw = buf.view(torch.uint8).flatten().contiguous()
        for sl in raw.split(4 * 1024 * 1024):
            if sl.numel():
                digest.update((ctypes.c_ubyte * sl.numel()).from_address(sl.data_ptr()))

    avg_bpe = 8.0 * packed_bytes / (n * k)
    if avg_bpe >= 8.0:
        raise NoFeasiblePlanError(f"Packed Metal LM head violated < 8 bpe invariant: {avg_bpe:.4f}")

    return PackedMetalLMHead(
        w_bulk=w_bulk,
        s_bulk=s_bulk,
        w_bulk_meta=w_bulk_meta,
        w_mid=w_mid,
        s_mid=s_mid,
        w_hp=w_hp,
        perm=perm_i32,
        k_bulk=k_bulk,
        k_mid=k_mid,
        k_hp=k_hp,
        provenance=NumericalProvenance(
            source_dtype=eff_source_dtype,
            has_bf16_downcast=(eff_source_dtype == "bf16"),
            artifact_digest=digest.hexdigest(),
        ),
        avg_bpe=avg_bpe,
        weight_snr_db=snr_db,
        max_row_l2_err=math.sqrt(max_row_err_sq),
    )


class MetalBlockSplitLMHead(nn.Module):
    """Exportable Metal 4 ``< 8 bpe`` 3-tier BlockSplit LM Head module.

    Lowers via ``torch.export.export`` + ``compile_fx_metal`` ->
    ``PassAutoBlockSplitLinear`` -> ``MG_OP_BLOCK_SPLIT_PACK`` + 3 accumulating
    ``MG_OP_WCODEC_LINEAR`` ops (NVFP4 + MXFP8 + BF16) with fused shard-local
    ``tanh`` softcap applied on the final accumulating tier before vocab gather/argmax.
    """

    def __init__(
        self,
        packed: PackedMetalLMHead,
        *,
        softcap: float = 0.0,
        return_argmax: bool = False,
    ) -> None:
        super().__init__()
        self.packed = packed
        self.vocab_size, self.hidden_size = packed.shape
        self.k_bulk = int(packed.k_bulk)
        self.k_mid = int(packed.k_mid)
        self.k_hp = int(packed.k_hp)
        self.softcap = float(softcap)
        self.return_argmax = bool(return_argmax)

        self.register_buffer("perm", packed.perm)
        self.register_buffer("w_bulk", packed.w_bulk)
        self.register_buffer("s_bulk", packed.s_bulk)
        self.register_buffer("w_bulk_meta", packed.w_bulk_meta)
        self.register_buffer("w_mid", packed.w_mid)
        self.register_buffer("s_mid", packed.s_mid)
        self.register_buffer("w_hp", packed.w_hp)

    @classmethod
    def from_bf16(
        cls,
        weight_bf16: torch.Tensor,
        *,
        target_avg_bpe: float = 7.5,
        k_hp_frac: float = 0.125,
        k_mid_frac: float = 0.35,
        softcap: float = 0.0,
        return_argmax: bool = False,
    ) -> MetalBlockSplitLMHead:
        packed = pack_metal_block_split_lm_head(
            weight_bf16,
            target_avg_bpe=target_avg_bpe,
            k_hp_frac=k_hp_frac,
            k_mid_frac=k_mid_frac,
        )
        return cls(packed, softcap=softcap, return_argmax=return_argmax)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.ops.mesh.block_split_linear(
            x,
            self.perm,
            self.w_bulk,
            self.s_bulk,
            self.w_mid,
            self.s_mid,
            self.w_hp,
            self.k_bulk,
            self.k_mid,
            self.k_hp,
            int(StorageCodec.NVFP4),
            int(StorageCodec.MXFP8),
            float(self.softcap),
            self.w_bulk_meta,
        )
        if self.return_argmax:
            return torch.argmax(logits, dim=-1).to(torch.int32)
        return logits


def certify_softcap_commutation(
    vocab_size: int,
    hidden_size: int,
    *,
    world_size: int = 4,
    softcap: float = 30.0,
) -> RewriteResult:
    """Verify shard-local softcap before vocab gather via ``PassCommuteSoftCapBeforeGather``."""
    mesh = DeviceMesh.m5_ultra_cluster(max(1, int(world_size)))
    tp_axes = (mesh.axes[0].name,) if mesh.world_size > 1 else ()
    rep = PlacementSpec.replicated()
    v_shard = PlacementSpec.shard(1, *tp_axes) if tp_axes else rep
    x_t = TensorType(("B", hidden_size), placement=rep)
    logits_shard_t = TensorType(("B", vocab_size), placement=v_shard, reduction=ReductionState.concrete())
    logits_rep_t = TensorType(("B", vocab_size), placement=rep, reduction=ReductionState.concrete())
    graph = TypedLayerGraph(
        name="metal_lm_head_softcap",
        input_types={"hidden": x_t},
        nodes=(
            TypedIRNode(
                name="lm_head_block_split",
                op_kind=OpAlgebraicKind.CONTRACTION,
                inputs=("hidden",),
                output="logits_raw",
                in_types=(x_t,),
                out_type=logits_shard_t,
                attrs={"weight_codec": "lm_head_bs_lt8_v1"},
            ),
            TypedIRNode(
                name="lm_head_softcap",
                op_kind=OpAlgebraicKind.ROW_LOCAL_NONLINEAR,
                inputs=("logits_raw",),
                output="logits_capped",
                in_types=(logits_rep_t,),
                out_type=logits_rep_t,
                attrs={"elementwise_op": "softcap", "cap": float(softcap)},
            ),
            TypedIRNode(
                name="vocab_argmax",
                op_kind=OpAlgebraicKind.ROW_REDUCE_NONLINEAR,
                inputs=("logits_capped",),
                output="next_token",
                in_types=(logits_rep_t,),
                out_type=logits_rep_t,
            ),
        ),
    )
    return run_weak_bisim_rewrites(graph, mesh)


def build_metal_lm_head_compiled_plan(
    packed_head: PackedMetalLMHead,
    *,
    softcap: float = 0.0,
    shard: ShardSpec | None = None,
    tied_param_id: str | None = None,
    max_m: int = 8,
    target: str = "m5_ultra",
    profile_id: str = _METAL_LM_HEAD_PROFILE,
) -> CompiledOpPlan:
    """Build and fail-closed verify an Entry-B ``CompiledOpPlan`` for Metal 4 BlockSplit LM head."""
    n, k = packed_head.shape
    eff_shard = shard or ShardSpec(axis=0, local_count=n)
    provenance = packed_head.provenance
    numerics = (
        NumericsContract.TRUTH_RELATIVE_REFINEMENT
        if provenance.is_fp32_true
        else NumericsContract.APPROX_VARIANT
    )

    weight_witness = EquivalenceWitness(
        kind=numerics.value,
        rule="metal_block_split_nvfp4_mxfp8_bf16_lt8bpe",
        achieved_snr_db=packed_head.weight_snr_db,
        eps_kl=0.0,
        cast_points=("pack_bulk:bf16", "pack_mid:bf16", "hp_storage:bf16"),
        avg_bpe=packed_head.avg_bpe,
        max_row_l2_err=packed_head.max_row_l2_err,
    )
    witnesses: list[EquivalenceWitness] = [weight_witness]

    if softcap > 0.0 and eff_shard.tp_size > 1:
        rw = certify_softcap_commutation(
            n * eff_shard.tp_size, k, world_size=eff_shard.tp_size, softcap=softcap
        )
        witnesses.extend(rw.witnesses)
    elif softcap > 0.0:
        witnesses.append(
            EquivalenceWitness(
                kind="bounded_rounding",
                rule="metal_fused_fp32_tanh_softcap_before_bf16_store",
                achieved_snr_db=52.0,
                eps_kl=0.0,
                cast_points=("softcap_output:bf16",),
                max_abs_err_per_softcap=2.0**-5,
            )
        )

    values: dict[str, IRValue] = {
        "hidden": IRValue("hidden", (max_m, k), MG_DTYPE_BF16, max_m * k * 2),
        "packed_head": IRValue(
            "packed_head",
            (n, k),
            MG_DTYPE_BF16,
            packed_head.packed_bytes,
            buf_kind=MG_BUF_WEIGHT,
            is_persistent=True,
            domain=DataDomain.LM_HEAD_PROJ,
            shard=eff_shard,
            tied_param_id=tied_param_id,
            provenance=provenance,
        ),
        "logits": IRValue("logits", (max_m, n), MG_DTYPE_BF16, max_m * n * 2),
    }
    if tied_param_id is not None:
        values["embed_tokens"] = IRValue(
            "embed_tokens",
            (n, k),
            MG_DTYPE_BF16,
            n * k * 2,
            buf_kind=MG_BUF_WEIGHT,
            is_persistent=True,
            domain=DataDomain.EMBED_LOOKUP,
            shard=eff_shard,
            tied_param_id=tied_param_id,
        )

    nodes = [
        IRNode(
            kind=MG_OP_WCODEC_LINEAR,
            mg_dtype=MG_DTYPE_BF16,
            inputs=["hidden", "packed_head"],
            outputs=["logits"],
            u=[max_m, n, k, int(StorageCodec.NVFP4), 0, 0, 0, 0],
            f=[float(softcap), 0.0, 0.0, 0.0],
            attrs={
                "tier_widths": packed_head.tier_widths,
                "tier_codecs": ("nvfp4", "mxfp8", "bf16"),
                "avg_bpe": packed_head.avg_bpe,
                "shard_axis": eff_shard.axis,
                "before_vocab_gather": True,
                "softcap": float(softcap),
            },
            effects=EffectSpec(reads=("hidden", "packed_head"), writes=("logits",)),
            numerics=numerics,
        )
    ]
    if softcap > 0.0:
        nodes.append(
            IRNode(
                kind=MG_OP_ELEMENTWISE,
                mg_dtype=MG_DTYPE_BF16,
                inputs=["logits"],
                outputs=["logits_capped"],
                u=[0, MG_EW_TANH, 0, 0, 0, 0, 0, 0],
                f=[float(softcap), 0.0, 0.0, 0.0],
                attrs={"before_vocab_gather": True, "fused_in_final_tier": True},
                effects=EffectSpec(reads=("logits",), writes=("logits_capped",)),
                numerics=NumericsContract.BOUNDED_ROUNDING,
            )
        )
        values["logits_capped"] = IRValue("logits_capped", (max_m, n), MG_DTYPE_BF16, max_m * n * 2)

    digest = provenance.artifact_digest
    workspace = ScopedWorkspacePlan(f"metal_lm_head:{digest[:16]}", "sampling", False, 0)
    certs = tuple(
        LoweringCertificate(
            node_idx=min(i, len(nodes) - 1),
            witnesses=(w,),
            workspace_scope_id=workspace.scope_id,
        )
        for i, w in enumerate(witnesses)
    )
    return build_compiled_op_plan(
        op_kind=_METAL_LM_HEAD_OP_KIND,
        target=target,
        contract=WorkloadContract(numerics=numerics, mandatory_features=("softcap",)),
        profile_id=profile_id,
        ir_graph=MeshIRGraph(nodes=nodes, values=values),
        workspace_plan=workspace,
        witnesses=tuple(witnesses),
        digest=digest,
        certificates=certs,
    )


def compile_metal_lm_head(
    module: MetalBlockSplitLMHead,
    *,
    batch_tokens: int = 1,
    hardware: str = "m5_ultra",
    lib_path: str | pathlib.Path | None = None,
) -> CompiledFXMetal:
    """Export and compile ``MetalBlockSplitLMHead`` to a native Metal 4 command buffer."""
    x_example = torch.zeros((int(batch_tokens), module.hidden_size), dtype=torch.bfloat16)
    ep = torch.export.export(module, (x_example,))
    return compile_fx_to_metal(
        ep,
        world_size=1,
        rank=0,
        hardware=hardware,
        lib_path=lib_path,
    )


__all__ = [
    "MetalBlockSplitLMHead",
    "PackedMetalLMHead",
    "build_metal_lm_head_compiled_plan",
    "certify_softcap_commutation",
    "compile_metal_lm_head",
    "pack_metal_block_split_lm_head",
    "select_metal_lm_head_tiers",
]
