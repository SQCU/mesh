# SPDX-License-Identifier: Apache-2.0
"""Entry B vocabulary-row projection over detached SM120 BlockSplit weights."""

from __future__ import annotations

import ctypes
import hashlib
import math
from collections.abc import Callable
from ctypes import c_float
from dataclasses import dataclass
from typing import Literal

import torch

from .codec_registry import (
    RAD_FWHT64_BASIS,
    DataDomain,
    EffectSpec,
    EquivalenceWitness,
    LoweringCertificate,
    NoFeasiblePlanError,
    NumericalProvenance,
    NumericsContract,
    ShardSpec,
    WorkloadContract,
)
from .compiled_plan import CompiledOpPlan, EntrypointKind, ScopedWorkspacePlan
from .numerics_ir import (
    MG_BUF_WEIGHT,
    MG_DTYPE_BF16,
    MG_DTYPE_F32,
    MG_EW_TANH,
    MG_OP_ELEMENTWISE,
    MG_OP_LINEAR,
    IRNode,
    IRValue,
    MeshIRGraph,
)
from .sm120_runtime import (
    BLOCK_SPLIT_TILED_MAX_M,
    block_split_tiled_bf16,
    block_split_tiled_shape_supported,
    valid_block_split_softcap,
)

SoftcapMode = Literal["none", "fp32_fused_mufu", "exact_bf16_subnormal_guard"]
_PROFILE = "sm120_sass_block_split_tiled_v1"
_TARGET = "sm120_rtx5090"
_OP_KIND = "lm_head_block_split"
_PACK_ROWS = 1024
_FP4_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@dataclass(frozen=True)
class PackedLMHead:
    """Detached local vocabulary weights in the tiled BlockSplit ABI.

    The row error bounds the real-valued projection error due to weight
    encoding. Activation FWHT rounding and kernel arithmetic are separate.
    Treat packed buffers as read-only once the artifact is built.
    """

    w_fp4: torch.Tensor
    sf_fp4: torch.Tensor
    inv_scale_fp4: torch.Tensor
    w_fp8: torch.Tensor
    s_fp8: torch.Tensor
    w_hp: torch.Tensor
    perm: torch.Tensor
    provenance: NumericalProvenance
    avg_bpe: float
    weight_snr_db: float
    max_row_l2_err: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.w_hp.shape[0], self.perm.numel()

    @property
    def tier_widths(self) -> tuple[int, int, int]:
        return 2 * self.w_fp4.shape[1], self.w_fp8.shape[1], self.w_hp.shape[1]

    @property
    def buffers(self) -> tuple[torch.Tensor, ...]:
        return (
            self.w_fp4,
            self.sf_fp4,
            self.inv_scale_fp4,
            self.w_fp8,
            self.s_fp8,
            self.w_hp,
            self.perm,
        )


def _packed_bytes(n: int, k_fp4: int, k_fp8: int, k_hp: int) -> int:
    return (
        n * (k_fp4 // 2 + k_fp8 + 2 * k_hp)
        + ((n + 127) // 128) * 128 * (k_fp4 // 16)
        + 4 * n * bool(k_fp8)
        + 8
        + 4 * (k_fp4 + k_fp8 + k_hp)
    )


def _select_tiers(
    n: int, k: int, target_avg_bpe: float, k_hp_frac: float, k_fp8_frac: float
) -> tuple[int, int, int]:
    hp_goal, mid_goal = round(k * k_hp_frac), round(k * k_fp8_frac)
    first_bulk = max(0, k - hp_goal - mid_goal) // 64 * 64
    for bulk in range(first_bulk, k + 1, 64):
        mid = max(0, k - bulk - hp_goal) // 16 * 16
        hp = k - bulk - mid
        bpe = 8 * _packed_bytes(n, bulk, mid, hp) / (n * k)
        if bpe <= target_avg_bpe and bpe < 8.0:
            return bulk, mid, hp
    raise NoFeasiblePlanError("LM head cannot meet the physical bits-per-weight budget")


def _fwht64(x: torch.Tensor) -> torch.Tensor:
    for stride in (1, 2, 4, 8, 16, 32):
        low, high = x.unflatten(-1, (-1, 2, stride)).unbind(-2)
        x = torch.stack((low + high, low - high), dim=-2).flatten(-3)
    return x * 0.125


@torch.no_grad()
def pack_lm_head_block_split(
    weight: torch.Tensor,
    *,
    target_avg_bpe: float = 6.5,
    k_hp_frac: float = 0.0625,
    k_fp8_frac: float = 0.1875,
    source_dtype: str = "bf16",
) -> PackedLMHead:
    """Pack an [N_local, K] shard and certify error against its input weights.

    FP32 provenance requires the original FP32 tensor. Each tier is encoded
    directly from that source, including the final BF16 encoding of the HP tier.
    A BF16 input converted to FP32 by its caller does not establish provenance.
    """
    source_torch_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}
    if weight.ndim != 2 or weight.dtype != source_torch_dtype.get(source_dtype):
        raise NoFeasiblePlanError("LM head source shape or declared dtype is invalid")
    n, k = weight.shape
    if not block_split_tiled_shape_supported(k, 0, 0, k, n):
        raise NoFeasiblePlanError("LM head exceeds tiled BlockSplit shape limits")
    if not (
        0.0 < target_avg_bpe <= 8.0
        and 0.0 <= k_hp_frac <= 1.0
        and 0.0 <= k_fp8_frac <= 1.0
        and k_hp_frac + k_fp8_frac <= 1.0
    ):
        raise NoFeasiblePlanError("Invalid LM head packing budget or tier fractions")
    k_fp4, k_fp8, k_hp = _select_tiers(n, k, target_avg_bpe, k_hp_frac, k_fp8_frac)

    source = weight.detach()
    fourth_moment = source.new_zeros(k, dtype=torch.float64)
    column_peak = source.new_zeros(k, dtype=torch.float32)
    for rows in source.split(_PACK_ROWS):
        column_peak = torch.maximum(column_peak, rows.abs().amax(dim=0).float())
        fourth_moment.add_(rows.double().square_().square_().sum(dim=0))
    if not torch.isfinite(column_peak).all().item():
        raise NoFeasiblePlanError("LM head source weights must be finite")
    # E[w^4] ranks by both energy and kurtosis; stable ties preserve column order.
    perm = fourth_moment.argsort(stable=True)
    signs = source.new_tensor(
        [2 * ((RAD_FWHT64_BASIS.rad_sign_mask >> i) & 1) - 1 for i in range(64)],
        dtype=torch.float64,
    )
    fp4_levels = source.new_tensor(_FP4_MAGNITUDES, dtype=torch.float64)
    fp4_midpoints = (fp4_levels[1:] + fp4_levels[:-1]) * 0.5
    # A power of two keeps the global dequantization exact in the weight model.
    fp4_peak = column_peak.index_select(0, perm[:k_fp4]).max().item()
    fp4_scale = math.ldexp(1.0, max(-126, math.frexp(fp4_peak)[1] - 8))
    inv_scale_fp4 = source.new_tensor([1.0, fp4_scale], dtype=torch.float32)
    blocks = k_fp4 // 64
    w_fp4 = source.new_empty((n, k_fp4 // 2), dtype=torch.uint8)
    sf_fp4 = source.new_empty(((n + 127) // 128, blocks, 32, 4, 4), dtype=torch.uint8)
    w_fp8 = source.new_empty((n, k_fp8), dtype=torch.float8_e4m3fn)
    s_fp8 = source.new_empty(n if k_fp8 else 0, dtype=torch.float32)
    w_hp = source.new_empty((n, k_hp), dtype=torch.bfloat16)
    stats = source.new_zeros(3, dtype=torch.float64)
    for start in range(0, n, _PACK_ROWS):
        end = min(start + _PACK_ROWS, n)
        bulk, mid, hp = (
            source[start:end]
            .index_select(1, perm)
            .double()
            .split((k_fp4, k_fp8, k_hp), dim=1)
        )
        row_error_sq = source.new_zeros(end - start, dtype=torch.float64)
        if k_fp4:
            rotated = _fwht64(bulk.reshape(end - start, blocks, 64) * signs)
            groups = rotated.reshape(end - start, k_fp4 // 16, 16)
            normalized = groups / fp4_scale
            scale = (normalized.abs().amax(dim=-1) / 6).float().to(torch.float8_e4m3fn)
            dequant = scale.double().unsqueeze(-1)
            magnitude = normalized.abs() / torch.where(dequant > 0, dequant, 1.0)
            code = torch.bucketize(magnitude, fp4_midpoints)
            decoded = torch.copysign(fp4_levels[code] * dequant * fp4_scale, groups)
            row_error_sq.add_((decoded - groups).square_().sum(dim=(1, 2)))
            nibbles = code.to(torch.uint8) | ((groups < 0).to(torch.uint8) << 3)
            nibbles = nibbles.reshape(end - start, k_fp4)
            w_fp4[start:end] = nibbles[:, ::2] | (nibbles[:, 1::2] << 4)
            scale_rows = torch.nn.functional.pad(
                scale.view(torch.uint8), (0, 0, 0, (start - end) % 128)
            )
            sf_fp4[start // 128 : (end + 127) // 128] = scale_rows.reshape(
                -1, 4, 32, blocks, 4
            ).permute(0, 3, 2, 1, 4)
        if k_fp8:
            scale = (mid.abs().amax(dim=-1) / 448).float()
            scale.clamp_min_(torch.finfo(torch.float32).tiny)
            encoded = (
                (mid / scale[:, None]).clamp_(-448, 448).float().to(torch.float8_e4m3fn)
            )
            w_fp8[start:end] = encoded
            s_fp8[start:end] = scale
            row_error_sq.add_(
                (encoded.double() * scale[:, None] - mid).square_().sum(dim=1)
            )
        encoded_hp = hp.to(torch.bfloat16)
        w_hp[start:end] = encoded_hp
        row_error_sq.add_((encoded_hp.double() - hp).square_().sum(dim=1))
        stats[0].add_(bulk.square().sum() + mid.square().sum() + hp.square().sum())
        stats[1].add_(row_error_sq.sum())
        stats[2].copy_(torch.maximum(stats[2], row_error_sq.max()))

    signal, noise, max_error_sq = stats.tolist()
    if not math.isfinite(noise):
        raise NoFeasiblePlanError("LM head storage encoding overflowed")
    # Cap the reported SNR at 300 dB, including zero-error artifacts.
    snr_db = -10 * math.log10(max(noise / signal, 1e-30)) if signal else 300.0
    perm = perm.to(torch.int32)
    buffers = (w_fp4, sf_fp4, inv_scale_fp4, w_fp8, s_fp8, w_hp, perm)
    digest = hashlib.sha256(repr((source_dtype, n, k, k_fp4, k_fp8, k_hp)).encode())
    packed_bytes = 0
    for buffer in buffers:
        packed_bytes += buffer.nbytes
        raw = buffer.view(torch.uint8).flatten()
        for chunk in raw.split(4 * 1024 * 1024):
            c_cpu = chunk.cpu().contiguous()
            if c_cpu.numel():
                digest.update((ctypes.c_ubyte * c_cpu.numel()).from_address(c_cpu.data_ptr()))

    return PackedLMHead(
        *buffers,
        provenance=NumericalProvenance(
            source_dtype=source_dtype,
            has_bf16_downcast=source_dtype == "bf16",
            artifact_digest=digest.hexdigest(),
        ),
        avg_bpe=8 * packed_bytes / (n * k),
        weight_snr_db=snr_db,
        max_row_l2_err=math.sqrt(max_error_sq),
    )


def _softcap_witness(mode: SoftcapMode) -> EquivalenceWitness:
    if mode == "none":
        return EquivalenceWitness(
            "weak_bisim",
            "Identity epilogue (no logit softcap)",
            cast_points=(),
        )
    if mode == "fp32_fused_mufu":
        # For finite FP32 accumulators, bound the difference from the BF16
        # epilogue by cap/32. The two input roundings are attenuated by tanh
        # (|t * tanh'(t)| <= 1/2), with out-of-range inputs saturating. Include
        # BF16 activation/output rounding on both paths, FP32 scale rounding,
        # and NVIDIA's tanh.approx.f32 relative error allowance (2**-11).
        return EquivalenceWitness(
            "bounded_rounding",
            "FP32 reciprocal multiply, MUFU.TANH and scale before BF16 store",
            cast_points=("softcap_output:bf16",),
            max_abs_err_per_softcap=2.0**-5,
        )
    if mode == "exact_bf16_subnormal_guard":
        return EquivalenceWitness(
            "weak_bisim",
            "BF16 softcap with abs(scaled) < 0.0078125 tanh bypass",
            cast_points=(
                "projection:bf16",
                "scaled:bf16",
                "activated:bf16",
                "softcap_output:bf16",
            ),
        )
    raise NoFeasiblePlanError(f"Unsupported LM head softcap mode: {mode!r}")


@dataclass(frozen=True, kw_only=True)
class LMHeadCompiledPlan(CompiledOpPlan):
    """Certified local logits program for a disjoint, vocabulary-row shard."""

    shard: ShardSpec
    tier_widths: tuple[int, int, int]
    softcap_mode: SoftcapMode = "fp32_fused_mufu"
    require_sub_byte: bool = True
    max_m_override: int | None = None

    @property
    def max_m(self) -> int:
        return (
            self.max_m_override
            if self.max_m_override is not None
            else BLOCK_SPLIT_TILED_MAX_M
        )

    def verify(self) -> None:
        if (
            self.op_kind != _OP_KIND
            or self.entrypoint is not EntrypointKind.COMPILED_OP_PLAN
            or self.profile_id != _PROFILE
            or self.target != _TARGET
        ):
            raise NoFeasiblePlanError("Invalid LM head Entry B profile")
        n, k = self.shard.local_count, sum(self.tier_widths)
        if not block_split_tiled_shape_supported(k, *self.tier_widths, n):
            raise NoFeasiblePlanError("LM head exceeds tiled BlockSplit shape limits")
        if (
            self.shard.axis != 0
            or not 0 <= self.shard.tp_rank < self.shard.tp_size
            or self.shard.local_start < 0
        ):
            raise NoFeasiblePlanError("LM head requires disjoint vocabulary-row shards")
        head = self.ir_graph.values.get("packed_head")
        embedding = self.ir_graph.values.get("embed_tokens")
        if (
            head is None
            or head.domain != DataDomain.LM_HEAD_PROJ
            or head.alias_of is not None
            or head.provenance is None
            or head.provenance.artifact_digest != self.digest
            or not self.digest
            or head.shape != (n, k)
            or head.shard != self.shard
            or head.nbytes != _packed_bytes(n, *self.tier_widths)
            or (head.tied_param_id is None) != (embedding is None)
            or (
                embedding is not None
                and (
                    embedding.domain != DataDomain.EMBED_LOOKUP
                    or embedding.tied_param_id != head.tied_param_id
                    or embedding.alias_of is not None
                    or embedding.shape != head.shape
                    or embedding.shard != self.shard
                    or embedding.mg_dtype != MG_DTYPE_BF16
                )
            )
        ):
            raise NoFeasiblePlanError(
                "Invalid LM head artifact or tied-weight identity"
            )
        if self.softcap_mode == "none":
            if len(self.witnesses) != 2 or len(self.ir_graph.nodes) != 1:
                raise NoFeasiblePlanError(
                    "Uncapped LM head requires a single projection node and identity "
                    "epilogue witness"
                )
            weight_witness, softcap_witness = self.witnesses
            (projection,) = self.ir_graph.nodes
            if (
                weight_witness.avg_bpe != 8 * head.nbytes / (n * k)
                or weight_witness.max_row_l2_err is None
                or not math.isfinite(weight_witness.max_row_l2_err)
                or weight_witness.max_row_l2_err < 0
                or softcap_witness != _softcap_witness("none")
                or self.contract.numerics.value != weight_witness.kind
                or (
                    self.contract.numerics is NumericsContract.TRUTH_RELATIVE_REFINEMENT
                )
                != head.provenance.is_fp32_true
                or "softcap" in self.contract.mandatory_features
                or projection.kind != MG_OP_LINEAR
                or projection.mg_dtype != MG_DTYPE_BF16
                or projection.inputs != ["hidden", "packed_head"]
                or projection.outputs != ["logits"]
                or projection.attrs.get("tier_widths") != self.tier_widths
                or projection.attrs.get("shard_axis") != self.shard.axis
                or projection.effects.collective is not None
            ):
                raise NoFeasiblePlanError("Invalid LM head numerical certificate")
        else:
            if len(self.witnesses) != 2 or len(self.ir_graph.nodes) != 2:
                raise NoFeasiblePlanError(
                    "LM head requires projection and softcap certificates"
                )
            weight_witness, softcap_witness = self.witnesses
            projection, epilogue = self.ir_graph.nodes
            if (
                weight_witness.avg_bpe != 8 * head.nbytes / (n * k)
                or weight_witness.max_row_l2_err is None
                or not math.isfinite(weight_witness.max_row_l2_err)
                or weight_witness.max_row_l2_err < 0
                or softcap_witness != _softcap_witness(self.softcap_mode)
                or self.contract.numerics.value != weight_witness.kind
                or (
                    self.contract.numerics is NumericsContract.TRUTH_RELATIVE_REFINEMENT
                )
                != head.provenance.is_fp32_true
                or projection.kind != MG_OP_LINEAR
                or projection.inputs != ["hidden", "packed_head"]
                or projection.attrs.get("tier_widths") != self.tier_widths
                or projection.attrs.get("shard_axis") != self.shard.axis
                or epilogue.kind != MG_OP_ELEMENTWISE
                or epilogue.u[1:2] != [MG_EW_TANH]
                or epilogue.inputs != projection.outputs
                or epilogue.attrs.get("softcap_mode") != self.softcap_mode
                or epilogue.attrs.get("before_vocab_gather") is not True
                or any(
                    node.effects.collective is not None for node in self.ir_graph.nodes
                )
            ):
                raise NoFeasiblePlanError("Invalid LM head numerical certificate")
        if self.require_sub_byte and head.nbytes >= n * k:
            raise NoFeasiblePlanError("LM head requires strictly fewer than 8 bpe")
        super().verify()

    def check_artifact(self, packed: PackedLMHead) -> None:
        """Check the immutable artifact identity and ABI geometry."""
        if (
            packed.provenance != self.ir_graph.values["packed_head"].provenance
            or packed.shape != (self.shard.local_count, sum(self.tier_widths))
            or packed.tier_widths != self.tier_widths
        ):
            raise NoFeasiblePlanError("Packed LM head does not match the compiled plan")


def build_lm_head_compiled_plan(
    packed_head: PackedLMHead,
    *,
    softcap_mode: SoftcapMode = "fp32_fused_mufu",
    shard: ShardSpec | None = None,
    tied_param_id: str | None = None,
    require_sub_byte: bool = True,
    require_truth_relative_refinement: bool = False,
    max_m: int | None = None,
) -> LMHeadCompiledPlan:
    """Build and verify the standalone Entry B plan for one vocabulary shard."""
    n, k = packed_head.shape
    if shard is None:
        shard = ShardSpec(axis=0, local_count=n)
    provenance = packed_head.provenance
    if require_truth_relative_refinement and not provenance.is_fp32_true:
        raise NoFeasiblePlanError(
            "LM head truth-relative refinement requires FP32 provenance"
        )
    numerics = (
        NumericsContract.TRUTH_RELATIVE_REFINEMENT
        if provenance.is_fp32_true
        else NumericsContract.APPROX_VARIANT
    )
    weight_witness = EquivalenceWitness(
        numerics.value,
        "BlockSplit weight encoding with logit L-inf <= max_row_l2_err * ||x||_2",
        achieved_snr_db=packed_head.weight_snr_db,
        cast_points=("fp4_activation_fwht:bf16", "hp_storage:bf16"),
        avg_bpe=packed_head.avg_bpe,
        max_row_l2_err=packed_head.max_row_l2_err,
    )
    softcap_witness = _softcap_witness(softcap_mode)
    has_softcap = softcap_mode != "none"
    fused = softcap_mode == "fp32_fused_mufu"
    m = BLOCK_SPLIT_TILED_MAX_M
    projection_dtype = MG_DTYPE_F32 if fused else MG_DTYPE_BF16
    values = {
        "hidden": IRValue("hidden", (m, k), MG_DTYPE_BF16, m * k * 2),
        "packed_head": IRValue(
            "packed_head",
            (n, k),
            MG_DTYPE_BF16,
            sum(t.nbytes for t in packed_head.buffers),
            buf_kind=MG_BUF_WEIGHT,
            is_persistent=True,
            domain=DataDomain.LM_HEAD_PROJ,
            shard=shard,
            tied_param_id=tied_param_id,
            provenance=provenance,
        ),
        "logits": IRValue("logits", (m, n), MG_DTYPE_BF16, m * n * 2),
    }
    if has_softcap:
        values["projection"] = IRValue(
            "projection", (m, n), projection_dtype, m * n * (4 if fused else 2)
        )
    if tied_param_id is not None:
        values["embed_tokens"] = IRValue(
            "embed_tokens",
            (n, k),
            MG_DTYPE_BF16,
            n * k * 2,
            buf_kind=MG_BUF_WEIGHT,
            is_persistent=True,
            domain=DataDomain.EMBED_LOOKUP,
            shard=shard,
            tied_param_id=tied_param_id,
        )
    proj_out = "projection" if has_softcap else "logits"
    nodes = [
        IRNode(
            MG_OP_LINEAR,
            projection_dtype,
            ["hidden", "packed_head"],
            [proj_out],
            attrs={"tier_widths": packed_head.tier_widths, "shard_axis": 0},
            effects=EffectSpec(reads=("hidden", "packed_head"), writes=(proj_out,)),
            numerics=numerics,
        ),
    ]
    if has_softcap:
        nodes.append(
            IRNode(
                MG_OP_ELEMENTWISE,
                MG_DTYPE_BF16,
                ["projection"],
                ["logits"],
                u=[0, MG_EW_TANH, 0, 0, 0, 0, 0, 0],
                attrs={"softcap_mode": softcap_mode, "before_vocab_gather": True},
                effects=EffectSpec(reads=("projection",), writes=("logits",)),
                numerics=NumericsContract.BOUNDED_ROUNDING
                if fused
                else NumericsContract.BIT_EXACT,
            )
        )
    digest = provenance.artifact_digest
    workspace = ScopedWorkspacePlan(f"lm_head:{digest}", "sampling", True, 0)
    mandatory_features = (
        ("cudagraph_safe", "softcap") if has_softcap else ("cudagraph_safe",)
    )
    certificates = (
        tuple(
            LoweringCertificate(idx, (witness,), workspace_scope_id=workspace.scope_id)
            for idx, witness in enumerate((weight_witness, softcap_witness))
        )
        if has_softcap
        else (
            LoweringCertificate(
                0,
                (weight_witness, softcap_witness),
                workspace_scope_id=workspace.scope_id,
            ),
        )
    )
    plan = LMHeadCompiledPlan(
        op_kind=_OP_KIND,
        target=_TARGET,
        contract=WorkloadContract(numerics, mandatory_features),
        profile_id=_PROFILE,
        ir_graph=MeshIRGraph(nodes, values),
        workspace_plan=workspace,
        witnesses=(weight_witness, softcap_witness),
        digest=digest,
        certificates=certificates,
        shard=shard,
        tier_widths=packed_head.tier_widths,
        softcap_mode=softcap_mode,
        require_sub_byte=require_sub_byte,
        max_m_override=max_m,
    )
    plan.verify()
    return plan


def _exact_bf16_softcap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    cap32 = c_float(cap).value
    inv32 = c_float(1.0 / cap32).value
    scaled = (logits.float() * inv32).to(torch.bfloat16).float()
    activated = torch.where(scaled.abs() < 0.0078125, scaled, scaled.tanh())
    return (activated.to(torch.bfloat16).float() * cap32).to(torch.bfloat16)


def run_lm_head_compiled_plan(
    plan: LMHeadCompiledPlan,
    hidden_states: torch.Tensor,
    packed_head: PackedLMHead,
    *,
    softcap: float = 0.0,
    exact_softcap: Callable[[torch.Tensor, float], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Execute a plan whose artifact was prepared and bound before capture."""
    plan.check_artifact(packed_head)
    n, k = packed_head.shape
    if (
        hidden_states.ndim < 1
        or hidden_states.shape[-1] != k
        or not 1 <= math.prod(hidden_states.shape[:-1]) <= plan.max_m
        or hidden_states.device != packed_head.perm.device
        or not valid_block_split_softcap(softcap)
        or (plan.softcap_mode == "none" and softcap != 0.0)
    ):
        raise NoFeasiblePlanError(
            "LM head input or softcap is outside the compiled plan"
        )
    fused_cap = softcap if plan.softcap_mode == "fp32_fused_mufu" else 0.0
    empty = packed_head.inv_scale_fp4[:0]
    m_rows = math.prod(hidden_states.shape[:-1])
    k_fp4, k_fp8, k_hp = plan.tier_widths
    use_tc_large_vocab = (
        hidden_states.is_cuda
        and (n > 32768 or m_rows > BLOCK_SPLIT_TILED_MAX_M)
        and hasattr(torch.ops, "sm120")
        and hasattr(torch.ops.sm120, "block_split_linear")
    )
    if use_tc_large_vocab:
        sf_2d = (
            packed_head.sf_fp4.view(torch.float8_e4m3fn).view(-1, k_fp4 // 16)
            if k_fp4 > 0
            else packed_head.sf_fp4
        )
        s_fp8_2d = packed_head.s_fp8.view(1, n) if k_fp8 > 0 else packed_head.s_fp8
        logits = torch.ops.sm120.block_split_linear(
            hidden_states.contiguous(),
            packed_head.perm,
            packed_head.w_fp4,
            sf_2d,
            packed_head.inv_scale_fp4,
            packed_head.w_fp8,
            s_fp8_2d,
            empty,
            empty,
            packed_head.w_hp,
            empty,
            k_fp4,
            k_fp8,
            k_hp,
            -1,
            n,
        )
        if softcap:
            return (exact_softcap or _exact_bf16_softcap)(logits, softcap)
        return logits

    logits = block_split_tiled_bf16(
        hidden_states.contiguous(),
        packed_head.perm,
        packed_head.w_fp4,
        packed_head.sf_fp4,
        packed_head.inv_scale_fp4,
        packed_head.w_fp8,
        packed_head.s_fp8,
        empty,
        empty,
        packed_head.w_hp,
        empty,
        *plan.tier_widths,
        -1,
        n,
        fused_cap,
    )
    if softcap and not fused_cap:
        return (exact_softcap or _exact_bf16_softcap)(logits, softcap)
    return logits
