# Ticket G1: Pure parametric Sync vs Async Pareto 3D codec router for Mesh Callgraph IR.
# Mirrors rdma/mesh-codec.h (consolidated from metal-microbench/had_int8_metal/pareto_codec_selector.h
# and sm120-chudlets/fabric/python/sm120_act_router.py). Zero dynamic branching on the hot path.
from dataclasses import dataclass
import math

from .algebra import RED_NONE, RED_SUM_F16, RED_SUM_F32, RED_SUM_HAD_I6, RED_SUM_HAD_I8
from .hardware_model import (
    CodecStructure,
    HwOperand,
    NodeArch,
    derive_codec_bw,
    get_node_arch,
)

CODEC_BF16 = 0
CODEC_HAD_INT8 = 1
CODEC_HAD_INT6_PK = 2
CODEC_HAD_INT6_ANS = 3
CODEC_CHSPLIT_ANS = 4
CODEC_MST_MEALY = 5
CODEC_RVQ4_LUT2S = 6
CODEC_RVQ4_B8_3S = 7
CODEC_KALOMAZE_27B_DRAM = 8
CODEC_KALOMAZE_27B_ADC = 9
CODEC_KALOMAZE_27B_G4 = 10

WORKLOAD_ACT = 0
WORKLOAD_KV = 1

DEEP_LAYER_KL_SCALE = 0.189


@dataclass(frozen=True)
class CodecSpec:
    codec_id: int
    name: str
    bpe_inf: float
    hdr_bytes_fixed: float
    enc_gbps_bf16: float
    dec_gbps_bf16: float
    sw_red_gbps_bf16: float
    alpha_enc_us: float
    alpha_dec_us: float
    kl_act: float
    kl_kv: float
    requires_aot: bool
    in_switch_op: int | None = None


# Hardware-independent structural definitions for wire / KV codecs.
# Runtime encode/decode speeds are derived functionally via ``build_wire_codec_table(node)``.
_WIRE_CODEC_STRUCTURES: tuple[tuple[int, str, CodecStructure, float, float, float, int | None], ...] = (
    (
        CODEC_BF16,
        "bf16",
        CodecStructure(bpe_payload=16.00, header_bytes_fixed=0.0, basis_ops_per_elem=0.0, unpack_ops_by_operand=((HwOperand.BF16, 0.0),), pack_ops_per_elem=0.0),
        1.0, 0.00000, 0.00000, RED_SUM_F16,
    ),
    (
        CODEC_HAD_INT8,
        "had_int8",
        CodecStructure(bpe_payload=8.50, header_bytes_fixed=0.0, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.I8, 1.0), (HwOperand.BF16, 2.5)), pack_ops_per_elem=3.0, supports_had_passthrough=True, load_efficiency=0.98, store_efficiency=0.95),
        0.78, 0.00103, 0.00083, RED_SUM_HAD_I8,
    ),
    (
        CODEC_HAD_INT6_PK,
        "had_int6_pk",
        CodecStructure(bpe_payload=6.50, header_bytes_fixed=0.0, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.I8, 4.5), (HwOperand.BF16, 5.5)), pack_ops_per_elem=7.0, supports_had_passthrough=True, load_efficiency=0.95, store_efficiency=0.88),
        0.18, 0.00420, 0.00150, RED_SUM_HAD_I6,
    ),
    (
        CODEC_HAD_INT6_ANS,
        "had_int6_ans",
        CodecStructure(bpe_payload=5.28, header_bytes_fixed=160.0, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.BF16, 48.0),), pack_ops_per_elem=36.0, requires_aot=True, load_efficiency=0.75, store_efficiency=0.75),
        0.0, 0.00420, 0.00150, None,
    ),
    (
        CODEC_CHSPLIT_ANS,
        "chsplit_ans",
        CodecStructure(bpe_payload=3.55, header_bytes_fixed=224.0, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.BF16, 52.0),), pack_ops_per_elem=46.0, load_efficiency=0.75, store_efficiency=0.75),
        0.0, 0.00450, 0.00200, None,
    ),
    (
        CODEC_MST_MEALY,
        "mst_mealy",
        CodecStructure(bpe_payload=3.20, header_bytes_fixed=320.0, basis_ops_per_elem=18.0, unpack_ops_by_operand=((HwOperand.BF16, 120.0),), pack_ops_per_elem=78.0, load_efficiency=0.65, store_efficiency=0.65),
        0.0, 0.02500, 0.00669, None,
    ),
    (
        CODEC_RVQ4_LUT2S,
        "rvq4_lut2s",
        CodecStructure(bpe_payload=4.00, header_bytes_fixed=0.0, basis_ops_per_elem=0.0, unpack_ops_by_operand=((HwOperand.BF16, 4.5),), pack_ops_per_elem=12000.0, sram_lut_bytes=64, requires_aot=True, load_efficiency=0.95),
        0.0, 0.03000, 0.01176, None,
    ),
    (
        CODEC_RVQ4_B8_3S,
        "rvq4_b8_3s",
        CodecStructure(bpe_payload=7.25, header_bytes_fixed=0.0, basis_ops_per_elem=0.0, unpack_ops_by_operand=((HwOperand.BF16, 18.0),), pack_ops_per_elem=18000.0, sram_lut_bytes=256, requires_aot=True, load_efficiency=0.88),
        0.0, 0.00900, 0.00263, None,
    ),
    (
        CODEC_KALOMAZE_27B_DRAM,
        "kalomaze_27b_dram",
        CodecStructure(bpe_payload=3.75, header_bytes_fixed=0.0, basis_ops_per_elem=0.0, unpack_ops_by_operand=((HwOperand.BF16, 16.0),), pack_ops_per_elem=15000.0, requires_aot=True, load_efficiency=0.80),
        0.0, 0.02500, 0.00633, None,
    ),
    (
        CODEC_KALOMAZE_27B_ADC,
        "kalomaze_27b_adc",
        CodecStructure(bpe_payload=3.75, header_bytes_fixed=0.0, basis_ops_per_elem=0.0, unpack_ops_by_operand=((HwOperand.BF16, 3.0),), pack_ops_per_elem=15000.0, sram_lut_bytes=4096, requires_aot=True, load_efficiency=0.96),
        0.0, 0.02500, 0.00633, None,
    ),
    (
        CODEC_KALOMAZE_27B_G4,
        "kalomaze_27b_g4",
        CodecStructure(bpe_payload=2.52, header_bytes_fixed=0.0, basis_ops_per_elem=0.0, unpack_ops_by_operand=((HwOperand.BF16, 3.0),), pack_ops_per_elem=15000.0, sram_lut_bytes=4096, requires_aot=True, load_efficiency=0.96),
        0.0, 0.02500, 0.00633, None,
    ),
)


def build_wire_codec_table(
    target: str | NodeArch = "m5_max",
    *,
    sw_base_gbps: float = 45.0,
) -> tuple[CodecSpec, ...]:
    """Derive ``CodecSpec`` table functionally from ``NodeArch`` x ``CodecStructure``."""
    node = get_node_arch(target)
    base_alpha = node.launch_alpha_us
    specs: list[CodecSpec] = []
    for cid, name, struct, sw_frac, kl_act, kl_kv, sw_op in _WIRE_CODEC_STRUCTURES:
        enc_gbs, dec_gbs = derive_codec_bw(node, struct, basis_hoisted=False)
        alpha_enc = 0.0 if cid == CODEC_BF16 else round(base_alpha + (0.8 if struct.basis_ops_per_elem > 0 else 0.0) + (8.0 if struct.requires_aot else 0.0), 2)
        alpha_dec = 0.0 if cid == CODEC_BF16 else round(base_alpha + (0.8 if struct.basis_ops_per_elem > 0 else 0.0) + (2.5 if struct.sram_lut_bytes > 0 else 0.0), 2)
        specs.append(
            CodecSpec(
                codec_id=cid,
                name=name,
                bpe_inf=struct.bpe_payload,
                hdr_bytes_fixed=struct.header_bytes_fixed,
                enc_gbps_bf16=enc_gbs,
                dec_gbps_bf16=dec_gbs,
                sw_red_gbps_bf16=round(sw_base_gbps * sw_frac, 2),
                alpha_enc_us=alpha_enc,
                alpha_dec_us=alpha_dec,
                kl_act=kl_act,
                kl_kv=kl_kv,
                requires_aot=struct.requires_aot,
                in_switch_op=sw_op,
            )
        )
    return tuple(specs)


M5_CODEC_TABLE: tuple[CodecSpec, ...] = build_wire_codec_table("m5_max")


@dataclass(frozen=True)
class CodecPolicy:
    """Explicit parametric compression policy attached to a CollectiveEdge."""
    mode: str = "sync"               # "sync" | "async"
    workload: int = WORKLOAD_ACT     # WORKLOAD_ACT | WORKLOAD_KV
    max_kl: float = 0.01
    layer_idx: int | None = None
    n_layers: int | None = None
    allow_aot: bool = False
    allow_error_feedback: bool = False
    preserve_bos: bool = True
    require_in_switch_reduce: bool = False
    force_codec: int | None = None


@dataclass(frozen=True)
class CodecRouteDecision:
    codec_id: int
    codec_name: str
    mode: str
    bpe: float
    wire_ratio: float                # wire_bytes / bf16_bytes
    num_chunks: int
    preserve_bos: bool
    predicted_us: float
    wire_op: int                     # resolved in-switch op (e.g. RED_SUM_HAD_I8) or original op


def codec_time_us(
    spec: CodecSpec,
    nbytes_bf16: int,
    link_gbps: float,
    slack_us: float = 0.0,
    pipelined_rx: bool = False,
    in_switch_reduce: bool = False,
    rtt_us: float = 0.0,
) -> float:
    bf16_b = float(nbytes_bf16)
    t_enc = (spec.alpha_enc_us + (bf16_b / (spec.enc_gbps_bf16 * 1e9)) * 1e6) if spec.enc_gbps_bf16 > 0.0 else 0.0
    t_dec = (spec.alpha_dec_us + (bf16_b / (spec.dec_gbps_bf16 * 1e9)) * 1e6) if spec.dec_gbps_bf16 > 0.0 else 0.0
    wire_b = spec.hdr_bytes_fixed + bf16_b * (spec.bpe_inf / 16.0)
    link_Bps = max(link_gbps, 1.0) * 1e9 / 8.0
    t_wire = (wire_b / link_Bps) * 1e6
    if in_switch_reduce and spec.sw_red_gbps_bf16 > 0.0:
        t_sw = (bf16_b / (spec.sw_red_gbps_bf16 * 1e9)) * 1e6
        if t_sw > t_wire:
            t_wire = t_sw
    exposed_enc = max(0.0, t_enc - slack_us)
    if pipelined_rx:
        return rtt_us + exposed_enc + max(t_wire, t_dec)
    return rtt_us + exposed_enc + t_wire + t_dec


def select_codec_route(
    nbytes_bf16: int,
    link_gbps: float,
    policy: CodecPolicy,
    *,
    slack_us: float = 0.0,
    base_op: int = RED_NONE,
    table: tuple[CodecSpec, ...] | None = None,
    node: str | NodeArch | None = None,
    rtt_us: float | None = None,
    doorbell_alpha_us: float | None = None,
) -> CodecRouteDecision:
    """Pure O(K) lower-envelope codec selector matching rdma/mesh-codec.h bit-for-bit."""
    if policy.mode not in ("sync", "async"):
        raise ValueError(f"mode must be 'sync' or 'async', got {policy.mode!r}")

    eff_table = (
        table
        if table is not None
        else build_wire_codec_table(node if node is not None else "m6")
    )
    by_id = {c.codec_id: c for c in eff_table}
    if rtt_us is None or doorbell_alpha_us is None:
        from .hardware_model import DmaDriverCaps
        live_caps = DmaDriverCaps.from_live_mesh0()
        eff_rtt_us = float(rtt_us) if rtt_us is not None else float(live_caps.hop_alpha_us) * 2.0
        eff_db_us = float(doorbell_alpha_us) if doorbell_alpha_us is not None else float(live_caps.doorbell_alpha_us)
    else:
        eff_rtt_us = float(rtt_us)
        eff_db_us = float(doorbell_alpha_us)

    link_Bps = max(link_gbps, 1.0) * 1e9 / 8.0
    raw_us = eff_rtt_us + (float(nbytes_bf16) / link_Bps) * 1e6
    early_sensitive = (
        policy.layer_idx is not None
        and policy.n_layers is not None
        and policy.n_layers >= 6
        and policy.layer_idx < (policy.n_layers // 3)
    )

    def _resolve_op(spec: CodecSpec) -> int:
        if base_op == RED_NONE or spec.codec_id == CODEC_BF16:
            return base_op
        if base_op in (RED_SUM_F32, RED_SUM_F16, RED_SUM_HAD_I8, RED_SUM_HAD_I6) and spec.in_switch_op is not None:
            return spec.in_switch_op
        return base_op

    def _solve_chunks(spec: CodecSpec, is_pipelined: bool) -> int:
        if not is_pipelined or spec.codec_id == CODEC_BF16 or nbytes_bf16 < 32768:
            return 1
        wire_b = spec.hdr_bytes_fixed + float(nbytes_bf16) * (spec.bpe_inf / 16.0)
        t_wire = (wire_b / link_Bps) * 1e6
        # Pipeline into 4 chunks whenever overlap gain exceeds 3x per-chunk doorbell cost
        return 4 if (t_wire * 0.5 > max(0.05, eff_db_us) * 3.0 and (nbytes_bf16 // 4) >= 4096) else 1

    if policy.force_codec is not None:
        spec = by_id[policy.force_codec]
        pipelined = policy.mode == "async"
        chunks = _solve_chunks(spec, pipelined)
        t = codec_time_us(spec, nbytes_bf16, link_gbps, slack_us if pipelined else 0.0, pipelined, policy.require_in_switch_reduce, rtt_us=eff_rtt_us)
        return CodecRouteDecision(
            spec.codec_id, spec.name, policy.mode, spec.bpe_inf, spec.bpe_inf / 16.0,
            chunks, policy.preserve_bos and spec.codec_id != CODEC_BF16, round(t, 3), _resolve_op(spec),
        )

    if policy.workload == WORKLOAD_ACT and early_sensitive and policy.max_kl <= 0.015 and not policy.allow_error_feedback:
        return CodecRouteDecision(CODEC_BF16, "bf16", policy.mode, 16.0, 1.0, 1, False, round(raw_us, 3), base_op)

    pipelined = policy.mode == "async"
    eff_slack = slack_us if pipelined else 0.0
    kl_scale = DEEP_LAYER_KL_SCALE if (policy.workload == WORKLOAD_ACT and policy.layer_idx is not None and not early_sensitive) else 1.0

    best = by_id[CODEC_BF16]
    best_t = math.inf
    for spec in eff_table:
        if policy.require_in_switch_reduce and (spec.in_switch_op is None or spec.sw_red_gbps_bf16 <= 0.0):
            continue
        if spec.requires_aot and not policy.allow_aot:
            continue
        kl = (spec.kl_act if policy.workload == WORKLOAD_ACT else spec.kl_kv) * kl_scale
        if not policy.allow_error_feedback and kl > policy.max_kl:
            continue
        t = codec_time_us(spec, nbytes_bf16, link_gbps, eff_slack, pipelined, policy.require_in_switch_reduce, rtt_us=eff_rtt_us)
        if t < best_t:
            best_t = t
            best = spec

    chunks = _solve_chunks(best, pipelined)
    return CodecRouteDecision(
        best.codec_id,
        best.name,
        policy.mode,
        best.bpe_inf,
        best.bpe_inf / 16.0,
        chunks,
        policy.preserve_bos and best.codec_id != CODEC_BF16,
        round(best_t, 3),
        _resolve_op(best),
    )


select_wire_codec = select_codec_route
