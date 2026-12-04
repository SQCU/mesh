# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 VReg-SASS split-K online-softmax merge & Entry-B keqv_had6 CompiledOpPlan."""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import torch

from .algebra import ALG_C1_LIFTED, RED_ONLINE_SOFTMAX_F32
from .codec_registry import (
    RAD_FWHT64_BASIS,
    DataDomain,
    EffectSpec,
    EquivalenceWitness,
    ExecCodomain,
    KVViewMode,
    KVViewSpec,
    LoweringCertificate,
    MemScope,
    NoFeasiblePlanError,
    NumericsContract,
    StorageCodec,
    WorkloadContract,
)
from .compiled_plan import (
    CompiledOpPlan,
    ScopedWorkspaceOwner,
    ScopedWorkspacePlan,
    WorkspaceSlotSpec,
    build_compiled_op_plan,
)
from .hardware_model import RTX_5090_NODE, HwOperand, NodeArch, get_node_arch
from .numerics_ir import (
    MG_BUF_TRANSIENT,
    MG_DTYPE_BF16,
    MG_DTYPE_F32,
    MG_OP_ATTN_SPLIT_MERGE,
    MG_OP_PAGED_MIXED_ATTENTION,
    IRNode,
    IRValue,
    MeshIRGraph,
)
from .sm120_assembler import AssembledCubin, KernelParam
from .sm120_isa import CmpOp, MemWidth, SpecialReg
from .sm120_runtime import _KERNEL_CACHE, is_sm120_cuda_device
from .sm120_vreg_ir import (
    VRZ,
    VPred,
    VReg,
    VRegBundle,
    VRegProgram,
    VURegBundle,
    stage_warp_reduce_sum,
)
from .tile_algebra import (
    ROPE_LAYOUT_PROPORTIONAL_NEOX,
    fractional_rope_geometry,
    kv_slot_bytes,
    normalize_rope_layout,
)
from .vreg_verifier import KernelLaunchContract

KEQV_MERGE_THREADS_PER_CTA = 256
KEQV_DEFAULT_TARGET = "sm120_rtx5090"
KEQV_DEFAULT_PROFILE_ID = "sm120_tc_keqv_had6_wmma_q8_v1"

_F32_NEG_INF_BITS = 0xFF800000
_F32_INF_BITS = 0x7F800000
_F32_ABS_MASK = 0x7FFFFFFF
_F32_FIN_POS_BOUND = 0x7F7FFFFF  # (bits - 1) < 0x7F7FFFFF <=> 0 < x < +inf
_F32_MIN_NORMAL_BITS = 0x00800000
_F32_SCALE_UP_BITS = 0x4B800000  # 2^24
_F32_LOG2E_BITS = struct.unpack("<I", struct.pack("<f", math.log2(math.e)))[0]


def _align_up(value: int, align: int = 256) -> int:
    return ((value + align - 1) // align) * align


def _emit_split_valid_preds(prog: VRegProgram, v_ms: VReg, v_ls: VReg, tag: str) -> tuple[VPred, VPred]:
    p_l = prog.isetp_u32_imm(
        prog.new_pred(f"{tag}_lok"), CmpOp.LT, prog.iadd_imm(prog.new_vreg(f"{tag}_lm1"), v_ls, 0xFFFFFFFF), _F32_FIN_POS_BOUND
    )
    p_m = prog.isetp_u32_imm(
        prog.new_pred(f"{tag}_mok"), CmpOp.LT, prog.lop3_and_imm(prog.new_vreg(f"{tag}_ma"), v_ms, _F32_ABS_MASK), _F32_INF_BITS
    )
    return p_l, p_m


def _emit_exp_diff(prog: VRegProgram, v_ms: VReg, v_m_max: VReg, tag: str) -> VReg:
    v_d = prog.fadd(prog.new_vreg(f"{tag}_md"), v_ms, v_m_max, neg_b=True)
    return prog.mufu_ex2(prog.new_vreg(f"{tag}_ex2"), prog.fmul_imm(prog.new_vreg(f"{tag}_ms"), v_d, _F32_LOG2E_BITS))


def _emit_warp_split_loop(
    prog: VRegProgram,
    u_desc: VURegBundle,
    v_lane: VReg,
    v_s: VReg,
    p_m_base: VRegBundle,
    p_l_base: VRegBundle,
    tag: str,
    body_fn: Callable[[VReg, VReg, VPred, VPred], None],
) -> None:
    """Warp-strided loop over ``s in [lane, S)`` with BSSY/BSYNC reconvergence."""
    v_si = prog.mov_reg(prog.new_vreg(f"{tag}_s"), v_lane)
    p_mc, p_lc = prog.new_bundle(2, align=2, name=f"{tag}_pm"), prog.new_bundle(2, align=2, name=f"{tag}_pl")
    prog.imad_wide_u32_imm(p_mc, v_lane, 4, p_m_base)
    prog.imad_wide_u32_imm(p_lc, v_lane, 4, p_l_base)
    prog.bssy(f"{tag}_reconv")
    prog.bra(f"{tag}_done", pred=prog.isetp_u32_reg(prog.new_pred(f"{tag}_skip"), CmpOp.GE, v_si, v_s))
    prog.label(f"{tag}_loop")
    v_ms = prog.ldg_e(prog.new_vreg(f"{tag}_ms"), p_mc, u_desc, width=MemWidth.B32)
    v_ls = prog.ldg_e(prog.new_vreg(f"{tag}_ls"), p_lc, u_desc, width=MemWidth.B32)
    assert isinstance(v_ms, VReg) and isinstance(v_ls, VReg)
    p_lok, p_mok = _emit_split_valid_preds(prog, v_ms, v_ls, tag)
    body_fn(v_ms, v_ls, p_lok, p_mok)
    prog.iadd_imm(v_si, v_si, 32)
    prog.iadd64_imm(p_mc, p_mc, 128)
    prog.iadd64_imm(p_lc, p_lc, 128)
    prog.bra(f"{tag}_loop", pred=prog.isetp_u32_reg(prog.new_pred(f"{tag}_cont"), CmpOp.LT, v_si, v_s))
    prog.label(f"{tag}_done")
    prog.bsync()
    prog.label(f"{tag}_reconv")


@lru_cache(maxsize=2)
def build_keqv_online_softmax_merge_bf16_cubin() -> AssembledCubin:
    """Emit SM120 ``VRegProgram`` empty-partition-safe online-softmax split-K merge."""
    kname = "sass_keqv_online_softmax_merge_bf16"
    prog = VRegProgram(
        name=kname,
        params=[
            *(KernelParam(n, "u64") for n in ("p_seg_o", "p_seg_m", "p_seg_l", "p_out")),
            *(KernelParam(n, "u32") for n in ("m_dim", "hq_dim", "num_splits", "head_dim")),
        ],
        user_smem_bytes=0,
        required_block_dim=(KEQV_MERGE_THREADS_PER_CTA, 1, 1),
        launch_contract=KernelLaunchContract(
            kernel_name=kname,
            required_block_dim=(KEQV_MERGE_THREADS_PER_CTA, 1, 1),
            min_smem_bytes=0,
            min_ptr_align_bytes=4,
            divisibility_constraints=(("head_dim", 2),),
        ),
    )

    u_desc = prog.ensure_global_desc()
    v_tid = prog.s2r(prog.new_vreg("tid"), SpecialReg.TID_X)
    v_m_idx = prog.s2r(prog.new_vreg("m_idx"), SpecialReg.CTAID_X)
    v_hq_idx = prog.s2r(prog.new_vreg("hq_idx"), SpecialReg.CTAID_Y)
    v_lane = prog.lop3_and_imm(prog.new_vreg("lane"), v_tid, 0x1F)
    v_m_dim, v_hq_dim, v_s, v_d = (prog.ldc_param(k) for k in ("m_dim", "hq_dim", "num_splits", "head_dim"))
    assert isinstance(v_m_dim, VReg) and isinstance(v_hq_dim, VReg) and isinstance(v_s, VReg) and isinstance(v_d, VReg)

    prog.exit(pred=prog.isetp_u32_reg(prog.new_pred("oob_m"), CmpOp.GE, v_m_idx, v_m_dim))
    prog.exit(pred=prog.isetp_u32_reg(prog.new_pred("oob_hq"), CmpOp.GE, v_hq_idx, v_hq_dim))
    prog.exit(pred=prog.isetp_u32_imm(prog.new_pred("zero_d"), CmpOp.EQ, v_d, 0))

    v_row = prog.imad_reg(prog.new_vreg("row"), v_m_idx, v_hq_dim, v_hq_idx)
    v_sbase = prog.imad_reg(prog.new_vreg("sbase"), v_row, v_s, VRZ)
    v_d4 = prog.imad_imm(prog.new_vreg("d4"), v_d, 4, VRZ)
    p_out_raw = prog.ldc_param("p_out", width=MemWidth.B64)
    assert isinstance(p_out_raw, VRegBundle)
    p_out_base = prog.new_bundle(2, align=2, name="p_out_base")
    prog.imad_wide_u32_reg(p_out_base, v_row, prog.imad_imm(prog.new_vreg("d2"), v_d, 2, VRZ), p_out_raw)
    prog.bra("write_zero", pred=prog.isetp_u32_imm(prog.new_pred("zero_s"), CmpOp.EQ, v_s, 0))

    p_m_raw, p_l_raw, p_o_raw = (prog.ldc_param(k, width=MemWidth.B64) for k in ("p_seg_m", "p_seg_l", "p_seg_o"))
    assert isinstance(p_m_raw, VRegBundle) and isinstance(p_l_raw, VRegBundle) and isinstance(p_o_raw, VRegBundle)
    p_m_base = prog.new_bundle(2, align=2, name="p_m_base")
    p_l_base = prog.new_bundle(2, align=2, name="p_l_base")
    p_o_base = prog.new_bundle(2, align=2, name="p_o_base")
    prog.imad_wide_u32_imm(p_m_base, v_sbase, 4, p_m_raw)
    prog.imad_wide_u32_imm(p_l_base, v_sbase, 4, p_l_raw)
    prog.imad_wide_u32_reg(p_o_base, v_sbase, v_d4, p_o_raw)

    # PASS 1: Warp-parallel max m_max across active splits
    v_neg_inf = prog.mov_imm(prog.new_vreg("neg_inf"), _F32_NEG_INF_BITS)
    v_m_max = prog.mov_reg(prog.new_vreg("m_max"), v_neg_inf)

    def _p1_body(v_ms: VReg, _v_ls: VReg, p_lok: VPred, p_mok: VPred) -> None:
        v_f = prog.fsel(prog.new_vreg("p1_f2"), prog.fsel(prog.new_vreg("p1_f1"), v_ms, v_neg_inf, p_lok), v_neg_inf, p_mok)
        prog.fmnmx(v_m_max, v_m_max, v_f, is_max=True)

    _emit_warp_split_loop(prog, u_desc, v_lane, v_s, p_m_base, p_l_base, "p1", _p1_body)
    for delta in (16, 8, 4, 2, 1):
        v_m_max = prog.fmnmx(
            prog.new_vreg(f"p1_mx_{delta}"), v_m_max, prog.shfl_bfly(prog.new_vreg(f"p1_sh_{delta}"), v_m_max, delta), is_max=True
        )
    prog.bra(
        "write_zero",
        pred=prog.isetp_u32_imm(
            prog.new_pred("all_empty"), CmpOp.GE, prog.lop3_and_imm(prog.new_vreg("mm_a"), v_m_max, _F32_ABS_MASK), _F32_INF_BITS
        ),
    )

    # PASS 2: Warp-parallel total_l = sum(l_s * exp2((m_s - m_max) * log2(e)))
    v_tot_l = prog.mov_imm(prog.new_vreg("tot_l"), 0)

    def _p2_body(v_ms: VReg, v_ls: VReg, p_lok: VPred, p_mok: VPred) -> None:
        v_msf = prog.fsel(prog.new_vreg("p2_m2"), prog.fsel(prog.new_vreg("p2_m1"), v_ms, v_m_max, p_lok), v_m_max, p_mok)
        v_lsf = prog.fsel(prog.new_vreg("p2_l2"), prog.fsel(prog.new_vreg("p2_l1"), v_ls, VRZ, p_lok), VRZ, p_mok)
        v_w = _emit_exp_diff(prog, v_msf, v_m_max, "p2")
        v_w = prog.fsel(prog.new_vreg("p2_w2"), prog.fsel(prog.new_vreg("p2_w1"), v_w, VRZ, p_lok), VRZ, p_mok)
        prog.ffma(v_tot_l, v_lsf, v_w, v_tot_l)

    _emit_warp_split_loop(prog, u_desc, v_lane, v_s, p_m_base, p_l_base, "p2", _p2_body)
    v_tot_l = stage_warp_reduce_sum(prog, v_tot_l)
    prog.bra(
        "write_zero",
        pred=prog.isetp_u32_imm(
            prog.new_pred("tl_ok"), CmpOp.LT, prog.iadd_imm(prog.new_vreg("tl_m1"), v_tot_l, 0xFFFFFFFF), _F32_FIN_POS_BOUND
        ),
        neg=True,
    )

    p_norm = prog.fsetp_geu_abs_imm(prog.new_pred("tl_norm"), v_tot_l, _F32_MIN_NORMAL_BITS)
    v_tl_sc = prog.mov_reg(prog.new_vreg("tl_sc"), v_tot_l)
    prog.fmul_imm(v_tl_sc, v_tl_sc, _F32_SCALE_UP_BITS, pred=p_norm, neg=True)
    v_inv_l = prog.mufu_rcp(prog.new_vreg("inv_l"), v_tl_sc)
    prog.fmul_imm(v_inv_l, v_inv_l, _F32_SCALE_UP_BITS, pred=p_norm, neg=True)

    # PASS 3: Accumulate seg_o * w, normalize, pack BF16
    v_d_idx = prog.imad_imm(prog.new_vreg("d_idx"), v_tid, 2, VRZ)
    prog.exit(pred=prog.isetp_u32_reg(prog.new_pred("d_oob"), CmpOp.GE, v_d_idx, v_d))
    prog.label("d_loop")
    v_acc0, v_acc1, v_s3 = prog.mov_imm(prog.new_vreg("acc0"), 0), prog.mov_imm(prog.new_vreg("acc1"), 0), prog.mov_imm(prog.new_vreg("s3"), 0)
    p_m3, p_l3, p_o3 = prog.new_bundle(2, align=2, name="p_m3"), prog.new_bundle(2, align=2, name="p_l3"), prog.new_bundle(2, align=2, name="p_o3")
    for dst, src in ((p_m3, p_m_base), (p_l3, p_l_base)):
        prog.mov_reg(dst[0], src[0])
        prog.mov_reg(dst[1], src[1])
    prog.imad_wide_u32_imm(p_o3, v_d_idx, 4, p_o_base)

    prog.label("s_o_loop")
    v_ms3 = prog.ldg_e(prog.new_vreg("ms3"), p_m3, u_desc, width=MemWidth.B32)
    v_ls3 = prog.ldg_e(prog.new_vreg("ls3"), p_l3, u_desc, width=MemWidth.B32)
    assert isinstance(v_ms3, VReg) and isinstance(v_ls3, VReg)
    p_lok3, p_mok3 = _emit_split_valid_preds(prog, v_ms3, v_ls3, "p3")
    prog.bra("s_o_next", pred=p_lok3, neg=True)
    prog.bra("s_o_next", pred=p_mok3, neg=True)
    v_opair = prog.ldg_e(prog.new_bundle(2, align=2, name="o_pair"), p_o3, u_desc, width=MemWidth.B64)
    assert isinstance(v_opair, VRegBundle)
    v_w3 = _emit_exp_diff(prog, v_ms3, v_m_max, "p3")
    prog.ffma(v_acc0, v_opair[0], v_w3, v_acc0)
    prog.ffma(v_acc1, v_opair[1], v_w3, v_acc1)

    prog.label("s_o_next")
    prog.iadd_imm(v_s3, v_s3, 1)
    prog.iadd64_imm(p_m3, p_m3, 4)
    prog.iadd64_imm(p_l3, p_l3, 4)
    prog.imad_wide_u32_imm(p_o3, v_d4, 1, p_o3)
    prog.bra("s_o_loop", pred=prog.isetp_u32_reg(prog.new_pred("p3_cont"), CmpOp.LT, v_s3, v_s))

    v_pk = prog.f2fp_bf16_pack(
        prog.new_vreg("out_pk"),
        prog.fmul(prog.new_vreg("n1"), v_acc1, v_inv_l),
        prog.fmul(prog.new_vreg("n0"), v_acc0, v_inv_l),
    )
    p_out_cur = prog.new_bundle(2, align=2, name="p_out_cur")
    prog.imad_wide_u32_imm(p_out_cur, v_d_idx, 2, p_out_base)
    prog.stg_e(p_out_cur, v_pk, u_desc, width=MemWidth.B32)
    prog.iadd_imm(v_d_idx, v_d_idx, 512)
    prog.bra("d_loop", pred=prog.isetp_u32_reg(prog.new_pred("d_cont"), CmpOp.LT, v_d_idx, v_d))
    prog.exit()

    # ALL-EMPTY FAST PATH: Write exact +0.0 BF16 across D
    prog.label("write_zero")
    v_zero = prog.mov_imm(prog.new_vreg("z_fill"), 0)
    v_dz = prog.imad_imm(prog.new_vreg("dz"), v_tid, 2, VRZ)
    prog.exit(pred=prog.isetp_u32_reg(prog.new_pred("dz_oob"), CmpOp.GE, v_dz, v_d))
    prog.label("zero_loop")
    p_oz = prog.new_bundle(2, align=2, name="p_oz")
    prog.imad_wide_u32_imm(p_oz, v_dz, 2, p_out_base)
    prog.stg_e(p_oz, v_zero, u_desc, width=MemWidth.B32)
    prog.iadd_imm(v_dz, v_dz, 512)
    prog.bra("zero_loop", pred=prog.isetp_u32_reg(prog.new_pred("dz_cont"), CmpOp.LT, v_dz, v_d))
    prog.exit()
    return prog.assemble()


def preload_keqv_sass_kernels(device: torch.device | int | None = None) -> None:
    """Preload the SM120 split-K online-softmax merge cubin before capture."""
    if not is_sm120_cuda_device(device):
        return
    if isinstance(device, torch.device):
        dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    else:
        dev_idx = torch.cuda.current_device() if device is None else int(device)
    _KERNEL_CACHE.get_or_load(build_keqv_online_softmax_merge_bf16_cubin(), dev_idx)


def _validate_merge_inputs(
    seg_o: torch.Tensor, seg_m: torch.Tensor, seg_l: torch.Tensor
) -> tuple[int, int, int, int]:
    if seg_o.ndim != 4:
        raise ValueError(f"Expected seg_o.ndim == 4 [M, H_q, S, D], got {tuple(seg_o.shape)}")
    if seg_m.ndim != 3 or seg_l.ndim != 3:
        raise ValueError(f"Expected seg_m/seg_l.ndim == 3 [M, H_q, S], got {tuple(seg_m.shape)} and {tuple(seg_l.shape)}")
    m_dim, h_q, num_splits, head_dim = (int(x) for x in seg_o.shape)
    if tuple(seg_m.shape) != (m_dim, h_q, num_splits) or tuple(seg_l.shape) != (m_dim, h_q, num_splits):
        raise ValueError(f"Shape mismatch: seg_o={tuple(seg_o.shape)}, seg_m={tuple(seg_m.shape)}, seg_l={tuple(seg_l.shape)}")
    return m_dim, h_q, num_splits, head_dim


def _ref_keqv_online_softmax_merge_bf16(
    seg_o: torch.Tensor, seg_m: torch.Tensor, seg_l: torch.Tensor
) -> torch.Tensor:
    """Exact FP32 empty-partition-safe online-softmax split-K merge -> BF16."""
    m_dim, h_q, num_splits, head_dim = _validate_merge_inputs(seg_o, seg_m, seg_l)
    if m_dim == 0 or h_q == 0 or num_splits == 0 or head_dim == 0:
        return torch.zeros((m_dim, h_q, head_dim), dtype=torch.bfloat16, device=seg_o.device)
    m_f, l_f, o_f = seg_m.float(), seg_l.float(), seg_o.float()
    active = (l_f > 0.0) & torch.isfinite(l_f) & torch.isfinite(m_f)
    m_max = torch.where(active, m_f, -math.inf).max(dim=-1, keepdim=True).values
    has_active = torch.isfinite(m_max)
    safe_m_max = torch.where(has_active, m_max, 0.0)
    w = torch.where(active, torch.exp(torch.where(active, m_f, safe_m_max) - safe_m_max), 0.0)
    total_l = (torch.where(active, l_f, 0.0) * w).sum(dim=-1, keepdim=True)
    valid = has_active & (total_l > 0.0) & torch.isfinite(total_l)
    inv_l = torch.where(valid, 1.0 / total_l.clamp_min(1e-38), 0.0)
    acc = (torch.where(active.unsqueeze(-1), o_f, 0.0) * w.unsqueeze(-1)).sum(dim=2) * inv_l
    return torch.where(valid, acc, 0.0).to(torch.bfloat16).contiguous()


def _is_sass_merge_launchable(
    seg_o: torch.Tensor, seg_m: torch.Tensor, seg_l: torch.Tensor, out: torch.Tensor
) -> bool:
    dev = seg_o.device
    return (
        is_sm120_cuda_device(dev)
        and (int(seg_o.shape[3]) % 2) == 0
        and all(t.is_cuda and t.device == dev and t.is_contiguous() and not t.is_neg() and not t.is_conj() for t in (seg_o, seg_m, seg_l, out))
        and seg_o.dtype == seg_m.dtype == seg_l.dtype == torch.float32
        and out.dtype == torch.bfloat16
        and (seg_o.data_ptr() % 8) == 0
        and all((t.data_ptr() % 4) == 0 for t in (seg_m, seg_l, out))
    )


def launch_keqv_online_softmax_merge_bf16(
    seg_o: torch.Tensor,
    seg_m: torch.Tensor,
    seg_l: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    require_sm120: bool = False,
) -> torch.Tensor:
    """Launch split-K online-softmax merge into ``out`` with zero extra allocations."""
    m_dim, h_q, num_splits, head_dim = _validate_merge_inputs(seg_o, seg_m, seg_l)
    if out is None:
        out_buf = torch.empty((m_dim, h_q, head_dim), dtype=torch.bfloat16, device=seg_o.device)
    else:
        if tuple(out.shape) != (m_dim, h_q, head_dim):
            raise ValueError(f"out shape {tuple(out.shape)} != expected {(m_dim, h_q, head_dim)}")
        if out.dtype != torch.bfloat16:
            raise ValueError(f"out dtype {out.dtype} != torch.bfloat16")
        if out.device != seg_o.device:
            raise ValueError(f"out device {out.device} != seg_o device {seg_o.device}")
        out_buf = out

    if m_dim == 0 or h_q == 0 or head_dim == 0:
        return out_buf
    if num_splits == 0:
        out_buf.zero_()
        return out_buf

    if _is_sass_merge_launchable(seg_o, seg_m, seg_l, out_buf):
        dev_idx = seg_o.device.index
        assert dev_idx is not None
        _KERNEL_CACHE.launch(
            build_keqv_online_softmax_merge_bf16_cubin(),
            dev_idx,
            grid=(m_dim, h_q, 1),
            block=(KEQV_MERGE_THREADS_PER_CTA, 1, 1),
            param_values={
                "p_seg_o": seg_o.data_ptr(), "p_seg_m": seg_m.data_ptr(),
                "p_seg_l": seg_l.data_ptr(), "p_out": out_buf.data_ptr(),
                "m_dim": m_dim, "hq_dim": h_q, "num_splits": num_splits, "head_dim": head_dim,
            },
        )
        return out_buf

    if require_sm120:
        contig = tuple(t.is_contiguous() for t in (seg_o, seg_m, seg_l, out_buf))
        raise NoFeasiblePlanError(
            f"SM120 literal-SASS keqv_online_softmax_merge_bf16 contract violated (device={seg_o.device}, head_dim={head_dim}, contiguous={contig})"
        )
    ref = _ref_keqv_online_softmax_merge_bf16(seg_o, seg_m, seg_l)
    if out is None:
        return ref
    out_buf.copy_(ref)
    return out_buf


@torch.library.custom_op("vllm_sasser::keqv_online_softmax_merge_bf16", mutates_args=())
def keqv_online_softmax_merge_bf16(seg_o: torch.Tensor, seg_m: torch.Tensor, seg_l: torch.Tensor) -> torch.Tensor:
    """Empty-partition-safe online-softmax split-K merge -> BF16 [M, H_q, D]."""
    return launch_keqv_online_softmax_merge_bf16(seg_o, seg_m, seg_l)


@keqv_online_softmax_merge_bf16.register_fake
def _(seg_o: torch.Tensor, seg_m: torch.Tensor, seg_l: torch.Tensor) -> torch.Tensor:
    m_dim, h_q, _, head_dim = _validate_merge_inputs(seg_o, seg_m, seg_l)
    return torch.empty((m_dim, h_q, head_dim), dtype=torch.bfloat16, device=seg_o.device)


def solve_keqv_split_k(
    node: str | NodeArch,
    num_tokens: int,
    num_heads: int,
    max_seq_len: int,
    head_dim: int,
    max_splits: int = 64,
    *,
    num_kv_heads: int | None = None,
    codec_id: str = "keqv_had6",
    tile_k: int | None = None,
) -> int:
    """Closed-form occupancy + merge-overhead DP minimizing ``T_kv_scan(S) + T_merge(S)``."""
    arch = get_node_arch(node)
    m, hq, seq, d, cap = int(num_tokens), int(num_heads), int(max_seq_len), int(head_dim), int(max_splits)
    if m <= 0 or hq <= 0 or seq <= 0 or d <= 0 or cap <= 1:
        return 1

    eff_kv = max(1, int(num_kv_heads)) if num_kv_heads is not None else hq
    gqa = max(1.0, float(hq) / float(eff_kv))
    base_ctas, total_cus = m * eff_kv, max(1, int(arch.total_cus))
    bw_cu = (max(1.0, float(arch.total_dram_bw_gbs) * float(arch.mem_bw_efficiency)) / float(total_cus)) * 1e3
    bf16_mma = arch.primary_cu.mma_for(HwOperand.BF16)
    mma_cu = max(1e3, ((arch.mma_tflops(HwOperand.BF16) or float(arch.alu_f32_tflops)) / float(total_cus)) * 1e6)
    alu_cu = max(1e3, (float(arch.alu_f32_tflops) / float(total_cus)) * 1e6)
    eff_tk = max(1, int(tile_k)) if tile_k is not None else max(1, int(bf16_mma.tile_k) if bf16_mma else int(arch.primary_cu.warp_size))
    try:
        slot_b = float(kv_slot_bytes(codec_id, d))
    except ValueError:
        slot_b = float(d) * 2.0
    q_b = o_b = gqa * float(d) * 2.0
    seg_b = gqa * float(d + 2) * 4.0
    launch_us = float(arch.launch_alpha_us)

    best_s, best_t = 1, math.inf
    waves_merge = (m * hq + total_cus - 1) // total_cus
    for s in range(1, min(cap, max(1, (seq + eff_tk - 1) // eff_tk)) + 1):
        sps = (seq + s - 1) // s
        t_scan = launch_us + float((base_ctas * s + total_cus - 1) // total_cus) * max(
            (q_b + float(sps) * slot_b + (seg_b if s > 1 else o_b)) / bw_cu,
            (4.0 * gqa * float(sps) * float(d)) / mma_cu,
        )
        t_merge = 0.0 if s == 1 else launch_us + float(waves_merge) * max(
            (float(s) * float(d + 2) * 4.0 + float(d) * 2.0) / bw_cu,
            (float(s) * (2.0 * float(d) + 8.0) + float(d)) / alu_cu,
        )
        if t_scan + t_merge < best_t - 1e-9:
            best_t, best_s = t_scan + t_merge, s
    return best_s


def select_keqv_num_splits(
    num_tokens: int,
    num_heads: int,
    max_seq_len: int,
    max_splits: int = 64,
    *,
    head_dim: int = 512,
    num_kv_heads: int | None = None,
    node_arch: str | NodeArch = RTX_5090_NODE,
    target_waves: int = 3,
) -> int:
    """Select optimal split-K factor via ``solve_keqv_split_k`` over ``node_arch``."""
    _ = target_waves
    if num_tokens <= 0 or num_heads <= 0 or max_seq_len <= 0 or max_splits <= 1:
        return 1
    eff_kv = max(1, int(num_kv_heads)) if num_kv_heads is not None else max(1, (int(num_heads) + 7) // 8)
    return solve_keqv_split_k(node_arch, num_tokens, num_heads, max_seq_len, head_dim, max_splits, num_kv_heads=eff_kv)


def build_keqv_had6_compiled_plan(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int = 512,
    max_batch: int = 128,
    max_splits: int = 8,
    *,
    rotary_dim: int | None = None,
    rope_layout: str = ROPE_LAYOUT_PROPORTIONAL_NEOX,
    k_norm_eps: float = 1e-6,
    rope_theta: float = 1_000_000.0,
    softcap: float = 0.0,
    kv_view_spec: KVViewSpec | None = None,
    contract: WorkloadContract | None = None,
    target: str = KEQV_DEFAULT_TARGET,
    profile_id: str = KEQV_DEFAULT_PROFILE_ID,
    codec_id: str = "keqv_had6_v1",
    scope_id: str = "keqv_had6_split_ws",
    stream_key: str = "default",
    digest: str = "",
) -> CompiledOpPlan:
    """Build and fail-closed verify an Entry-B ``CompiledOpPlan`` for ``keqv_had6``."""
    if num_heads <= 0 or num_kv_heads <= 0 or (num_heads % num_kv_heads) != 0:
        raise NoFeasiblePlanError(f"Invalid head geometry num_heads={num_heads}, num_kv_heads={num_kv_heads}")
    if head_dim <= 0 or (head_dim % 64) != 0:
        raise NoFeasiblePlanError(f"keqv_had6 requires head_dim > 0 and head_dim % 64 == 0, got {head_dim}")
    if max_batch <= 0 or max_splits <= 0:
        raise NoFeasiblePlanError(f"Workspace geometry requires max_batch > 0 and max_splits > 0, got ({max_batch}, {max_splits})")

    eff_rotary_dim = head_dim // 4 if rotary_dim is None else int(rotary_dim)
    try:
        eff_rope_layout = normalize_rope_layout(rope_layout)
        rope_geom = fractional_rope_geometry(head_dim, eff_rotary_dim, eff_rope_layout)
    except ValueError as exc:
        raise NoFeasiblePlanError(str(exc)) from exc

    view = kv_view_spec or KVViewSpec(
        mode=KVViewMode.SHARED_PAYLOAD_DUAL_VIEW, k_norm_eps=float(k_norm_eps),
        rope_theta=float(rope_theta), has_k_norm=True, has_k_rope=True,
    )
    view.validate()
    if view.mode != KVViewMode.SHARED_PAYLOAD_DUAL_VIEW or not (view.has_k_norm and view.has_k_rope):
        raise NoFeasiblePlanError(
            f"keqv_had6 requires KVViewMode.SHARED_PAYLOAD_DUAL_VIEW with has_k_norm=True and has_k_rope=True; got {view}"
        )

    eff_contract = contract or WorkloadContract(numerics=NumericsContract.APPROX_VARIANT, mandatory_features=("softcap", "cudagraph"))
    is_bs46 = codec_id in ("keqv_bs46_v1", "keqv_bs46")
    slot_bytes = kv_slot_bytes(codec_id, head_dim, rotary_dim=eff_rotary_dim, rope_layout=eff_rope_layout)
    sc = StorageCodec.BS46 if is_bs46 else StorageCodec.HAD_INT6
    is_legacy_512 = head_dim == 512 and eff_rotary_dim == 128 and eff_rope_layout == ROPE_LAYOUT_PROPORTIONAL_NEOX
    ksym = (
        ("sm120_keqv_bs46_paged_attn_split" if is_bs46 else "sm120_keqv_had6_paged_attn_amortized")
        if is_legacy_512
        else ("sm120_keqv_bs46_paged_attn_hd" if is_bs46 else "sm120_keqv_had6_paged_attn_hd")
    )
    merge_cubin = build_keqv_online_softmax_merge_bf16_cubin()
    eff_digest = digest or f"{'keqv_bs46' if is_bs46 else 'keqv_had6'}:{merge_cubin.cubin_sha256[:16]}"

    seg_m_bytes = int(max_batch) * int(num_heads) * int(max_splits) * 4
    seg_o_bytes = seg_m_bytes * int(head_dim)
    off_m = _align_up(seg_o_bytes)
    off_l = _align_up(off_m + seg_m_bytes)
    ws_slots = tuple(
        WorkspaceSlotSpec(slot_id=i, byte_offset=o, nbytes=nb, align=256, value_names=(vn,), mem_scope=MemScope.TRANSIENT_ARENA)
        for i, (vn, o, nb) in enumerate((("seg_o", 0, seg_o_bytes), ("seg_m", off_m, seg_m_bytes), ("seg_l", off_l, seg_m_bytes)))
    )
    workspace_plan = ScopedWorkspacePlan(
        scope_id=scope_id, stream_key=stream_key, capture_safe=True,
        total_bytes=_align_up(off_l + seg_m_bytes), slots=ws_slots,
        escaped_values=("q", "kv_cache", "k_norm_w", "rope_cos_sin", "out"),
    )

    q_bytes = max_batch * num_heads * head_dim * 2
    values = {
        "q": IRValue("q", (max_batch, num_heads, head_dim), MG_DTYPE_BF16, q_bytes, is_persistent=True, domain=DataDomain.RESIDUAL_ACT, mem_scope=MemScope.LOCAL_HBM),
        "kv_cache": IRValue("kv_cache", (1, num_kv_heads, 1, slot_bytes), MG_DTYPE_BF16, num_kv_heads * slot_bytes, is_persistent=True, domain=DataDomain.KV_HOT, storage_codec=sc, basis=RAD_FWHT64_BASIS, mem_scope=MemScope.KV_POOL, codec_id=codec_id),
        "k_norm_w": IRValue("k_norm_w", (head_dim,), MG_DTYPE_BF16, head_dim * 2, is_persistent=True, domain=DataDomain.WEIGHT, mem_scope=MemScope.LOCAL_HBM),
        "rope_cos_sin": IRValue("rope_cos_sin", (1, max(eff_rotary_dim, 0)), MG_DTYPE_BF16, max(eff_rotary_dim, 0) * 2, is_persistent=True, domain=DataDomain.WEIGHT, mem_scope=MemScope.LOCAL_HBM),
        "seg_o": IRValue("seg_o", (max_batch, num_heads, max_splits, head_dim), MG_DTYPE_F32, seg_o_bytes, buf_kind=MG_BUF_TRANSIENT, mem_scope=MemScope.TRANSIENT_ARENA),
        "seg_m": IRValue("seg_m", (max_batch, num_heads, max_splits), MG_DTYPE_F32, seg_m_bytes, buf_kind=MG_BUF_TRANSIENT, mem_scope=MemScope.TRANSIENT_ARENA),
        "seg_l": IRValue("seg_l", (max_batch, num_heads, max_splits), MG_DTYPE_F32, seg_m_bytes, buf_kind=MG_BUF_TRANSIENT, mem_scope=MemScope.TRANSIENT_ARENA),
        "out": IRValue("out", (max_batch, num_heads, head_dim), MG_DTYPE_BF16, q_bytes, is_persistent=True, domain=DataDomain.RESIDUAL_ACT, mem_scope=MemScope.LOCAL_HBM),
    }

    w_approx = EquivalenceWitness("approx_variant", "keqv_had6_shared_payload_dual_view", achieved_snr_db=32.4, eps_kl=0.0015, cast_points=("kv_store_had6", "wmma_qk_pv_bf16"))
    w_merge = EquivalenceWitness("bounded_rounding", "alg_c1_lifted_empty_partition_safe_online_softmax_merge", achieved_snr_db=52.0, eps_kl=0.0, cast_points=("mufu_ex2_rcp_f32", "merge_epilogue_bf16"))

    attn_node = IRNode(
        kind=MG_OP_PAGED_MIXED_ATTENTION, mg_dtype=MG_DTYPE_BF16,
        inputs=["q", "kv_cache", "k_norm_w", "rope_cos_sin"], outputs=["seg_o", "seg_m", "seg_l"],
        u=[max_batch, num_heads, num_kv_heads, head_dim, max_splits, int(sc), int(ExecCodomain.MPP_F16), int(ExecCodomain.MPP_F16)],
        f=[float(view.k_norm_eps), float(view.rope_theta), float(softcap), 0.0],
        effects=EffectSpec(reads=("q", "kv_cache", "k_norm_w", "rope_cos_sin"), writes=("seg_o", "seg_m", "seg_l")),
        numerics=NumericsContract.APPROX_VARIANT,
        attrs={
            "codec_id": codec_id, "storage_codec": sc.name, "exec_codomain": int(ExecCodomain.MPP_F16),
            "ortho_basis": RAD_FWHT64_BASIS, "kv_view_mode": view.mode.value,
            "kv_view_spec": {
                "mode": view.mode.value, "k_norm_eps": float(view.k_norm_eps),
                "rope_theta": float(view.rope_theta), "has_k_norm": bool(view.has_k_norm), "has_k_rope": bool(view.has_k_rope),
            },
            "tile_q_schedule": (4, 8), "gqa": num_heads // num_kv_heads, "rotary_dim": eff_rotary_dim,
            "rope_layout": eff_rope_layout, "rope_layout_code": rope_geom.rope_layout_code,
            "rotary_block_mask": rope_geom.rotary_block_mask, "slot_bytes": slot_bytes,
            "profile_id": profile_id, "kernel_symbol": ksym,
        },
        cert=LoweringCertificate(node_idx=0, witnesses=(w_approx,), uniform_barrier_ok=True, alignment_ok=True, workspace_scope_id=scope_id),
    )
    merge_node = IRNode(
        kind=MG_OP_ATTN_SPLIT_MERGE, mg_dtype=MG_DTYPE_BF16,
        inputs=["seg_o", "seg_m", "seg_l"], outputs=["out"],
        u=[max_batch, num_heads, max_splits, head_dim, ALG_C1_LIFTED, RED_ONLINE_SOFTMAX_F32, 1, 0],
        effects=EffectSpec(reads=("seg_o", "seg_m", "seg_l"), writes=("out",)),
        numerics=NumericsContract.BOUNDED_ROUNDING,
        attrs={
            "alg_class": ALG_C1_LIFTED, "red_op": RED_ONLINE_SOFTMAX_F32, "empty_partition_safe": True,
            "cubin_name": merge_cubin.name, "cubin_sha256": merge_cubin.cubin_sha256,
        },
        cert=LoweringCertificate(node_idx=1, witnesses=(w_merge,), uniform_barrier_ok=True, alignment_ok=True, workspace_scope_id=scope_id),
    )
    ir_graph = MeshIRGraph(nodes=[attn_node, merge_node], values=values)
    ir_graph.build_partial_order()
    return build_compiled_op_plan(
        op_kind="attn_keqv_had6", target=target, contract=eff_contract, profile_id=profile_id,
        ir_graph=ir_graph, workspace_plan=workspace_plan, witnesses=(w_approx, w_merge), digest=eff_digest,
    )


def acquire_keqv_split_workspace(
    owner: ScopedWorkspaceOwner,
    plan: CompiledOpPlan,
    *,
    num_reqs: int,
    num_splits: int,
    device: Any = None,
    stream_key: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice contiguous ``(seg_o, seg_m, seg_l)`` views from a scoped workspace."""
    if num_reqs <= 0 or num_splits <= 0:
        raise ValueError(f"num_reqs and num_splits must be positive, got ({num_reqs}, {num_splits})")
    merge_node = plan.ir_graph.nodes[-1]
    num_heads, head_dim = int(merge_node.u[1]), int(merge_node.u[3])
    need = int(num_reqs) * num_heads * int(num_splits)
    so_flat, sm_flat, sl_flat = (
        owner.slot_view(plan.workspace_plan, i, dtype=torch.float32, device=device, stream_key=stream_key)
        for i in (0, 1, 2)
    )
    cap = int(sm_flat.numel())
    if need > cap or need * head_dim > int(so_flat.numel()):
        raise NoFeasiblePlanError(
            f"Requested split workspace ({num_reqs} x {num_heads} x {num_splits}) exceeds scoped plan capacity ({cap} slots)"
        )
    return (
        so_flat[: need * head_dim].view(num_reqs, num_heads, num_splits, head_dim),
        sm_flat[:need].view(num_reqs, num_heads, num_splits),
        sl_flat[:need].view(num_reqs, num_heads, num_splits),
    )


__all__ = [
    "KEQV_DEFAULT_PROFILE_ID",
    "KEQV_DEFAULT_TARGET",
    "KEQV_MERGE_THREADS_PER_CTA",
    "acquire_keqv_split_workspace",
    "build_keqv_had6_compiled_plan",
    "build_keqv_online_softmax_merge_bf16_cubin",
    "keqv_online_softmax_merge_bf16",
    "launch_keqv_online_softmax_merge_bf16",
    "preload_keqv_sass_kernels",
    "select_keqv_num_splits",
    "solve_keqv_split_k",
]
