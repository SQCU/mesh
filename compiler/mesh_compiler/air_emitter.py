# SPDX-License-Identifier: Apache-2.0
"""Direct Apple AIR 2.8.0 LLVM/AIR64 Bitcode Writer & NAX Cooperative-Tensor Leaf."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .air_target import AirCapability, AirToolchain, find_air_toolchain
from .artifact_cache import ArtifactCache, ArtifactKey, sha256_hex

_BK_FULL = 2147483647
_RAD_SIGN64_BASE = 0x965A3C69A5C3695A
_AIR_CACHE = ArtifactCache(namespace="air")

_NAX_OP_RUN: Dict[Tuple[str, str], str] = {
    ("bf16", "bf16"): "@__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_dv_b16_f32_v2",
    ("i8", "i8"): "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i8_i32_v2",
    ("i8", "i4"): "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i4_i32_v2",
}


def _f32_llvm_hex(val: float) -> str:
    f32 = struct.unpack("<f", struct.pack("<f", float(val)))[0]
    bits = struct.unpack(">Q", struct.pack(">d", float(f32)))[0]
    return f"0x{bits:016X}"


def _log2_exact(n: int) -> int:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Expected power of two, got {n}")
    return n.bit_length() - 1


def _effective_rad_walsh_mask(walsh_row: int) -> int:
    """Fold Rademacher-64 base sign mask with antithetic Walsh row into one i64 constant."""
    wr = walsh_row & 63
    p, parity, mask = wr >> 1, wr & 1, 0
    for j in range(64):
        if (((_RAD_SIGN64_BASE >> j) & 1) ^ (((p & j).bit_count() ^ parity) & 1)):
            mask |= 1 << j
    return mask


@dataclass(frozen=True)
class AirKernelSpec:
    name: str
    kind: str
    max_wg_size: int
    dyn_args: Tuple[Tuple[str, str, str], ...] = ()


# ---------------------------------------------------------------------------
# 1. Shared AIR64 SSA Fragment Builders (used by tile_air_lowering & NAX kernels)
# ---------------------------------------------------------------------------


def _emit_fwht64_ssa(a_in: str, b_in: str, lane_var: str, pfx: str, apply_sign: bool = True) -> Tuple[str, str, str]:
    lines: List[str] = []
    if apply_sign:
        lines += [f"  %{pfx}_as = fmul fast float {a_in}, %rs0", f"  %{pfx}_bs = fmul fast float {b_in}, %rs1"]
        a0, b0 = f"%{pfx}_as", f"%{pfx}_bs"
    else:
        a0, b0 = a_in, b_in
    lines += [f"  %{pfx}_s0a = fadd fast float {a0}, {b0}", f"  %{pfx}_s0b = fsub fast float {a0}, {b0}"]
    ca, cb = f"%{pfx}_s0a", f"%{pfx}_s0b"
    for st, mask in enumerate((1, 2, 4, 8, 16), start=1):
        lines.append(
            f"  %{pfx}_oa{st} = call fast float @air.simd_shuffle_xor.f32(float {ca}, i16 {mask}) #15\n"
            f"  %{pfx}_ob{st} = call fast float @air.simd_shuffle_xor.f32(float {cb}, i16 {mask}) #15\n"
            f"  %{pfx}_bm{st} = and i32 {lane_var}, {mask}\n"
            f"  %{pfx}_ng{st} = icmp ne i32 %{pfx}_bm{st}, 0\n"
            f"  %{pfx}_pa{st} = fadd fast float {ca}, %{pfx}_oa{st}\n"
            f"  %{pfx}_ma{st} = fsub fast float %{pfx}_oa{st}, {ca}\n"
            f"  %{pfx}_na{st} = select i1 %{pfx}_ng{st}, float %{pfx}_ma{st}, float %{pfx}_pa{st}\n"
            f"  %{pfx}_pb{st} = fadd fast float {cb}, %{pfx}_ob{st}\n"
            f"  %{pfx}_mb{st} = fsub fast float %{pfx}_ob{st}, {cb}\n"
            f"  %{pfx}_nb{st} = select i1 %{pfx}_ng{st}, float %{pfx}_mb{st}, float %{pfx}_pb{st}"
        )
        ca, cb = f"%{pfx}_na{st}", f"%{pfx}_nb{st}"
    lines += [f"  %{pfx}_za = fmul fast float {ca}, 1.250000e-01", f"  %{pfx}_zb = fmul fast float {cb}, 1.250000e-01"]
    return "\n".join(lines), f"%{pfx}_za", f"%{pfx}_zb"


def _emit_rad_sign_hoist(eff_mask: int) -> str:
    return (
        f"  %j0_64 = zext i32 %lane2 to i64\n"
        f"  %j1_64 = or i64 %j0_64, 1\n"
        f"  %rb0 = lshr i64 {eff_mask}, %j0_64\n"
        f"  %rp0 = and i64 %rb0, 1\n"
        f"  %rc0 = icmp ne i64 %rp0, 0\n"
        f"  %rs0 = select i1 %rc0, float 1.000000e+00, float -1.000000e+00\n"
        f"  %rb1 = lshr i64 {eff_mask}, %j1_64\n"
        f"  %rp1 = and i64 %rb1, 1\n"
        f"  %rc1 = icmp ne i64 %rp1, 0\n"
        f"  %rs1 = select i1 %rc1, float 1.000000e+00, float -1.000000e+00"
    )


def _emit_batch_decode(
    flat_b_var: str, batch_dims: Tuple[int, ...],
    stride_tuples: Sequence[Tuple[str, Tuple[int, ...]]], pfx: str = "bd",
) -> Tuple[str, Dict[str, str]]:
    if not batch_dims or math.prod(batch_dims) <= 1:
        return "", {name: "0" for name, _ in stride_tuples}
    lines: List[str] = []
    rem, coords = flat_b_var, []
    for i in range(len(batch_dims) - 1, -1, -1):
        d = int(batch_dims[i])
        if d <= 1:
            coords.append("0")
        elif i == 0:
            coords.append(rem)
        else:
            cv, nxt = f"%{pfx}_c{i}", f"%{pfx}_r{i}"
            lines += [f"  {cv} = urem i32 {rem}, {d}", f"  {nxt} = udiv i32 {rem}, {d}"]
            coords.append(cv); rem = nxt
    coords.reverse()
    out: Dict[str, str] = {}
    for name, strides in stride_tuples:
        acc: Optional[str] = None
        for i, (cv, st) in enumerate(zip(coords, strides)):
            if st == 0 or cv == "0":
                continue
            c64, prod = f"%{pfx}_{name}_c64_{i}", f"%{pfx}_{name}_p_{i}"
            lines += [f"  {c64} = zext i32 {cv} to i64", f"  {prod} = mul nuw i64 {c64}, {st}"]
            if acc is None:
                acc = prod
            else:
                na = f"%{pfx}_{name}_a_{i}"
                lines.append(f"  {na} = add nuw i64 {acc}, {prod}")
                acc = na
        out[name] = acc if acc is not None else "0"
    return "\n".join(lines), out


def _emit_scalar_epilogue_f32(val_var: str, ep: Any, pfx: str = "ep") -> Tuple[str, str]:
    """Emit composable FP32 epilogue DAG (scale -> softcap -> act) in SSA IR."""
    lines: List[str] = []
    cur, epx = val_var, f"{pfx}_ep"
    if getattr(ep, "scale", 1.0) != 1.0:
        nxt = f"%{epx}_sc"; lines.append(f"  {nxt} = fmul fast float {cur}, {_f32_llvm_hex(ep.scale)}"); cur = nxt
    sc = float(getattr(ep, "softcap", 0.0))
    if sc != 0.0:
        lines += [
            f"  %{epx}_capd = fdiv fast float {cur}, {_f32_llvm_hex(sc)}",
            f"  %{epx}_capt = call fast float @air.fast_tanh.f32(float %{epx}_capd) #11",
            f"  %{epx}_cap = fmul fast float %{epx}_capt, {_f32_llvm_hex(sc)}",
        ]
        cur = f"%{epx}_cap"
    act = str(getattr(ep, "act", "") or "")
    if act == "silu":
        lines += [
            f"  %{epx}_nx = fneg fast float {cur}",
            f"  %{epx}_ex = call fast float @air.fast_exp.f32(float %{epx}_nx) #11",
            f"  %{epx}_dn = fadd fast float %{epx}_ex, 1.000000e+00",
            f"  %{epx}_silu = fdiv fast float {cur}, %{epx}_dn",
        ]
        cur = f"%{epx}_silu"
    elif act == "gelu":
        lines += [
            f"  %{epx}_x2 = fmul fast float {cur}, {cur}",
            f"  %{epx}_x3 = fmul fast float %{epx}_x2, {cur}",
            f"  %{epx}_cx3 = fmul fast float %{epx}_x3, {_f32_llvm_hex(0.044715)}",
            f"  %{epx}_gs0 = fadd fast float {cur}, %{epx}_cx3",
            f"  %{epx}_gin = fmul fast float %{epx}_gs0, {_f32_llvm_hex(0.7978845608028654)}",
            f"  %{epx}_gth = call fast float @air.fast_tanh.f32(float %{epx}_gin) #11",
            f"  %{epx}_gp1 = fadd fast float %{epx}_gth, 1.000000e+00",
            f"  %{epx}_ghx = fmul fast float {cur}, 5.000000e-01",
            f"  %{epx}_gelu = fmul fast float %{epx}_ghx, %{epx}_gp1",
        ]
        cur = f"%{epx}_gelu"
    elif act == "relu":
        lines.append(f"  %{epx}_relu = call fast float @air.fast_fmax.f32(float {cur}, float 0.000000e+00) #11"); cur = f"%{epx}_relu"
    elif act == "tanh":
        lines.append(f"  %{epx}_tanh = call fast float @air.fast_tanh.f32(float {cur}) #11"); cur = f"%{epx}_tanh"
    return "\n".join(lines), cur


def _epilogue_is_active(ep: Any) -> bool:
    return ep is not None and (float(getattr(ep, "scale", 1.0)) != 1.0 or float(getattr(ep, "softcap", 0.0)) != 0.0 or bool(getattr(ep, "act", "")))


def _emit_nax_epilogue_f32(val_var: str, has_softcap: bool, epilogue_spec: Any, pfx: str, dst_var: str) -> str:
    lines: List[str] = []
    cur = val_var
    if has_softcap:
        lines += [f"  %{pfx}_scd = fdiv fast float {cur}, %sc_val", f"  %{pfx}_sct = call fast float @air.fast_tanh.f32(float %{pfx}_scd) #11", f"  %{pfx}_scf = fmul fast float %{pfx}_sct, %sc_val"]
        cur = f"%{pfx}_scf"
    if _epilogue_is_active(epilogue_spec):
        e_ir, cur = _emit_scalar_epilogue_f32(cur, epilogue_spec, pfx=pfx)
        if e_ir:
            lines.append(e_ir)
    lines.append(f"  {dst_var} = fadd fast float {cur}, 0.000000e+00")
    return "\n".join(lines) + "\n"


def _emit_air_pub_epilogue_ir(row_tg_var: str, pfx: str = "pub") -> str:
    """Strip-aware AIR64 one-sided /mesh0 DIRECT_RING publish epilogue."""
    return f"""  call void @air.wg.barrier(i32 1, i32 1) #15
  %{pfx}_is0 = icmp eq i32 %tid, 0
  br i1 %{pfx}_is0, label %{pfx}_t0, label %{pfx}_done
{pfx}_t0:
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  %{pfx}_c0p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 0
  %{pfx}_ns = load i32, i32 addrspace(1)* %{pfx}_c0p, align 4
  %{pfx}_on = icmp ne i32 %{pfx}_ns, 0
  br i1 %{pfx}_on, label %{pfx}_act, label %{pfx}_done
{pfx}_act:
  %{pfx}_c1p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 1
  %{pfx}_exp = load i32, i32 addrspace(1)* %{pfx}_c1p, align 4
  %{pfx}_c2p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 2
  %{pfx}_rps = load i32, i32 addrspace(1)* %{pfx}_c2p, align 4
  %{pfx}_ms = icmp ugt i32 %{pfx}_ns, 1
  br i1 %{pfx}_ms, label %{pfx}_div, label %{pfx}_s0
{pfx}_div:
  %{pfx}_sd = udiv i32 {row_tg_var}, %{pfx}_rps
  br label %{pfx}_s0
{pfx}_s0:
  %{pfx}_s = phi i32 [ 0, %{pfx}_act ], [ %{pfx}_sd, %{pfx}_div ]
  %{pfx}_s64 = zext i32 %{pfx}_s to i64
  %{pfx}_doff = shl nuw i64 %{pfx}_s64, 4
  %{pfx}_dp = getelementptr inbounds i32, i32 addrspace(1)* %pub_done, i64 %{pfx}_doff
  %{pfx}_old = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture %{pfx}_dp, i32 1, i32 0, i32 2, i1 true) #9
  %{pfx}_em1 = sub i32 %{pfx}_exp, 1
  %{pfx}_last = icmp eq i32 %{pfx}_old, %{pfx}_em1
  br i1 %{pfx}_last, label %{pfx}_fire, label %{pfx}_done
{pfx}_fire:
  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %{pfx}_dp, i32 0, i32 0, i32 2, i1 true) #9
  %{pfx}_s2 = shl nuw i64 %{pfx}_s64, 1
  %{pfx}_woi = add nuw i64 %{pfx}_s2, 4
  %{pfx}_wop = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_woi
  %{pfx}_wo = load i32, i32 addrspace(1)* %{pfx}_wop, align 4
  %{pfx}_cti = add nuw i64 %{pfx}_s2, 5
  %{pfx}_ctp = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_cti
  %{pfx}_cnt = load i32, i32 addrspace(1)* %{pfx}_ctp, align 4
  br label %{pfx}_lp
{pfx}_lp:
  %{pfx}_k = phi i32 [ 0, %{pfx}_fire ], [ %{pfx}_kn, %{pfx}_lpb ]
  %{pfx}_km = icmp ult i32 %{pfx}_k, %{pfx}_cnt
  br i1 %{pfx}_km, label %{pfx}_lpb, label %{pfx}_lpe
{pfx}_lpb:
  %{pfx}_k3 = mul nuw i32 %{pfx}_k, 3
  %{pfx}_b0 = add nuw i32 %{pfx}_wo, %{pfx}_k3
  %{pfx}_b0_64 = zext i32 %{pfx}_b0 to i64
  %{pfx}_b1_64 = add nuw i64 %{pfx}_b0_64, 1
  %{pfx}_b2_64 = add nuw i64 %{pfx}_b0_64, 2
  %{pfx}_p0 = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_b0_64
  %{pfx}_p1 = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_b1_64
  %{pfx}_p2 = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_b2_64
  %{pfx}_roff = load i32, i32 addrspace(1)* %{pfx}_p0, align 4
  %{pfx}_tlo = load i32, i32 addrspace(1)* %{pfx}_p1, align 4
  %{pfx}_thi = load i32, i32 addrspace(1)* %{pfx}_p2, align 4
  %{pfx}_tlo64 = zext i32 %{pfx}_tlo to i64
  %{pfx}_thi64 = zext i32 %{pfx}_thi to i64
  %{pfx}_this = shl i64 %{pfx}_thi64, 32
  %{pfx}_tok = or i64 %{pfx}_tlo64, %{pfx}_this
  %{pfx}_roff64 = zext i32 %{pfx}_roff to i64
  %{pfx}_rp = getelementptr inbounds i64, i64 addrspace(1)* %pub_ring, i64 %{pfx}_roff64
  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %{pfx}_tok, i64 addrspace(1)* noundef align 8 %{pfx}_rp) #9
  %{pfx}_kn = add nuw i32 %{pfx}_k, 1
  br label %{pfx}_lp
{pfx}_lpe:
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  br label %{pfx}_done
{pfx}_done:
"""


# ---------------------------------------------------------------------------
# 2. Cooperative-Tensor & NAX Helper Primitives (Deduplicated across all 6 methods)
# ---------------------------------------------------------------------------


def _ct_sz_fn(fn_sym: str, bm: int, bn: int, bk: int, ta: int, tb: int, rel: int, mode: int, dta: int, dtb: int, dtd: int, sg_shift: Optional[int] = None) -> str:
    nt_ir = f"  %nt = shl i32 %sg, {sg_shift}\n" if sg_shift is not None else ""
    nt_v = "%nt" if sg_shift is not None else "%sg"
    return (
        f"define internal i64 {fn_sym}() local_unnamed_addr #2 {{\n"
        f"  %sg = tail call i32 @air.get_simdgroup_size.i32() #11\n{nt_ir}"
        f"  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 {bm}, i32 {bn}, i32 {bk}, i8 {ta}, i8 {tb}, i8 {rel}, i32 {mode}, i32 noundef {dta}, i32 noundef {dtb}, i32 noundef {dtd}, i32 noundef {nt_v}) #12\n"
        f"  ret i64 %r\n}}"
    )


def _ct_desc(bm: int, bn: int, bk: int, ta: int = 0, tb: int = 1, rel: int = 0, mode: int = 0) -> str:
    return f"i32 noundef 2, i32 {bm}, i32 {bn}, i32 {bk}, i8 {ta}, i8 {tb}, i8 {rel}, i32 {mode}"


def _ct_init(bm: int, bn: int, bk: int, raw: str, dta: int, dtb: int, dtd: int, nt: str, ta: int = 0, tb: int = 1, rel: int = 0, mode: int = 0) -> str:
    return f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init({_ct_desc(bm, bn, bk, ta, tb, rel, mode)}, i8* noundef nonnull {raw}, i32 noundef {dta}, i32 noundef {dtb}, i32 noundef {dtd}, i32 noundef {nt}) #12"


def _ct_ptr(dst: str, bm: int, bn: int, bk: int, raw: str, idx: Any, dta: int, dtb: int, dtd: int, ta: int = 0, tb: int = 1, rel: int = 0, mode: int = 0) -> str:
    return f"  {dst} = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer({_ct_desc(bm, bn, bk, ta, tb, rel, mode)}, i8* noundef nonnull {raw}, i16 noundef zeroext {idx}, i32 noundef {dta}, i32 noundef {dtb}, i32 noundef {dtd}) #12"


def _ct_num(dst: str, bm: int, bn: int, bk: int, raw: str, dta: int, dtb: int, nt: str, ta: int = 0, tb: int = 1, rel: int = 0, mode: int = 0) -> str:
    return f"  {dst} = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements({_ct_desc(bm, bn, bk, ta, tb, rel, mode)}, i8* noundef nonnull {raw}, i32 noundef {dta}, i32 noundef {dtb}, i32 noundef {nt}) #12"


def _ct_valid(dst: str, bm: int, bn: int, bk: int, raw: str, idx: Any, dta: int, dtb: int, dtd: int, nt: str, ta: int = 0, tb: int = 1, rel: int = 0, mode: int = 0) -> str:
    return f"  {dst} = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element({_ct_desc(bm, bn, bk, ta, tb, rel, mode)}, i8* noundef nonnull {raw}, i16 noundef zeroext {idx}, i32 noundef {dta}, i32 noundef {dtb}, i32 noundef {dtd}, i32 noundef {nt}) #12"


def _ct_coord(bm: int, bn: int, bk: int, raw: str, idx: Any, coord_p: str, dt_i32: int, nt: str, dta: int, dtb: int, dtd: int, ta: int = 0, tb: int = 1, rel: int = 0, mode: int = 0) -> str:
    return f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate({_ct_desc(bm, bn, bk, ta, tb, rel, mode)}, i8* noundef nonnull {raw}, i16 noundef zeroext {idx}, i8* noundef nonnull {coord_p}, i32 noundef {dt_i32}, i32 noundef {nt}, i32 noundef {dta}, i32 noundef {dtb}, i32 noundef {dtd}) #12"


def _ct_run(op_sym: str, desc_p: str, ta_raw: str, tb_raw: str, c_base: str, nt: str) -> str:
    return f'  call void {op_sym}(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) {desc_p}, i8* noundef nonnull {ta_raw}, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull {tb_raw}, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef {c_base}, i32 noundef {nt}) #12'


def _ct_desc_copy(dst_p: str, desc_g: str, pfx: str) -> str:
    return (
        f'  %{pfx}_i8 = bitcast %"struct.mpp::tensor_ops::matmul2d_descriptor"* {dst_p} to i8*\n'
        f'  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %{pfx}_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast (%"struct.mpp::tensor_ops::matmul2d_descriptor"* {desc_g} to i8*), i64 20, i1 false) #9'
    )


def _ct_tensor_init(space: str, t_var: str, ptr_var: str, ep_var: str, sp_var: str, tc: int) -> str:
    as_n = 3 if space == "local" else 1
    return f"  call void @air.init_strided_private_tensor.i32.{space}(%struct._tensor_t* nocapture nonnull writeonly {t_var}, i16 2, i8 addrspace({as_n})* readnone {ptr_var}, i8* nocapture nonnull readonly {ep_var}, i8* nocapture nonnull readonly {sp_var}, i8 {tc}) #10"


def _emit_strided_tensor_2d(tag: str, ptr_var: str, e0: Any, e1: Any, s0: Any, s1: Any, tc: int, *, space: str = "global") -> str:
    return (
        f"  %t{tag} = bitcast i8* %t{tag}_raw to %struct._tensor_t*\n"
        f"  %e{tag}0 = getelementptr inbounds [2 x i32], [2 x i32]* %ext{tag}, i64 0, i64 0\n"
        f"  %e{tag}1 = getelementptr inbounds [2 x i32], [2 x i32]* %ext{tag}, i64 0, i64 1\n"
        f"  store i32 {e0}, i32* %e{tag}0, align 4\n"
        f"  store i32 {e1}, i32* %e{tag}1, align 4\n"
        f"  %s{tag}0 = getelementptr inbounds [2 x i32], [2 x i32]* %str{tag}, i64 0, i64 0\n"
        f"  %s{tag}1 = getelementptr inbounds [2 x i32], [2 x i32]* %str{tag}, i64 0, i64 1\n"
        f"  store i32 {s0}, i32* %s{tag}0, align 4\n"
        f"  store i32 {s1}, i32* %s{tag}1, align 4\n"
        f"  %e{tag}_p = bitcast [2 x i32]* %ext{tag} to i8*\n"
        f"  %s{tag}_p = bitcast [2 x i32]* %str{tag} to i8*\n"
        f"{_ct_tensor_init(space, f'%t{tag}', ptr_var, f'%e{tag}_p', f'%s{tag}_p', tc)}"
    )


def _emit_tensor_meta_setup(tag: str, s0: Any, s1: Any, e0: Any = None, e1: Any = None) -> str:
    lines = [
        f"  %s{tag}0 = getelementptr inbounds [2 x i32], [2 x i32]* %str{tag}, i64 0, i64 0",
        f"  %s{tag}1 = getelementptr inbounds [2 x i32], [2 x i32]* %str{tag}, i64 0, i64 1",
        f"  %e{tag}0 = getelementptr inbounds [2 x i32], [2 x i32]* %ext{tag}, i64 0, i64 0",
        f"  %e{tag}1 = getelementptr inbounds [2 x i32], [2 x i32]* %ext{tag}, i64 0, i64 1",
        f"  %e{tag}_p = bitcast [2 x i32]* %ext{tag} to i8*",
        f"  %s{tag}_p = bitcast [2 x i32]* %str{tag} to i8*",
        f"  %t{tag} = bitcast i8* %t{tag}_raw to %struct._tensor_t*",
    ]
    if s0 is not None:
        lines.append(f"  store i32 {s0}, i32* %s{tag}0, align 4")
    if s1 is not None:
        lines.append(f"  store i32 {s1}, i32* %s{tag}1, align 4")
    if e0 is not None:
        lines.append(f"  store i32 {e0}, i32* %e{tag}0, align 4")
    if e1 is not None:
        lines.append(f"  store i32 {e1}, i32* %e{tag}1, align 4")
    return "\n".join(lines)


def _emit_strided_allocas(*tags: str) -> str:
    return "\n".join(f"  %ext{t} = alloca [2 x i32], align 4\n  %str{t} = alloca [2 x i32], align 4" for t in tags)


def _emit_coord_ptrs() -> str:
    return (
        "  %coord_i8 = bitcast [2 x i32]* %coord to i8*\n"
        "  %coord_0 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 0\n"
        "  %coord_1 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 1"
    )


def _emit_clamp_ext(m_val: int, n_val: int, bm: int, bn: int, *, m_var: str = "%s_rows", n_var: str = "%s_cols", lt_m: str = "%lt_rm", lt_n: str = "%lt_rn") -> str:
    return (
        f"  %rem_m = sub i32 {m_val}, %row0\n  {lt_m} = icmp ult i32 %rem_m, {bm}\n  {m_var} = select i1 {lt_m}, i32 %rem_m, i32 {bm}\n"
        f"  %rem_n = sub i32 {n_val}, %col0\n  {lt_n} = icmp ult i32 %rem_n, {bn}\n  {n_var} = select i1 {lt_n}, i32 %rem_n, i32 {bn}\n"
    )


def _pub_gemm_dyn_args(is_bf16: bool, has_softcap: bool) -> Tuple[Tuple[str, str, str], ...]:
    base: Tuple[Tuple[str, str, str], ...] = (
        (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_rw", "bfloat", "Y"))
        if is_bf16
        else (("buf_r", "i8", "X"), ("buf_r", "u8", "W"), ("buf_r", "float", "SX"), ("buf_r", "float", "SW"), ("buf_rw", "bfloat", "Y"))
    )
    sc = (("const_f32", "float", "SC"),) if has_softcap else ()
    return base + sc + (("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg"), ("tid", "", "tid"), ("group_u2", "", "group"))


def _emit_coop_zero_loop(hdr: str, body: str, pred_lbl: str, done_lbl: str, bm: int, bn: int, bk: int, raw: str, dta: int, dtb: int, dtd: int, *, is_f32: bool = False, ta: int = 0, tb: int = 1, rel: int = 1, mode: int = 1, num_var: str = "%num_el") -> str:
    ty, zval, ptr_v = ("float", "0.000000e+00", "%zp_f") if is_f32 else ("i32", "0", "%zp_i")
    return (
        f"{hdr}:\n  %zi = phi i16 [ 0, {pred_lbl} ], [ %zi_n, %{body} ]\n  %zdone = icmp eq i16 %zi, {num_var}\n"
        f"  br i1 %zdone, label %{done_lbl}, label %{body}\n{body}:\n"
        f"{_ct_ptr('%zp', bm, bn, bk, raw, '%zi', dta, dtb, dtd, ta, tb, rel, mode)}\n"
        f"  {ptr_v} = bitcast i8* %zp to {ty}*\n  store {ty} {zval}, {ty}* {ptr_v}, align 4\n"
        f"  %zi_n = add nuw i16 %zi, 1\n  br label %{hdr}, !llvm.loop !99"
    )


def _emit_tg_scale_load_ir(bm: int, bn: int, ext_m: str, ext_n: str, sx_buf: str, sw_buf: str, sm_sx: str, sm_sw: str, *, pfx_a: str = "sx", pfx_b: str = "sw", lbl_sfx: str = "", next_lbl: str = "do_mm") -> str:
    la, lb, cb = f"ld_{pfx_a}{lbl_sfx}", f"ld_{pfx_b}{lbl_sfx}", f"chk_{pfx_b}{lbl_sfx}"
    return (
        f"  %lt_{pfx_a} = icmp ult i32 %tid, {ext_m}\n  br i1 %lt_{pfx_a}, label %{la}, label %{cb}\n{la}:\n"
        f"  %{pfx_a}_ri = add i32 %row0, %tid\n  %{pfx_a}_riz = zext i32 %{pfx_a}_ri to i64\n"
        f"  %{pfx_a}p0 = getelementptr inbounds float, float addrspace(1)* {sx_buf}, i64 %{pfx_a}_riz\n"
        f"  %{pfx_a}v0 = load float, float addrspace(1)* %{pfx_a}p0, align 4\n  %{pfx_a}_tz = zext i32 %tid to i64\n"
        f"  %sm{pfx_a}p = getelementptr inbounds [{bm} x float], [{bm} x float] addrspace(3)* {sm_sx}, i64 0, i64 %{pfx_a}_tz\n"
        f"  store float %{pfx_a}v0, float addrspace(3)* %sm{pfx_a}p, align 4\n  br label %{cb}\n{cb}:\n"
        f"  %lt_{pfx_b} = icmp ult i32 %tid, {ext_n}\n  br i1 %lt_{pfx_b}, label %{lb}, label %{next_lbl}\n{lb}:\n"
        f"  %{pfx_b}_ci = add i32 %col0, %tid\n  %{pfx_b}_ciz = zext i32 %{pfx_b}_ci to i64\n"
        f"  %{pfx_b}p0 = getelementptr inbounds float, float addrspace(1)* {sw_buf}, i64 %{pfx_b}_ciz\n"
        f"  %{pfx_b}v0 = load float, float addrspace(1)* %{pfx_b}p0, align 4\n  %{pfx_b}_tz = zext i32 %tid to i64\n"
        f"  %sm{pfx_b}p = getelementptr inbounds [{bn} x float], [{bn} x float] addrspace(3)* {sm_sw}, i64 0, i64 %{pfx_b}_tz\n"
        f"  store float %{pfx_b}v0, float addrspace(3)* %sm{pfx_b}p, align 4\n  br label %{next_lbl}\n{next_lbl}:\n"
    )


def _emit_k_split4_ir(k_dim: int) -> Tuple[str, str]:
    n64 = k_dim // 64
    base_q, rem_q = (n64 // 4) * 64, n64 % 4
    if rem_q == 0:
        return str(base_q), f"  %k_off = mul nuw i64 %sg64, {base_q}\n"
    return "%k_len", (
        f"  %is_ex = icmp ult i32 %sg, {rem_q}\n"
        f"  %k_len = select i1 %is_ex, i32 {base_q + 64}, i32 {base_q}\n"
        f"  %ex_c = select i1 %is_ex, i32 %sg, i32 {rem_q}\n"
        f"  %ex_c64 = zext i32 %ex_c to i64\n"
        f"  %k_off_b = mul nuw i64 %sg64, {base_q}\n"
        f"  %k_off_a = shl nuw i64 %ex_c64, 6\n"
        f"  %k_off = add nuw i64 %k_off_b, %k_off_a\n"
    )


def _emit_ks4_scatter_loop(
    mm_lbl: str, done_lbl: str, sm_red: str, acc_ty: str,
    dt_a: int, dt_b: int, dt_acc: int, dt_i32: int,
    *, raw: str = "%c_raw", pfx: str = "sc", sm_len: int = 4096, use_sg_base: bool = True,
) -> str:
    idx_ir = f"  %{pfx}_ridx = or i32 %sg_base, %{pfx}_rc\n" if use_sg_base else f"  %{pfx}_ridx = add nuw i32 %{pfx}_rc, 0\n"
    return (
        f"  br label %{pfx}_hdr\n{pfx}_hdr:\n"
        f"  %{pfx}_i = phi i16 [ 0, {mm_lbl} ], [ %{pfx}_in, %{pfx}_latch ]\n"
        f"  %{pfx}_done = icmp eq i16 %{pfx}_i, %{pfx}_nel\n"
        f"  br i1 %{pfx}_done, label %{done_lbl}, label %{pfx}_body\n{pfx}_body:\n"
        f"{_ct_valid(f'%{pfx}_ok', 32, 32, _BK_FULL, raw, f'%{pfx}_i', dt_a, dt_b, dt_acc, '%sgsz')}\n"
        f"  br i1 %{pfx}_ok, label %{pfx}_valid, label %{pfx}_latch\n{pfx}_valid:\n"
        f"{_ct_coord(32, 32, _BK_FULL, raw, f'%{pfx}_i', '%coord_i8', dt_i32, '%sgsz', dt_a, dt_b, dt_acc)}\n"
        f"  %{pfx}_lc = load i32, i32* %coord_0, align 4\n  %{pfx}_lr = load i32, i32* %coord_1, align 4\n"
        f"{_ct_ptr(f'%{pfx}_cp', 32, 32, _BK_FULL, raw, f'%{pfx}_i', dt_a, dt_b, dt_acc)}\n"
        f"  %{pfx}_cpt = bitcast i8* %{pfx}_cp to {acc_ty}*\n  %{pfx}_cv = load {acc_ty}, {acc_ty}* %{pfx}_cpt, align 4\n"
        f"  %{pfx}_lr5 = shl nuw i32 %{pfx}_lr, 5\n  %{pfx}_rc = or i32 %{pfx}_lr5, %{pfx}_lc\n{idx_ir}"
        f"  %{pfx}_ri64 = zext i32 %{pfx}_ridx to i64\n"
        f"  %{pfx}_rp = getelementptr inbounds [{sm_len} x {acc_ty}], [{sm_len} x {acc_ty}] addrspace(3)* {sm_red}, i64 0, i64 %{pfx}_ri64\n"
        f"  store {acc_ty} %{pfx}_cv, {acc_ty} addrspace(3)* %{pfx}_rp, align 4\n  br label %{pfx}_latch\n{pfx}_latch:\n"
        f"  %{pfx}_in = add nuw i16 %{pfx}_i, 1\n  br label %{pfx}_hdr, !llvm.loop !99"
    )


# ---------------------------------------------------------------------------
# 3. AirModuleBuilder: Pure LLVM/AIR64 Writer + 6 NAX/Softmax/Mixed-Stratum Kernels
# ---------------------------------------------------------------------------


class AirModuleBuilder:
    """Builds a standalone Apple AIR LLVM IR module for a specific ``AirCapability``."""

    def __init__(self, cap: AirCapability, module_name: str = "mesh_direct_air"):
        self.cap = cap
        self.module_name = module_name
        self._bodies: List[str] = []
        self._specs: List[AirKernelSpec] = []
        self._seen: set[str] = set()

    @property
    def specs(self) -> List[AirKernelSpec]:
        return list(self._specs)

    def _register(self, spec: AirKernelSpec, ir: str) -> AirKernelSpec:
        if spec.name not in self._seen:
            self._seen.add(spec.name)
            self._specs.append(spec)
            self._bodies.append(ir)
        return spec

    def emit_nax_fullk_gemm(
        self, name: str, K: int, N: int, BM: int, BN: int, atom_a: str, atom_b: str,
        nsg: int = 4, *, accum_out: bool = False, M_exact: Optional[int] = None,
        has_softcap: bool = False, n_col_offset: int = 0, pub_mode: bool = False,
        epilogue_spec: Any = None, plan: Any = None,
    ) -> AirKernelSpec:
        is_bf16, b_is_i4 = (atom_a == "bf16" and atom_b == "bf16"), (atom_a == "i8" and atom_b == "i4")
        if (atom_a, atom_b) not in _NAX_OP_RUN:
            raise ValueError(f"Unsupported NAX Full-K atom pair: ({atom_a!r}, {atom_b!r})")
        if b_is_i4 and self.cap.abi_version < 2:
            raise ValueError(f"NAX Full-K i8@i4 requires TensorOps ABI v2, got abi_version={self.cap.abi_version}")
        if plan is not None and (int(plan.bm) != BM or int(plan.bn) != BN or int(plan.num_subgroups) != nsg):
            raise ValueError(
                f"emit_nax_fullk_gemm tile mismatch: explicit=({BM},{BN},{nsg}) vs plan=({plan.bm},{plan.bn},{plan.num_subgroups})"
            )
        pub_dyn_args = _pub_gemm_dyn_args(is_bf16, has_softcap) if pub_mode else ()
        kind = "air_dyn" if pub_mode else (("gemm_bf16_sc" if has_softcap else "gemm_bf16") if is_bf16 else ("gemm_i8_sc" if has_softcap else "gemm_i8"))
        if name in self._seen:
            return AirKernelSpec(name, kind, nsg * 32, dyn_args=pub_dyn_args)
        pred = M_exact is not None and ((M_exact % BM) != 0 or ((N - n_col_offset) % BN) != 0)
        if (not is_bf16) and (K % 64 != 0 or (not pred and (N - n_col_offset) % BN != 0)):
            raise ValueError(f"Unsupported shape K={K}, N={N} off={n_col_offset} for BN={BN}")

        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_a, dt_b, dt_i32, dt_acc, dt_bf16 = dc[atom_a], dc[atom_b], dc["i32"], dc["f32" if is_bf16 else "i32"], dc["bf16"]
        tc_a, tc_b, tc_bf16, op_run = tdc[atom_a], tdc[atom_b], tdc["bf16"], _NAX_OP_RUN[(atom_a, atom_b)]
        w_row_elems, sg_sh, bm_sh, bn_sh = ((K // 2) if b_is_i4 else K), _log2_exact(nsg), _log2_exact(BM), _log2_exact(BN)
        sm_sx, sm_sw, desc_g, sz_c, sz_d = f"@{name}_sx", f"@{name}_sw", f"@{name}_desc", f"@{name}_szc", f"@{name}_szd"
        ext_m, ext_n = ("%s_rows", "%s_cols") if pred else (str(BM), str(BN))
        sc_arg = ', float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %SC' if has_softcap else ""
        sc_load = "  %sc_val = load float, float addrspace(2)* %SC, align 4\n" if has_softcap else ""
        clamp_ext = _emit_clamp_ext(int(M_exact), N, BM, BN) if (pred and M_exact is not None) else ""
        tY_init = f"  %y_row = mul nuw i64 %row0_64, {N}\n  %y_off = add nuw i64 %y_row, %col0_64\n  %y_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_off\n  %y_i8 = bitcast bfloat addrspace(1)* %y_ptr to i8 addrspace(1)*\n{_emit_strided_tensor_2d('Y', '%y_i8', ext_n, ext_m, 1, N, tc_bf16)}\n"
        sc_epi = _emit_nax_epilogue_f32("%pre_f", has_softcap, epilogue_spec, "nfk", "%fin_f")

        if pub_mode and not accum_out:
            accum_load, store_init = "", ""
            pguard = f"  %lr_ok = icmp ult i32 %lr, {ext_m}\n  %lc_ok = icmp ult i32 %lc, {ext_n}\n  %l_ok = and i1 %lr_ok, %lc_ok\n  br i1 %l_ok, label %epi_st, label %epi_latch\nepi_st:\n" if pred else ""
            accum_body = f"  %pre_f = fadd fast float %val_f, 0.000000e+00\n{sc_epi}  %bf = fptrunc float %fin_f to bfloat\n{pguard}  %gr = add nuw i32 %row0, %lr\n  %gc = add nuw i32 %col0, %lc\n  %gr64 = zext i32 %gr to i64\n  %gc64 = zext i32 %gc to i64\n  %y_rr = mul nuw i64 %gr64, {N}\n  %y_idx = add nuw i64 %y_rr, %gc64\n  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_idx\n  %y_epi = bitcast bfloat addrspace(1)* %y_ep to i16 addrspace(1)*\n  %bf_i16 = bitcast bfloat %bf to i16\n  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bf_i16, i16 addrspace(1)* noundef align 2 %y_epi) #9\n"
        elif accum_out:
            accum_load, store_init = tY_init + f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_b16({_ct_desc(BM, BN, _BK_FULL)}, i8* noundef nonnull %d_raw, i8* noundef nonnull %tY_raw, i32 noundef 2, i32 noundef 2, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_bf16}, i32 noundef %nt) #12\n", ""
            accum_body = f"{_ct_ptr('%dp', BM, BN, _BK_FULL, '%d_raw', '%i', dt_a, dt_b, dt_bf16)}\n  %dp_b = bitcast i8* %dp to bfloat*\n  %old_bf = load bfloat, bfloat* %dp_b, align 2\n  %old_f = fpext bfloat %old_bf to float\n  %pre_f = fadd fast float %old_f, %val_f\n{sc_epi}  %bf = fptrunc float %fin_f to bfloat\n  store bfloat %bf, bfloat* %dp_b, align 2\n"
        else:
            accum_load, store_init = "", tY_init
            accum_body = f"  %pre_f = fadd fast float %val_f, 0.000000e+00\n{sc_epi}  %bf = fptrunc float %fin_f to bfloat\n{_ct_ptr('%dp', BM, BN, _BK_FULL, '%d_raw', '%i', dt_a, dt_b, dt_bf16)}\n  %dp_b = bitcast i8* %dp to bfloat*\n  store bfloat %bf, bfloat* %dp_b, align 2\n"

        pub_sig = ', i64 addrspace(1)* noundef %pub_ring, i32 addrspace(1)* noundef %pub_done, i32 addrspace(1)* noundef readonly %pub_cfg' if pub_mode else ""
        if is_bf16:
            sm_g, scale_ld, epi_pred = "", "", "%entry"
            sig = f'bfloat addrspace(1)* noundef "air-buffer-no-alias" %X, bfloat addrspace(1)* noundef "air-buffer-no-alias" %W, bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y{sc_arg}{pub_sig}, {"i32 noundef %tid, " if pub_mode else ""}<2 x i32> noundef %group'
            coord_al = "  %coord = alloca [2 x i32], align 4\n" if pub_mode else ""
            ptr_a = f"  %x_off = mul nuw i64 %row0_64, {K}\n  %x_ptr_t = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %x_off\n  %x_i8 = bitcast bfloat addrspace(1)* %x_ptr_t to i8 addrspace(1)*\n"
            ptr_b = f"  %w_off = mul nuw i64 %col0_64, {K}\n  %w_ptr_t = getelementptr inbounds bfloat, bfloat addrspace(1)* %W, i64 %w_off\n  %w_i8 = bitcast bfloat addrspace(1)* %w_ptr_t to i8 addrspace(1)*\n"
            post_mm = (_emit_coord_ptrs() + "\n") if pub_mode else ""
            bfc = (f"{_ct_coord(BM, BN, _BK_FULL, '%c_raw', '%i', '%coord_i8', dt_i32, '%nt', dt_a, dt_b, dt_acc)}\n  %lc = load i32, i32* %coord_0, align 4\n  %lr = load i32, i32* %coord_1, align 4\n") if pub_mode else ""
            epi_val = f"{bfc}{_ct_ptr('%cp', BM, BN, _BK_FULL, '%c_raw', '%i', dt_a, dt_b, dt_acc)}\n  %cp_f = bitcast i8* %cp to float*\n  %val_f = load float, float* %cp_f, align 4\n"
        else:
            sm_g = f"{sm_sx} = internal addrspace(3) global [{BM} x float] undef, align 4\n{sm_sw} = internal addrspace(3) global [{BN} x float] undef, align 4\n"
            sig = f'i8 addrspace(1)* noundef "air-buffer-no-alias" %X, i8 addrspace(1)* noundef "air-buffer-no-alias" %W, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SX, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SW, bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y{sc_arg}{pub_sig}, i32 noundef %tid, <2 x i32> noundef %group'
            coord_al, epi_pred = "  %coord = alloca [2 x i32], align 4\n", "%do_mm"
            scale_ld = _emit_tg_scale_load_ir(BM, BN, ext_m, ext_n, "%SX", "%SW", sm_sx, sm_sw)
            ptr_a = f"  %x_off = mul nuw i64 %row0_64, {K}\n  %x_i8 = getelementptr inbounds i8, i8 addrspace(1)* %X, i64 %x_off\n"
            ptr_b = f"  %w_off = mul nuw i64 %col0_64, {w_row_elems}\n  %w_i8 = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %w_off\n"
            post_mm = "  call void @air.wg.barrier(i32 2, i32 1) #15\n" + _emit_coord_ptrs() + "\n"
            epi_val = (
                f"{_ct_coord(BM, BN, _BK_FULL, '%c_raw', '%i', '%coord_i8', dt_i32, '%nt', dt_a, dt_b, dt_acc)}\n"
                f"  %lc = load i32, i32* %coord_0, align 4\n  %lr = load i32, i32* %coord_1, align 4\n"
                f"{_ct_ptr('%cp', BM, BN, _BK_FULL, '%c_raw', '%i', dt_a, dt_b, dt_acc)}\n"
                f"  %cp_i = bitcast i8* %cp to i32*\n  %ci = load i32, i32* %cp_i, align 4\n"
                f"  %cf = call fast float @air.convert.f.f32.s.i32(i32 %ci) #11\n"
                f"  %lr64 = zext i32 %lr to i64\n  %sxp = getelementptr inbounds [{BM} x float], [{BM} x float] addrspace(3)* {sm_sx}, i64 0, i64 %lr64\n  %sx = load float, float addrspace(3)* %sxp, align 4\n"
                f"  %lc64 = zext i32 %lc to i64\n  %swp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_sw}, i64 0, i64 %lc64\n  %sw = load float, float addrspace(3)* %swp, align 4\n"
                f"  %m0 = fmul fast float %cf, %sx\n  %val_f = fmul fast float %m0, %sw\n"
            )
        do_store = _emit_air_pub_epilogue_ir("%gx", pfx="fkpub") if (pub_mode and not accum_out) else f"{store_init}  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_b16({_ct_desc(BM, BN, _BK_FULL)}, i8* noundef nonnull %d_raw, i8* noundef nonnull %tY_raw, i32 noundef 2, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_bf16}, i32 noundef %nt) #12\n"
        ir = f"""
{desc_g} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BM}, i32 {BN}, i32 {_BK_FULL}, i8 0, i8 1, i8 0, i32 0 }}
{sm_g}{_ct_sz_fn(sz_c, BM, BN, _BK_FULL, 0, 1, 0, 0, dt_a, dt_b, dt_acc, sg_sh)}
{_ct_sz_fn(sz_d, BM, BN, _BK_FULL, 0, 1, 0, 0, dt_a, dt_b, dt_bf16, sg_sh)}
define void @{name}({sig}) local_unnamed_addr #0 {{
entry:
{coord_al}{_emit_strided_allocas('A', 'B', 'Y')}
  %desc = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %tsz = tail call i64 @mesh_tensor_size() #9
  %tA_raw = alloca i8, i64 %tsz, align 8
  %tB_raw = alloca i8, i64 %tsz, align 8
  %tY_raw = alloca i8, i64 %tsz, align 8
  %csz = tail call i64 {sz_c}() #9
  %c_raw = alloca i8, i64 %csz, align 4
  %dsz = tail call i64 {sz_d}() #9
  %d_raw = alloca i8, i64 %dsz, align 2
{sc_load}  %gx = extractelement <2 x i32> %group, i64 0
  %row0 = shl i32 %gx, {bm_sh}
  %gy = extractelement <2 x i32> %group, i64 1
  %col0_base = shl i32 %gy, {bn_sh}
  %col0 = add nuw i32 %col0_base, {n_col_offset}
{clamp_ext}{scale_ld}  %row0_64 = zext i32 %row0 to i64
  %col0_64 = zext i32 %col0 to i64
{ptr_a}{_emit_strided_tensor_2d('A', '%x_i8', K, ext_m, 1, K, tc_a)}
{ptr_b}{_emit_strided_tensor_2d('B', '%w_i8', K, ext_n, 1, K, tc_b)}
  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sgsz, {sg_sh}
{_ct_init(BM, BN, _BK_FULL, '%c_raw', dt_a, dt_b, dt_acc, '%nt')}
{_ct_desc_copy('%desc', desc_g, 'desc')}
{_ct_ptr('%c_base', BM, BN, _BK_FULL, '%c_raw', -1, dt_a, dt_b, dt_acc)}
{_ct_run(op_run, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}
{post_mm}{_ct_init(BM, BN, _BK_FULL, '%d_raw', dt_a, dt_b, dt_bf16, '%nt')}
{accum_load}{_ct_num('%num_el', BM, BN, _BK_FULL, '%c_raw', dt_a, dt_b, '%nt')}
  br label %epi_hdr
epi_hdr:
  %i = phi i16 [ 0, {epi_pred} ], [ %i_next, %epi_latch ]
  %done = icmp eq i16 %i, %num_el
  br i1 %done, label %do_store, label %epi_body
epi_body:
{_ct_valid('%val_ok', BM, BN, _BK_FULL, '%c_raw', '%i', dt_a, dt_b, dt_acc, '%nt')}
  br i1 %val_ok, label %epi_valid, label %epi_latch
epi_valid:
{epi_val}{accum_body}  br label %epi_latch
epi_latch:
  %i_next = add nuw i16 %i, 1
  br label %epi_hdr, !llvm.loop !99
do_store:
{do_store}  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, nsg * 32, dyn_args=pub_dyn_args), ir)

    def emit_nax_codec_gemm(
        self, name: str, K: int, N: int, BM: int, BN: int, weight_micro: Any, *,
        nsg: int = 4, bk_step: Optional[int] = None, sram_budget_bytes: Optional[int] = None,
        lut_budget_bytes: Optional[int] = None,
        plan: Any = None, M_exact: Optional[int] = None, pub_mode: bool = False,
        epilogue_spec: Any = None, strata: Optional[Sequence[Tuple[int, int, Any, str]]] = None,
    ) -> AirKernelSpec:
        """Unified 4-SG Apple M5 NAX compressed-tile GEMM (``dv_b16_tg_b16_f32``) with double-buffered ``sB``."""
        from .codec_micro_ir import emit_codec_air_ssa

        eff_strata: Tuple[Tuple[int, int, Any, str], ...] = tuple(strata) if strata is not None else ((0, int(K), weight_micro, "w_"),)
        if BM not in (16, 32, 64) or BN not in (16, 32, 64) or nsg not in (1, 2, 4) or (BN % nsg) != 0:
            raise ValueError(f"Unsupported NAX codec tile BM={BM}, BN={BN}, nsg={nsg}")
        if plan is not None and (int(plan.bm) != BM or int(plan.bn) != BN or int(plan.num_subgroups) != nsg):
            raise ValueError(
                f"emit_nax_codec_gemm tile mismatch: explicit=({BM},{BN},{nsg}) vs plan=({plan.bm},{plan.bn},{plan.num_subgroups})"
            )
        if not eff_strata or any(kl <= 0 or (kl % 64) != 0 for _, kl, _, _ in eff_strata):
            raise ValueError(f"NAX codec GEMM requires 64-aligned positive K strata, got {[(ks, kl) for ks, kl, _, _ in eff_strata]}")
        eff_bk = int(bk_step) if bk_step is not None else (int(plan.bk) if plan is not None else 64)
        if eff_bk < 64 or (eff_bk & (eff_bk - 1)) != 0 or any((kl % eff_bk) != 0 for _, kl, _, _ in eff_strata):
            raise ValueError(
                f"NAX codec GEMM infeasible bk_step={eff_bk} for K strata {[(ks, kl) for ks, kl, _, _ in eff_strata]}"
            )

        _DT_MAP: Dict[str, Tuple[str, str, int]] = {"u8": ("u8", "i8", 1), "i8": ("i8", "i8", 1), "f16": ("half", "half", 2), "bf16": ("bfloat", "bfloat", 2), "u16": ("i16", "i16", 2), "u32": ("i32", "i32", 4), "f32": ("float", "float", 4)}
        dyn_args_list: List[Tuple[str, str, str]] = [("buf_r", "bfloat", "X")]
        sig_parts: List[str] = ['bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %X']
        for _ks, _kl, micro, wpfx in eff_strata:
            for sp in micro.inputs:
                if not sp.is_scalar:
                    mty, ir_ty, _eb = _DT_MAP.get(sp.dtype, ("u8", "i8", 1))
                    anm = f"{wpfx}{sp.name}"
                    dyn_args_list.append(("buf_r", mty, anm))
                    sig_parts.append(f'{ir_ty} addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %{anm}')
        dyn_args_list.append(("buf_rw", "bfloat", "Y"))
        sig_parts.append('bfloat addrspace(1)* nocapture noundef "air-buffer-no-alias" %Y')
        if pub_mode:
            dyn_args_list.extend([("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")])
            sig_parts.extend(['i64 addrspace(1)* noundef %pub_ring', 'i32 addrspace(1)* noundef %pub_done', 'i32 addrspace(1)* noundef readonly %pub_cfg'])
        dyn_args_list.extend([("tid", "", "tid"), ("group_u2", "", "group")])
        sig_parts.extend(["i32 noundef %tid", "<2 x i32> noundef %group"])
        dyn_args = tuple(dyn_args_list)
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", nsg * 32, dyn_args=dyn_args)

        pred = M_exact is not None and ((M_exact % BM) != 0 or (N % BN) != 0)
        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_bf16, dt_f32, dt_i32, tc_bf16 = dc["bf16"], dc["f32"], dc["i32"], tdc["bf16"]
        sg_sh, bm_sh, bn_sh = _log2_exact(nsg), _log2_exact(BM), _log2_exact(BN)
        bk_step_val = eff_bk
        bk_sh, sub_blks, rows_per_sg = _log2_exact(bk_step_val), bk_step_val // 64, BN // nsg
        sb_slot_elems, sb_total_elems = BN * bk_step_val, 2 * BN * bk_step_val
        if lut_budget_bytes is not None:
            lut_budget = max(0, int(lut_budget_bytes))
        elif plan is not None and int(getattr(plan, "lut_sram_bytes", 0)) > 0:
            lut_budget = int(plan.lut_sram_bytes)
        elif sram_budget_bytes is not None:
            lut_budget = max(0, int(sram_budget_bytes) - sb_total_elems * 2)
        else:
            lut_budget = 0
        if sram_budget_bytes is not None and (sb_total_elems * 2) > int(sram_budget_bytes):
            raise ValueError(
                f"NAX codec GEMM sB SRAM ({sb_total_elems * 2} B) exceeds sram_budget_bytes={sram_budget_bytes}"
            )
        desc_g, sm_sb, sz_c, sz_d = f"@{name}_desc", f"@{name}_sb", f"@{name}_szc", f"@{name}_szd"
        ext_m, ext_n = ("%s_rows", "%s_cols") if pred else (str(BM), str(BN))
        clamp_ext = _emit_clamp_ext(int(M_exact), N, BM, BN) if (pred and M_exact is not None) else ""
        sc_epi = _emit_nax_epilogue_f32("%pre_f", False, epilogue_spec, "ncd", "%fin_f")
        tY_init = f"  %y_row = mul nuw i64 %row0_64, {N}\n  %y_off = add nuw i64 %y_row, %col0_64\n  %y_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_off\n  %y_i8 = bitcast bfloat addrspace(1)* %y_ptr to i8 addrspace(1)*\n{_emit_strided_tensor_2d('Y', '%y_i8', ext_n, ext_m, 1, N, tc_bf16)}\n"

        stratum_ir_blocks: List[str] = []
        tg_lut_globals: List[str] = []
        tg_lut_preload_ir: List[str] = []
        lut_seq = 0
        used_lut_bytes = 0
        for si, (k_start, k_len, micro, wpfx) in enumerate(eff_strata):
            n_ksteps, nkb, dpfx = k_len // bk_step_val, k_len // 64, f"dec_s{si}"
            next_lbl = f"s{si + 1}_pre" if si + 1 < len(eff_strata) else "epi_start"
            gep_lines: List[str] = []
            tg_lut_map: Dict[str, str] = {}
            for sp in micro.inputs:
                if sp.is_scalar:
                    continue
                _mty, ir_ty, eb = _DT_MAP.get(sp.dtype, ("u8", "i8", 1))
                anm = f"{wpfx}{sp.name}"
                if sp.role == "lut" and ir_ty in ("float", "i8") and 0 < int(sp.block_bytes) and (used_lut_bytes + int(sp.block_bytes)) <= lut_budget:
                    n_el = max(1, int(sp.block_bytes) // eb)
                    sm_l = f"@{name}_lut_{lut_seq}"
                    tg_p = f"%tg_lut_p_{lut_seq}"
                    tg_lut_globals.append(f"{sm_l} = internal addrspace(3) global [{n_el} x {ir_ty}] undef, align 16")
                    tg_lut_preload_ir.append(
                        f"  %lut_ok_{lut_seq} = icmp ult i32 %tid, {n_el}\n"
                        f"  br i1 %lut_ok_{lut_seq}, label %lut_ld_{lut_seq}, label %lut_dn_{lut_seq}\n"
                        f"lut_ld_{lut_seq}:\n"
                        f"  %lut_i64_{lut_seq} = zext i32 %tid to i64\n"
                        f"  %lut_gp_{lut_seq} = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %{anm}, i64 %lut_i64_{lut_seq}\n"
                        f"  %lut_v_{lut_seq} = load {ir_ty}, {ir_ty} addrspace(1)* %lut_gp_{lut_seq}, align {eb}\n"
                        f"  %lut_sp_{lut_seq} = getelementptr inbounds [{n_el} x {ir_ty}], [{n_el} x {ir_ty}] addrspace(3)* {sm_l}, i64 0, i64 %lut_i64_{lut_seq}\n"
                        f"  store {ir_ty} %lut_v_{lut_seq}, {ir_ty} addrspace(3)* %lut_sp_{lut_seq}, align {eb}\n"
                        f"  br label %lut_dn_{lut_seq}\n"
                        f"lut_dn_{lut_seq}:\n"
                        f"  {tg_p} = getelementptr inbounds [{n_el} x {ir_ty}], [{n_el} x {ir_ty}] addrspace(3)* {sm_l}, i64 0, i64 0\n"
                    )
                    tg_lut_map[sp.name] = tg_p
                    used_lut_bytes += int(sp.block_bytes)
                    lut_seq += 1
                elif sp.role == "row_scale":
                    gep_lines.append(f"  %{dpfx}_p_{sp.name} = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %{anm}, i64 %s{si}_nr64")
                elif sp.role in ("lut", "global_scale", "diag"):
                    gep_lines.append(f"  %{dpfx}_p_{sp.name} = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %{anm}, i64 0")
                else:
                    gep_lines.append(f"  %{dpfx}_{sp.name}_o = mul nuw i64 %s{si}_fb, {max(1, int(sp.block_bytes) // eb)}\n  %{dpfx}_p_{sp.name} = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %{anm}, i64 %{dpfx}_{sp.name}_o")
            ssa_txt = emit_codec_air_ssa(micro, prefix=dpfx, tg_lut_bufs=tg_lut_map)
            for sp in micro.inputs:
                if not sp.is_scalar and sp.name not in tg_lut_map:
                    ssa_txt = ssa_txt.replace(f"%{sp.name},", f"%{dpfx}_p_{sp.name},").replace(f"%{sp.name} ", f"%{dpfx}_p_{sp.name} ")
            koff_ir = f"  %s{si}_koff = add nuw i64 %s{si}_kcol, {k_start}\n" if k_start > 0 else f"  %s{si}_koff = add nuw i64 %s{si}_kcol, 0\n"
            pre_bar = "  call void @air.wg.barrier(i32 2, i32 1) #15\n" if si > 0 else ""
            stratum_ir_blocks.append(
                f"s{si}_pre:\n{pre_bar}  br label %s{si}_k_hdr\ns{si}_k_hdr:\n"
                f"  %s{si}_ks = phi i32 [ 0, %s{si}_pre ], [ %s{si}_ks_n, %s{si}_k_latch ]\n"
                f"  %s{si}_kdone = icmp eq i32 %s{si}_ks, {n_ksteps}\n  br i1 %s{si}_kdone, label %{next_lbl}, label %s{si}_k_body\n"
                f"s{si}_k_body:\n  %s{si}_par = and i32 %s{si}_ks, 1\n  %s{si}_is1 = icmp ne i32 %s{si}_par, 0\n"
                f"  %s{si}_slot_off = select i1 %s{si}_is1, i64 {sb_slot_elems}, i64 0\n  %s{si}_kb0 = mul nuw i32 %s{si}_ks, {sub_blks}\n  br label %s{si}_r_hdr\n"
                f"s{si}_r_hdr:\n  %s{si}_ri = phi i32 [ 0, %s{si}_k_body ], [ %s{si}_ri_n, %s{si}_r_latch ]\n"
                f"  %s{si}_rdone = icmp eq i32 %s{si}_ri, {rows_per_sg}\n  br i1 %s{si}_rdone, label %s{si}_mma, label %s{si}_r_body\n"
                f"s{si}_r_body:\n  %s{si}_rloc = add nuw i32 %sg_rbase, %s{si}_ri\n  %s{si}_nrow = add nuw i32 %col0, %s{si}_rloc\n"
                f"  %s{si}_nr64 = zext i32 %s{si}_nrow to i64\n  %s{si}_rb = mul nuw i64 %s{si}_nr64, {nkb}\n"
                f"  %s{si}_sbr = shl nuw i32 %s{si}_rloc, {bk_sh}\n  %s{si}_inb = icmp ult i32 %s{si}_nrow, {N}\n  br label %s{si}_sub_hdr\n"
                f"s{si}_sub_hdr:\n  %s{si}_sub = phi i32 [ 0, %s{si}_r_body ], [ %s{si}_sub_n, %s{si}_sub_latch ]\n"
                f"  %s{si}_sdone = icmp eq i32 %s{si}_sub, {sub_blks}\n  br i1 %s{si}_sdone, label %s{si}_r_latch, label %s{si}_sub_body\n"
                f"s{si}_sub_body:\n  %s{si}_sub64 = shl nuw i32 %s{si}_sub, 6\n  %s{si}_scol = or i32 %s{si}_sub64, %lane2\n"
                f"  %s{si}_sbo32 = or i32 %s{si}_sbr, %s{si}_scol\n  %s{si}_sbo64 = zext i32 %s{si}_sbo32 to i64\n  %s{si}_sbo = add nuw i64 %s{si}_slot_off, %s{si}_sbo64\n"
                f"  %s{si}_sbp = getelementptr inbounds [{sb_total_elems} x bfloat], [{sb_total_elems} x bfloat] addrspace(3)* {sm_sb}, i64 0, i64 %s{si}_sbo\n"
                f"  %s{si}_sbvp = bitcast bfloat addrspace(3)* %s{si}_sbp to <2 x bfloat> addrspace(3)*\n  br i1 %s{si}_inb, label %s{si}_dec, label %s{si}_zero\n"
                f"s{si}_dec:\n  %s{si}_kb = add nuw i32 %s{si}_kb0, %s{si}_sub\n  %s{si}_kb64 = zext i32 %s{si}_kb to i64\n  %s{si}_fb = add nuw i64 %s{si}_rb, %s{si}_kb64\n"
                f"{chr(10).join(gep_lines)}\n{ssa_txt.rstrip()}\n"
                f"  %s{si}_bfa = fptrunc float %{dpfx}_out_a to bfloat\n  %s{si}_bfb = fptrunc float %{dpfx}_out_b to bfloat\n"
                f"  %s{si}_v0 = insertelement <2 x bfloat> undef, bfloat %s{si}_bfa, i64 0\n  %s{si}_v1 = insertelement <2 x bfloat> %s{si}_v0, bfloat %s{si}_bfb, i64 1\n"
                f"  store <2 x bfloat> %s{si}_v1, <2 x bfloat> addrspace(3)* %s{si}_sbvp, align 4\n  br label %s{si}_sub_latch\n"
                f"s{si}_zero:\n  store <2 x bfloat> zeroinitializer, <2 x bfloat> addrspace(3)* %s{si}_sbvp, align 4\n  br label %s{si}_sub_latch\n"
                f"s{si}_sub_latch:\n  %s{si}_sub_n = add nuw i32 %s{si}_sub, 1\n  br label %s{si}_sub_hdr\n"
                f"s{si}_r_latch:\n  %s{si}_ri_n = add nuw i32 %s{si}_ri, 1\n  br label %s{si}_r_hdr\n"
                f"s{si}_mma:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  %s{si}_k64 = zext i32 %s{si}_ks to i64\n  %s{si}_kcol = shl nuw i64 %s{si}_k64, {bk_sh}\n"
                f"{koff_ir}  %s{si}_xoff = add nuw i64 %x_row_base, %s{si}_koff\n"
                f"  %s{si}_xptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %s{si}_xoff\n  %s{si}_xi8 = bitcast bfloat addrspace(1)* %s{si}_xptr to i8 addrspace(1)*\n"
                f"  %s{si}_sb_slot = getelementptr inbounds [{sb_total_elems} x bfloat], [{sb_total_elems} x bfloat] addrspace(3)* {sm_sb}, i64 0, i64 %s{si}_slot_off\n"
                f"  %s{si}_sbi8 = bitcast bfloat addrspace(3)* %s{si}_sb_slot to i8 addrspace(3)*\n"
                f"{_ct_tensor_init('global', '%tA', f'%s{si}_xi8', '%eA_p', '%sA_p', tc_bf16)}\n"
                f"{_ct_tensor_init('local', '%tB', f'%s{si}_sbi8', '%eB_p', '%sB_p', tc_bf16)}\n"
                f"{_ct_run('@__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_b16_f32_v2', '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}\n"
                f"  br label %s{si}_k_latch\ns{si}_k_latch:\n  %s{si}_ks_n = add nuw i32 %s{si}_ks, 1\n  br label %s{si}_k_hdr"
            )

        if sram_budget_bytes is not None and (sb_total_elems * 2 + used_lut_bytes) > int(sram_budget_bytes):
            raise ValueError(
                f"NAX codec GEMM sB+LUT SRAM ({sb_total_elems * 2 + used_lut_bytes} B) exceeds sram_budget_bytes={sram_budget_bytes}"
            )
        coord_al, post_mm = ("  %coord = alloca [2 x i32], align 4\n", _emit_coord_ptrs() + "\n") if pub_mode else ("", "")
        if pub_mode:
            pguard = f"  %lr_ok = icmp ult i32 %lr, {ext_m}\n  %lc_ok = icmp ult i32 %lc, {ext_n}\n  %l_ok = and i1 %lr_ok, %lc_ok\n  br i1 %l_ok, label %epi_st, label %epi_latch\nepi_st:\n" if pred else ""
            epi_val = (
                f"{_ct_coord(BM, BN, bk_step_val, '%c_raw', '%i', '%coord_i8', dt_i32, '%nt', dt_bf16, dt_bf16, dt_f32, 0, 1, 1, 1)}\n"
                f"  %lc = load i32, i32* %coord_0, align 4\n  %lr = load i32, i32* %coord_1, align 4\n"
                f"{_ct_ptr('%cp', BM, BN, bk_step_val, '%c_raw', '%i', dt_bf16, dt_bf16, dt_f32, 0, 1, 1, 1)}\n"
                f"  %cp_f = bitcast i8* %cp to float*\n  %val_f = load float, float* %cp_f, align 4\n  %pre_f = fadd fast float %val_f, 0.000000e+00\n{sc_epi}  %bf = fptrunc float %fin_f to bfloat\n{pguard}"
                f"  %gr = add nuw i32 %row0, %lr\n  %gc = add nuw i32 %col0, %lc\n  %gr64 = zext i32 %gr to i64\n  %gc64 = zext i32 %gc to i64\n"
                f"  %y_rr = mul nuw i64 %gr64, {N}\n  %y_idx = add nuw i64 %y_rr, %gc64\n  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_idx\n"
                f"  %y_epi = bitcast bfloat addrspace(1)* %y_ep to i16 addrspace(1)*\n  %bf_i16 = bitcast bfloat %bf to i16\n"
                f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bf_i16, i16 addrspace(1)* noundef align 2 %y_epi) #9\n"
            )
            do_store = _emit_air_pub_epilogue_ir("%gx", pfx="ncpub")
        else:
            epi_val = (
                f"{_ct_ptr('%cp', BM, BN, bk_step_val, '%c_raw', '%i', dt_bf16, dt_bf16, dt_f32, 0, 1, 1, 1)}\n"
                f"  %cp_f = bitcast i8* %cp to float*\n  %val_f = load float, float* %cp_f, align 4\n  %pre_f = fadd fast float %val_f, 0.000000e+00\n{sc_epi}  %bf = fptrunc float %fin_f to bfloat\n"
                f"{_ct_ptr('%dp', BM, BN, bk_step_val, '%d_raw', '%i', dt_bf16, dt_bf16, dt_bf16, 0, 1, 1, 1)}\n  %dp_b = bitcast i8* %dp to bfloat*\n  store bfloat %bf, bfloat* %dp_b, align 2\n"
            )
            do_store = f"{tY_init}  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_b16({_ct_desc(BM, BN, bk_step_val, 0, 1, 1, 1)}, i8* noundef nonnull %d_raw, i8* noundef nonnull %tY_raw, i32 noundef 2, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %nt) #12\n"

        lut_glob_ir = ("\n".join(tg_lut_globals) + "\n") if tg_lut_globals else ""
        lut_init_ir = ("".join(tg_lut_preload_ir) + "  call void @air.wg.barrier(i32 2, i32 1) #15\n") if tg_lut_preload_ir else ""
        zero_pred = f"%lut_dn_{lut_seq - 1}" if lut_seq > 0 else "%entry"
        ir = (
            f"\n{desc_g} = internal constant %\"struct.mpp::tensor_ops::matmul2d_descriptor\" {{ i32 {BM}, i32 {BN}, i32 {bk_step_val}, i8 0, i8 1, i8 1, i32 1 }}\n"
            f"{sm_sb} = internal addrspace(3) global [{sb_total_elems} x bfloat] undef, align 16\n"
            f"{lut_glob_ir}"
            f"{_ct_sz_fn(sz_c, BM, BN, bk_step_val, 0, 1, 1, 1, dt_bf16, dt_bf16, dt_f32, sg_sh)}\n"
            f"{_ct_sz_fn(sz_d, BM, BN, bk_step_val, 0, 1, 1, 1, dt_bf16, dt_bf16, dt_bf16, sg_sh)}\n"
            f"define void @{name}({', '.join(sig_parts)}) local_unnamed_addr #0 {{\nentry:\n{coord_al}{_emit_strided_allocas('A', 'B', 'Y')}\n"
            f"  %desc = alloca %\"struct.mpp::tensor_ops::matmul2d_descriptor\", align 4\n  %tsz = tail call i64 @mesh_tensor_size() #9\n"
            f"  %tA_raw = alloca i8, i64 %tsz, align 8\n  %tB_raw = alloca i8, i64 %tsz, align 8\n  %tY_raw = alloca i8, i64 %tsz, align 8\n"
            f"  %csz = tail call i64 {sz_c}() #9\n  %c_raw = alloca i8, i64 %csz, align 4\n  %dsz = tail call i64 {sz_d}() #9\n  %d_raw = alloca i8, i64 %dsz, align 2\n"
            f"  %gx = extractelement <2 x i32> %group, i64 0\n  %row0 = shl i32 %gx, {bm_sh}\n  %gy = extractelement <2 x i32> %group, i64 1\n  %col0 = shl i32 %gy, {bn_sh}\n"
            f"  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1\n  %sg_rbase = mul nuw i32 %sg, {rows_per_sg}\n"
            f"{clamp_ext}  %row0_64 = zext i32 %row0 to i64\n  %col0_64 = zext i32 %col0 to i64\n  %x_row_base = mul nuw i64 %row0_64, {K}\n"
            f"{_emit_tensor_meta_setup('A', 1, K, e0=bk_step_val, e1=ext_m)}\n{_emit_tensor_meta_setup('B', 1, bk_step_val, e0=bk_step_val, e1=BN)}\n"
            f"  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11\n  %nt = shl i32 %sgsz, {sg_sh}\n"
            f"{_ct_init(BM, BN, bk_step_val, '%c_raw', dt_bf16, dt_bf16, dt_f32, '%nt', 0, 1, 1, 1)}\n{_ct_desc_copy('%desc', desc_g, 'desc')}\n"
            f"{_ct_ptr('%c_base', BM, BN, bk_step_val, '%c_raw', -1, dt_bf16, dt_bf16, dt_f32, 0, 1, 1, 1)}\n"
            f"{_ct_num('%num_el', BM, BN, bk_step_val, '%c_raw', dt_bf16, dt_bf16, '%nt', 0, 1, 1, 1)}\n{lut_init_ir}  br label %zero_c_hdr\n"
            f"{_emit_coop_zero_loop('zero_c_hdr', 'zero_c_body', zero_pred, 's0_pre', BM, BN, bk_step_val, '%c_raw', dt_bf16, dt_bf16, dt_f32, is_f32=True, ta=0, tb=1, rel=1, mode=1, num_var='%num_el')}\n"
            f"{chr(10).join(stratum_ir_blocks)}\nepi_start:\n{post_mm}{_ct_init(BM, BN, bk_step_val, '%d_raw', dt_bf16, dt_bf16, dt_bf16, '%nt', 0, 1, 1, 1)}\n  br label %epi_hdr\n"
            f"epi_hdr:\n  %i = phi i16 [ 0, %epi_start ], [ %i_next, %epi_latch ]\n  %done = icmp eq i16 %i, %num_el\n  br i1 %done, label %do_store, label %epi_body\n"
            f"epi_body:\n{_ct_valid('%val_ok', BM, BN, bk_step_val, '%c_raw', '%i', dt_bf16, dt_bf16, dt_f32, '%nt', 0, 1, 1, 1)}\n  br i1 %val_ok, label %epi_valid, label %epi_latch\n"
            f"epi_valid:\n{epi_val}  br label %epi_latch\nepi_latch:\n  %i_next = add nuw i16 %i, 1\n  br label %epi_hdr, !llvm.loop !99\ndo_store:\n{do_store}  ret void\n}}\n"
        )
        return self._register(AirKernelSpec(name, "air_dyn", nsg * 32, dyn_args=dyn_args), ir)

    def emit_row_quant_i8(
        self, name: str, K: int, *, do_fwht: bool = False, rad_sign_mask: int = _RAD_SIGN64_BASE,
        use_reg_fast: Optional[bool] = None,
    ) -> AirKernelSpec:
        """Single-pass register-resident Apple AIR64 ``BF16 -> [RAD_FWHT64] -> row-scaled INT8 + sX``."""
        dyn_args: Tuple[Tuple[str, str, str], ...] = (
            ("buf_r", "bfloat", "X"), ("buf_w", "i8", "Y"), ("buf_w", "float", "SX"),
            ("lane", "", "lane"), ("sg", "", "sg"), ("group_u1", "", "group"),
        )
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", 256, dyn_args=dyn_args)
        if K % 64 != 0 or K <= 0:
            raise ValueError(f"emit_row_quant_i8 requires positive K%64==0, got K={K}")
        sm_am = f"@{name}_am"
        # _emit_rad_sign_hoist maps bit=1 -> +1.0, bit=0 -> -1.0; invert SM120/MicroIR convention (bit=1 -> negate).
        hoist_mask = (~int(rad_sign_mask)) & ((1 << 64) - 1)
        sign_ir = _emit_rad_sign_hoist(hoist_mask) if do_fwht else ""
        sig = (
            'bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %X, '
            'i8 addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %Y, '
            'float addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %SX, '
            'i32 noundef %lane, i32 noundef %sg, i32 noundef %group'
        )
        if use_reg_fast is not None:
            if bool(use_reg_fast) and (K % 512) != 0:
                raise ValueError(f"emit_row_quant_i8 use_reg_fast=True requires K%512==0, got K={K}")
            eff_reg_fast = bool(use_reg_fast)
        else:
            eff_reg_fast = (K % 512 == 0) and (K <= 4096)

        def _qstore(va: str, vb: str, off64: str, inv_sc: str, sfx: str) -> str:
            return (
                f"  %qa0{sfx} = fmul fast float {va}, {inv_sc}\n  %qb0{sfx} = fmul fast float {vb}, {inv_sc}\n"
                f"  %qa1{sfx} = call fast float @air.fast_rint.f32(float %qa0{sfx}) #11\n"
                f"  %qb1{sfx} = call fast float @air.fast_rint.f32(float %qb0{sfx}) #11\n"
                f"  %qa2{sfx} = call fast float @air.fast_clamp.f32(float %qa1{sfx}, float -1.270000e+02, float 1.270000e+02) #11\n"
                f"  %qb2{sfx} = call fast float @air.fast_clamp.f32(float %qb1{sfx}, float -1.270000e+02, float 1.270000e+02) #11\n"
                f"  %qa3{sfx} = call i8 @air.convert.s.i8.f.f32(float %qa2{sfx}) #11\n"
                f"  %qb3{sfx} = call i8 @air.convert.s.i8.f.f32(float %qb2{sfx}) #11\n"
                f"  %qv0{sfx} = insertelement <2 x i8> undef, i8 %qa3{sfx}, i32 0\n"
                f"  %qv1{sfx} = insertelement <2 x i8> %qv0{sfx}, i8 %qb3{sfx}, i32 1\n"
                f"  %yp{sfx} = getelementptr inbounds i8, i8 addrspace(1)* %yr, i64 {off64}\n"
                f"  %ypv{sfx} = bitcast i8 addrspace(1)* %yp{sfx} to <2 x i8> addrspace(1)*\n"
                f"  store <2 x i8> %qv1{sfx}, <2 x i8> addrspace(1)* %ypv{sfx}, align 2\n"
            )

        if eff_reg_fast:
            n_blk = K // 512
            parts = [
                f"\n{sm_am} = internal addrspace(3) global [8 x float] undef, align 4\n",
                f"define void @{name}({sig}) local_unnamed_addr #0 {{\nentry:\n",
                f"  %m64 = zext i32 %group to i64\n  %row_off = mul nuw i64 %m64, {K}\n",
                "  %xr = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %row_off\n",
                "  %yr = getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 %row_off\n",
                f"  %lane2 = shl nuw i32 %lane, 1\n{sign_ir}\n",
            ]
            am_var, z_pairs = "0.000000e+00", []
            for b in range(n_blk):
                parts.append(
                    f"  %kb_{b} = add nuw i32 %sg, {b * 8}\n  %koff_{b} = shl nuw i32 %kb_{b}, 6\n"
                    f"  %off_{b} = or i32 %koff_{b}, %lane2\n  %off64_{b} = zext i32 %off_{b} to i64\n"
                    f"  %xp_{b} = getelementptr inbounds bfloat, bfloat addrspace(1)* %xr, i64 %off64_{b}\n"
                    f"  %xpv_{b} = bitcast bfloat addrspace(1)* %xp_{b} to <2 x bfloat> addrspace(1)*\n"
                    f"  %xv_{b} = load <2 x bfloat>, <2 x bfloat> addrspace(1)* %xpv_{b}, align 4\n"
                    f"  %x0b_{b} = extractelement <2 x bfloat> %xv_{b}, i32 0\n  %x1b_{b} = extractelement <2 x bfloat> %xv_{b}, i32 1\n"
                    f"  %x0_{b} = fpext bfloat %x0b_{b} to float\n  %x1_{b} = fpext bfloat %x1b_{b} to float\n"
                )
                if do_fwht:
                    fw_ir, za, zb = _emit_fwht64_ssa(f"%x0_{b}", f"%x1_{b}", "%lane", f"fw{b}", apply_sign=True)
                    parts.append(fw_ir + "\n")
                else:
                    za, zb = f"%x0_{b}", f"%x1_{b}"
                z_pairs.append((za, zb))
                parts.append(
                    f"  %fa_{b} = call fast float @air.fast_fabs.f32(float {za}) #11\n"
                    f"  %fb_{b} = call fast float @air.fast_fabs.f32(float {zb}) #11\n"
                    f"  %fab_{b} = call fast float @air.fast_fmax.f32(float %fa_{b}, float %fb_{b}) #11\n"
                    f"  %am_{b} = call fast float @air.fast_fmax.f32(float {am_var}, float %fab_{b}) #11\n"
                )
                am_var = f"%am_{b}"
            parts.append(
                f"  %sg_am = call fast float @air.simd_max.f32(float {am_var}) #15\n"
                "  %is_l0 = icmp eq i32 %lane, 0\n  br i1 %is_l0, label %st_sg, label %bar1\nst_sg:\n"
                f"  %sg64 = zext i32 %sg to i64\n  %pa = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_am}, i64 0, i64 %sg64\n"
                "  store float %sg_am, float addrspace(3)* %pa, align 4\n  br label %bar1\nbar1:\n"
                "  call void @air.wg.barrier(i32 2, i32 1) #15\n  %lt8 = icmp ult i32 %lane, 8\n"
                "  %l8_idx = select i1 %lt8, i32 %lane, i32 0\n  %l8_64 = zext i32 %l8_idx to i64\n"
                f"  %ra_p = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_am}, i64 0, i64 %l8_64\n"
                "  %ra_ld = load float, float addrspace(3)* %ra_p, align 4\n"
                "  %ra_v = select i1 %lt8, float %ra_ld, float 0.000000e+00\n"
                "  %tot_am = call fast float @air.simd_max.f32(float %ra_v) #15\n"
                f"  %sc_raw = fmul fast float %tot_am, {_f32_llvm_hex(1.0 / 127.0)}\n"
                f"  %sc = call fast float @air.fast_fmax.f32(float %sc_raw, float {_f32_llvm_hex(1e-8)}) #11\n"
                "  %inv_sc = fdiv fast float 1.000000e+00, %sc\n"
                "  %is_t0 = and i1 %is_l0, %is_sg0\n"
            )
            # inject %is_sg0 before %is_t0 cleanly
            parts[-1] = parts[-1].replace("  %is_t0 = and i1 %is_l0, %is_sg0\n", "  %is_sg0 = icmp eq i32 %sg, 0\n  %is_t0 = and i1 %is_l0, %is_sg0\n  br i1 %is_t0, label %st_sc, label %do_q\nst_sc:\n  %sxp = getelementptr inbounds float, float addrspace(1)* %SX, i64 %m64\n  store float %sc, float addrspace(1)* %sxp, align 4\n  br label %do_q\ndo_q:\n")
            for b, (za, zb) in enumerate(z_pairs):
                parts.append(_qstore(za, zb, f"%off64_{b}", "%inv_sc", f"_{b}"))
            parts.append("  ret void\n}\n")
            return self._register(AirKernelSpec(name, "air_dyn", 256, dyn_args=dyn_args), "".join(parts))

        kb_total = K // 64
        fw1_ir, p1a, p1b = _emit_fwht64_ssa("%x0_1", "%x1_1", "%lane", "fw1", apply_sign=True) if do_fwht else ("", "%x0_1", "%x1_1")
        fw2_ir, p2a, p2b = _emit_fwht64_ssa("%x0_2", "%x1_2", "%lane", "fw2", apply_sign=True) if do_fwht else ("", "%x0_2", "%x1_2")
        ir = f"""
{sm_am} = internal addrspace(3) global [8 x float] undef, align 4
define void @{name}({sig}) local_unnamed_addr #0 {{
entry:
  %m64 = zext i32 %group to i64
  %row_off = mul nuw i64 %m64, {K}
  %xr = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %row_off
  %yr = getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 %row_off
  %lane2 = shl nuw i32 %lane, 1
{sign_ir}
  br label %p1_hdr
p1_hdr:
  %kb = phi i32 [ %sg, %entry ], [ %kb_n, %p1_body ]
  %am = phi float [ 0.000000e+00, %entry ], [ %am_n, %p1_body ]
  %in1 = icmp ult i32 %kb, {kb_total}
  br i1 %in1, label %p1_body, label %p1_red
p1_body:
  %koff = shl nuw i32 %kb, 6
  %off = or i32 %koff, %lane2
  %off64 = zext i32 %off to i64
  %xp1 = getelementptr inbounds bfloat, bfloat addrspace(1)* %xr, i64 %off64
  %xpv1 = bitcast bfloat addrspace(1)* %xp1 to <2 x bfloat> addrspace(1)*
  %xv1 = load <2 x bfloat>, <2 x bfloat> addrspace(1)* %xpv1, align 4
  %x0b1 = extractelement <2 x bfloat> %xv1, i32 0
  %x1b1 = extractelement <2 x bfloat> %xv1, i32 1
  %x0_1 = fpext bfloat %x0b1 to float
  %x1_1 = fpext bfloat %x1b1 to float
{fw1_ir}
  %fa1 = call fast float @air.fast_fabs.f32(float {p1a}) #11
  %fb1 = call fast float @air.fast_fabs.f32(float {p1b}) #11
  %fab1 = call fast float @air.fast_fmax.f32(float %fa1, float %fb1) #11
  %am_n = call fast float @air.fast_fmax.f32(float %am, float %fab1) #11
  %kb_n = add nuw i32 %kb, 8
  br label %p1_hdr
p1_red:
  %sg_am = call fast float @air.simd_max.f32(float %am) #15
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %st_sg, label %bar1
st_sg:
  %sg64 = zext i32 %sg to i64
  %pa = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_am}, i64 0, i64 %sg64
  store float %sg_am, float addrspace(3)* %pa, align 4
  br label %bar1
bar1:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %lt8 = icmp ult i32 %lane, 8
  %l8_idx = select i1 %lt8, i32 %lane, i32 0
  %l8_64 = zext i32 %l8_idx to i64
  %ra_p = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_am}, i64 0, i64 %l8_64
  %ra_ld = load float, float addrspace(3)* %ra_p, align 4
  %ra_v = select i1 %lt8, float %ra_ld, float 0.000000e+00
  %tot_am = call fast float @air.simd_max.f32(float %ra_v) #15
  %sc_raw = fmul fast float %tot_am, {_f32_llvm_hex(1.0 / 127.0)}
  %sc = call fast float @air.fast_fmax.f32(float %sc_raw, float {_f32_llvm_hex(1e-8)}) #11
  %inv_sc = fdiv fast float 1.000000e+00, %sc
  %is_sg0 = icmp eq i32 %sg, 0
  %is_t0 = and i1 %is_l0, %is_sg0
  br i1 %is_t0, label %st_sc, label %p2_hdr
st_sc:
  %sxp = getelementptr inbounds float, float addrspace(1)* %SX, i64 %m64
  store float %sc, float addrspace(1)* %sxp, align 4
  br label %p2_hdr
p2_hdr:
  %kb2 = phi i32 [ %sg, %bar1 ], [ %sg, %st_sc ], [ %kb2_n, %p2_body ]
  %in2 = icmp ult i32 %kb2, {kb_total}
  br i1 %in2, label %p2_body, label %exit
p2_body:
  %koff2 = shl nuw i32 %kb2, 6
  %off2 = or i32 %koff2, %lane2
  %off2_64 = zext i32 %off2 to i64
  %xp2 = getelementptr inbounds bfloat, bfloat addrspace(1)* %xr, i64 %off2_64
  %xpv2 = bitcast bfloat addrspace(1)* %xp2 to <2 x bfloat> addrspace(1)*
  %xv2 = load <2 x bfloat>, <2 x bfloat> addrspace(1)* %xpv2, align 4
  %x0b2 = extractelement <2 x bfloat> %xv2, i32 0
  %x1b2 = extractelement <2 x bfloat> %xv2, i32 1
  %x0_2 = fpext bfloat %x0b2 to float
  %x1_2 = fpext bfloat %x1b2 to float
{fw2_ir}
{_qstore(p2a, p2b, "%off2_64", "%inv_sc", "_p2")}  %kb2_n = add nuw i32 %kb2, 8
  br label %p2_hdr
exit:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, "air_dyn", 256, dyn_args=dyn_args), ir)

    def emit_nax_codec_i8_gemm(
        self, name: str, M: int, N: int, K: int, *,
        bulk_kind: str = "int4", k_hi: int = 0, BM: int = 64, BN: int = 64,
        nsg: int = 4, bk_step: Optional[int] = None, sram_budget_bytes: Optional[int] = None,
        plan: Any = None, epilogue_spec: Any = None,
    ) -> AirKernelSpec:
        """Unified Apple M5 Max Fast-MMA ``INT8 @ INT8`` NAX codec + ``BlockSplitSum`` GEMM.

        Projects sub-8-bit codecs (``int4``, ``int6``, ``lut4_i8``, ``lut2_i8``, ``nvfp4``, ``int8``)
        directly into Apple Silicon's peak ``INT8 @ INT8`` NAX image (``dv_i8_tg_i8_i32`` / ``dv_i8_dv_i8_i32``)
        with optional fused ``BF16 @ BF16`` outlier stratum (``k_hi > 0``) reducing into ONE FP32 image.
        """
        if bulk_kind not in ("int4", "int6", "lut4_i8", "lut2_i8", "nvfp4", "int8"):
            raise ValueError(f"Unsupported bulk_kind={bulk_kind!r}")
        if plan is not None and (int(plan.bm) != BM or int(plan.bn) != BN or int(plan.num_subgroups) != nsg):
            raise ValueError(
                f"emit_nax_codec_i8_gemm tile mismatch: explicit=({BM},{BN},{nsg}) vs plan=({plan.bm},{plan.bn},{plan.num_subgroups})"
            )
        k_lo = int(K) - int(k_hi)
        if k_hi < 0 or k_lo <= 0 or (k_lo % 64) != 0 or (k_hi > 0 and (k_hi % 16) != 0):
            raise ValueError(f"Invalid BlockSplit geometry K={K}, k_hi={k_hi}, k_lo={k_lo}")
        max_wg = nsg * 32
        eff_bk = int(bk_step) if bk_step is not None else (int(plan.bk) if plan is not None else 64)
        if eff_bk not in (64, 128) or (k_lo % eff_bk) != 0:
            raise ValueError(f"emit_nax_codec_i8_gemm requires bk_step in (64, 128) dividing k_lo={k_lo}, got bk_step={eff_bk}")
        if k_hi > 0 and BM * BN * 4 < 2 * BN * eff_bk:
            raise ValueError(
                f"emit_nax_codec_i8_gemm aliased TG scratch ({BM * BN * 4} B) too small for 2*BN*bk_step={2 * BN * eff_bk} B"
            )
        if bulk_kind != "int8" and ((BN * (eff_bk // 16)) % max_wg != 0 or (max_wg % BN) != 0):
            raise ValueError(
                f"emit_nax_codec_i8_gemm infeasible unpack geometry for BN={BN}, bk_step={eff_bk}, max_wg={max_wg}"
            )
        if sram_budget_bytes is not None:
            req_sram = (
                (BM + BN) * 4
                + (BM * BN * 4 if k_hi > 0 else (2 * BN * eff_bk if bulk_kind != "int8" else 0))
                + (BN * 4 + 64 if bulk_kind == "nvfp4" else (16 if bulk_kind == "lut4_i8" else (4 if bulk_kind == "lut2_i8" else 0)))
            )
            if req_sram > int(sram_budget_bytes):
                raise ValueError(
                    f"emit_nax_codec_i8_gemm required TG SRAM ({req_sram} B) exceeds sram_budget_bytes={sram_budget_bytes}"
                )
        cpr = max_wg // BN
        cpr_sh = _log2_exact(cpr)
        ep_t = eff_bk // cpr  # elements unpacked per thread per K-step (32 or 64)
        bk_sh = _log2_exact(eff_bk)
        bm_sh, bn_sh, sg_sh = _log2_exact(BM), _log2_exact(BN), _log2_exact(nsg)

        dyn_args_list: List[Tuple[str, str, str]] = []
        sig_parts: List[str] = []
        if k_hi > 0:
            dyn_args_list.extend([("buf_r", "bfloat", "A_hi"), ("buf_r", "bfloat", "W_hi")])
            sig_parts.extend([
                'bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A_hi',
                'bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W_hi',
            ])
        dyn_args_list.extend([("buf_r", "i8", "A_lo"), ("buf_r", "u8", "W_data")])
        sig_parts.extend([
            'i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A_lo',
            'i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W_data',
        ])
        if bulk_kind == "nvfp4":
            dyn_args_list.extend([("buf_r", "u8", "W_scale"), ("buf_r", "float", "W_gscale")])
            sig_parts.extend([
                'i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W_scale',
                'float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W_gscale',
            ])
        elif bulk_kind in ("lut4_i8", "lut2_i8"):
            dyn_args_list.append(("buf_r", "i8", "W_lut"))
            sig_parts.append('i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W_lut')
        dyn_args_list.extend([("buf_r", "float", "sA"), ("buf_r", "float", "sW"), ("buf_rw", "bfloat", "O"), ("tid", "", "tid"), ("group_u2", "", "group")])
        sig_parts.extend([
            'float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %sA',
            'float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %sW',
            'bfloat addrspace(1)* nocapture noundef "air-buffer-no-alias" %O',
            "i32 noundef %tid",
            "<2 x i32> noundef %group",
        ])
        dyn_args = tuple(dyn_args_list)
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", max_wg, dyn_args=dyn_args)

        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_bf16, dt_f32, dt_i8, dt_i32 = dc["bf16"], dc["f32"], dc["i8"], dc["i32"]
        tc_bf16, tc_f32, tc_i8 = tdc["bf16"], tdc["f32"], tdc["i8"]
        desc_hi, desc_lo = f"@{name}_dhi", f"@{name}_dlo"
        sm_c, sm_sa, sm_sw = f"@{name}_smc", f"@{name}_sa", f"@{name}_sw"
        sm_invsw, sm_lut = f"@{name}_invsw", f"@{name}_lut"
        sz_hi, sz_lo, sz_d = f"@{name}_szhi", f"@{name}_szlo", f"@{name}_szd"
        sc_epi = _emit_nax_epilogue_f32("%sum_f", False, epilogue_spec, "i8c", "%fin_f")
        tg_run = "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32_v2"
        dv_i8_run = "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i8_i32_v2"

        # Precompute shared TG globals
        sm_decls = [
            f"{sm_sa} = internal addrspace(3) global [{BM} x float] undef, align 16",
            f"{sm_sw} = internal addrspace(3) global [{BN} x float] undef, align 16",
        ]
        if k_hi > 0:
            sm_decls.append(f"{sm_c} = internal addrspace(3) global [{BM * BN} x float] undef, align 16")
        elif bulk_kind != "int8":
            sm_decls.append(f"{sm_c} = internal addrspace(3) global [{2 * BN * eff_bk} x i8] undef, align 16")

        extra_init: List[str] = []
        if bulk_kind == "nvfp4":
            sm_decls.append(f"{sm_invsw} = internal addrspace(3) global [{BN} x float] undef, align 16")
            # e2m1 * 2 is exact signed integer in [-12, 12]; with q_blk = int32(sf * gs/sw_row * 128),
            # (e2m1_x2 * q_blk + 128) >> 8 = exact int8 projection in [-127, 127] with ZERO float ALU per weight!
            e2m1_x2_i32 = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
            sm_decls.append(f"{sm_lut} = internal addrspace(3) global [16 x i32] undef, align 16")
            lut_init_stores = "\n".join(
                f"  %e2p_{i} = getelementptr inbounds [16 x i32], [16 x i32] addrspace(3)* {sm_lut}, i64 0, i64 {i}\n"
                f"  store i32 {v}, i32 addrspace(3)* %e2p_{i}, align 4"
                for i, v in enumerate(e2m1_x2_i32)
            )
            extra_init.extend([
                "  %gs_v = load float, float addrspace(1)* %W_gscale, align 4",
                f"  %gs_128 = fmul fast float %gs_v, {_f32_llvm_hex(128.0)}",
                "  %inv_ok = icmp ult i32 %tid, %en",
                "  br i1 %inv_ok, label %ld_inv, label %ld_inv_dn",
                "ld_inv:",
                "  %inv_tz = zext i32 %tid to i64",
                f"  %inv_swp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_sw}, i64 0, i64 %inv_tz",
                "  %inv_swv = load float, float addrspace(3)* %inv_swp, align 4",
                "  %inv_rat = fdiv fast float %gs_128, %inv_swv",
                f"  %inv_dp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_invsw}, i64 0, i64 %inv_tz",
                "  store float %inv_rat, float addrspace(3)* %inv_dp, align 4",
                "  br label %ld_inv_dn",
                "ld_inv_dn:",
                "  %is_t0_lut = icmp eq i32 %tid, 0",
                "  br i1 %is_t0_lut, label %st_e2m1, label %st_e2m1_dn",
                "st_e2m1:",
                lut_init_stores,
                "  br label %st_e2m1_dn",
                "st_e2m1_dn:",
                "  call void @air.wg.barrier(i32 2, i32 1) #15",
            ])
        elif bulk_kind in ("lut4_i8", "lut2_i8"):
            lut_n = 16 if bulk_kind == "lut4_i8" else 4
            sm_decls.append(f"{sm_lut} = internal addrspace(3) global [{lut_n} x i8] undef, align 16")
            extra_init.extend([
                f"  %lut_ok = icmp ult i32 %tid, {lut_n}",
                "  br i1 %lut_ok, label %ld_lut, label %ld_lut_dn",
                "ld_lut:",
                "  %lut_tz = zext i32 %tid to i64",
                "  %lut_gp = getelementptr inbounds i8, i8 addrspace(1)* %W_lut, i64 %lut_tz",
                "  %lut_gv = load i8, i8 addrspace(1)* %lut_gp, align 1",
                f"  %lut_sp = getelementptr inbounds [{lut_n} x i8], [{lut_n} x i8] addrspace(3)* {sm_lut}, i64 0, i64 %lut_tz",
                "  store i8 %lut_gv, i8 addrspace(3)* %lut_sp, align 1",
                "  br label %ld_lut_dn",
                "ld_lut_dn:",
                "  call void @air.wg.barrier(i32 2, i32 1) #15",
            ])

        def _store_v4_i8(buf_ptr: str, vg: int, vec_var: str, pfx: str, tag: str = "d") -> List[str]:
            return [
                f"  %{pfx}_{tag}{vg}o = add nuw i64 %u_dst_base, {vg * 4}",
                f"  %{pfx}_{tag}{vg}p8 = getelementptr inbounds i8, i8 addrspace(3)* {buf_ptr}, i64 %{pfx}_{tag}{vg}o",
                f"  %{pfx}_{tag}{vg}p4 = bitcast i8 addrspace(3)* %{pfx}_{tag}{vg}p8 to <4 x i8> addrspace(3)*",
                f"  store <4 x i8> {vec_var}, <4 x i8> addrspace(3)* %{pfx}_{tag}{vg}p4, align 4",
            ]

        def _unpack_stage(kb_var: str, buf_ptr: str, pfx: str) -> str:
            ul = [f"  br i1 %u_rok, label %{pfx}_ld, label %{pfx}_zero", f"{pfx}_ld:"]
            if bulk_kind == "int4":
                wpt = ep_t // 8
                ul += [
                    f"  %{pfx}_kbb = lshr i64 {kb_var}, 1",
                    f"  %{pfx}_boff = add nuw i64 %u_bbase, %{pfx}_kbb",
                    f"  %{pfx}_bp8 = getelementptr inbounds i8, i8 addrspace(1)* %W_data, i64 %{pfx}_boff",
                    f"  %{pfx}_bp32 = bitcast i8 addrspace(1)* %{pfx}_bp8 to i32 addrspace(1)*",
                ]
                for wi in range(wpt):
                    ul += [f"  %{pfx}_wp{wi} = getelementptr inbounds i32, i32 addrspace(1)* %{pfx}_bp32, i64 {wi}", f"  %{pfx}_w{wi} = load i32, i32 addrspace(1)* %{pfx}_wp{wi}, align 4"]
                    for g in range(2):
                        for j in range(4):
                            lsh, eid = 28 - (g * 4 + j) * 4, wi * 8 + g * 4 + j
                            ul += ([f"  %{pfx}_s{eid} = shl i32 %{pfx}_w{wi}, {lsh}", f"  %{pfx}_a{eid} = ashr i32 %{pfx}_s{eid}, 28"] if lsh > 0 else [f"  %{pfx}_a{eid} = ashr i32 %{pfx}_w{wi}, 28"]) + [f"  %{pfx}_t{eid} = trunc i32 %{pfx}_a{eid} to i8"]
                        b0, vg = wi * 8 + g * 4, wi * 2 + g
                        ul += [
                            f"  %{pfx}_v{vg}a = insertelement <4 x i8> undef, i8 %{pfx}_t{b0}, i32 0",
                            f"  %{pfx}_v{vg}b = insertelement <4 x i8> %{pfx}_v{vg}a, i8 %{pfx}_t{b0+1}, i32 1",
                            f"  %{pfx}_v{vg}c = insertelement <4 x i8> %{pfx}_v{vg}b, i8 %{pfx}_t{b0+2}, i32 2",
                            f"  %{pfx}_v{vg} = insertelement <4 x i8> %{pfx}_v{vg}c, i8 %{pfx}_t{b0+3}, i32 3",
                            *_store_v4_i8(buf_ptr, vg, f"%{pfx}_v{vg}", pfx),
                        ]
            elif bulk_kind == "int6":
                ng16 = ep_t // 16
                ul += [
                    f"  %{pfx}_kb3 = mul nuw i64 {kb_var}, 3",
                    f"  %{pfx}_kbb = lshr i64 %{pfx}_kb3, 2",
                    f"  %{pfx}_boff = add nuw i64 %u_bbase, %{pfx}_kbb",
                    f"  %{pfx}_bp8 = getelementptr inbounds i8, i8 addrspace(1)* %W_data, i64 %{pfx}_boff",
                    f"  %{pfx}_bp32 = bitcast i8 addrspace(1)* %{pfx}_bp8 to i32 addrspace(1)*",
                ]
                for gi in range(ng16):
                    ul += [
                        f"  %{pfx}_p0_{gi} = getelementptr inbounds i32, i32 addrspace(1)* %{pfx}_bp32, i64 {gi * 3}",
                        f"  %{pfx}_p1_{gi} = getelementptr inbounds i32, i32 addrspace(1)* %{pfx}_bp32, i64 {gi * 3 + 1}",
                        f"  %{pfx}_p2_{gi} = getelementptr inbounds i32, i32 addrspace(1)* %{pfx}_bp32, i64 {gi * 3 + 2}",
                        f"  %{pfx}_w0_{gi} = load i32, i32 addrspace(1)* %{pfx}_p0_{gi}, align 4",
                        f"  %{pfx}_w1_{gi} = load i32, i32 addrspace(1)* %{pfx}_p1_{gi}, align 4",
                        f"  %{pfx}_w2_{gi} = load i32, i32 addrspace(1)* %{pfx}_p2_{gi}, align 4",
                    ]
                    # 16 6-bit values packed into 3 u32s (96 bits)
                    wvars = (f"%{pfx}_w0_{gi}", f"%{pfx}_w1_{gi}", f"%{pfx}_w2_{gi}")
                    for k_i in range(16):
                        bit0 = k_i * 6
                        wi_l, sh_l = bit0 // 32, bit0 % 32
                        eid = gi * 16 + k_i
                        if sh_l <= 26:
                            if sh_l == 0:
                                ul.append(f"  %{pfx}_e{eid} = and i32 {wvars[wi_l]}, 63")
                            else:
                                ul += [f"  %{pfx}_r{eid} = lshr i32 {wvars[wi_l]}, {sh_l}", f"  %{pfx}_e{eid} = and i32 %{pfx}_r{eid}, 63"]
                        else:
                            lo_bits = 32 - sh_l
                            ul += [
                                f"  %{pfx}_lo{eid} = lshr i32 {wvars[wi_l]}, {sh_l}",
                                f"  %{pfx}_hi{eid} = shl i32 {wvars[wi_l + 1]}, {lo_bits}",
                                f"  %{pfx}_cb{eid} = or i32 %{pfx}_lo{eid}, %{pfx}_hi{eid}",
                                f"  %{pfx}_e{eid} = and i32 %{pfx}_cb{eid}, 63",
                            ]
                        ul.append(f"  %{pfx}_t{eid} = trunc i32 %{pfx}_e{eid} to i8")
                    for q in range(4):
                        b0, vg = gi * 16 + q * 4, gi * 4 + q
                        ul += [
                            f"  %{pfx}_v{vg}a = insertelement <4 x i8> undef, i8 %{pfx}_t{b0}, i32 0",
                            f"  %{pfx}_v{vg}b = insertelement <4 x i8> %{pfx}_v{vg}a, i8 %{pfx}_t{b0+1}, i32 1",
                            f"  %{pfx}_v{vg}c = insertelement <4 x i8> %{pfx}_v{vg}b, i8 %{pfx}_t{b0+2}, i32 2",
                            f"  %{pfx}_v{vg}d = insertelement <4 x i8> %{pfx}_v{vg}c, i8 %{pfx}_t{b0+3}, i32 3",
                            f"  %{pfx}_v{vg} = add <4 x i8> %{pfx}_v{vg}d, <i8 -31, i8 -31, i8 -31, i8 -31>",
                            *_store_v4_i8(buf_ptr, vg, f"%{pfx}_v{vg}", pfx),
                        ]
            elif bulk_kind == "lut4_i8":
                wpt = ep_t // 8
                ul += [
                    f"  %{pfx}_kbb = lshr i64 {kb_var}, 1",
                    f"  %{pfx}_boff = add nuw i64 %u_bbase, %{pfx}_kbb",
                    f"  %{pfx}_bp8 = getelementptr inbounds i8, i8 addrspace(1)* %W_data, i64 %{pfx}_boff",
                    f"  %{pfx}_bp32 = bitcast i8 addrspace(1)* %{pfx}_bp8 to i32 addrspace(1)*",
                ]
                for wi in range(wpt):
                    ul += [f"  %{pfx}_wp{wi} = getelementptr inbounds i32, i32 addrspace(1)* %{pfx}_bp32, i64 {wi}", f"  %{pfx}_w{wi} = load i32, i32 addrspace(1)* %{pfx}_wp{wi}, align 4"]
                    for g in range(2):
                        for j in range(4):
                            sh, eid = (g * 4 + j) * 4, wi * 8 + g * 4 + j
                            ul += ([f"  %{pfx}_n{eid} = and i32 %{pfx}_w{wi}, 15"] if sh == 0 else [f"  %{pfx}_s{eid} = lshr i32 %{pfx}_w{wi}, {sh}", f"  %{pfx}_n{eid} = and i32 %{pfx}_s{eid}, 15"])
                            ul += [f"  %{pfx}_z{eid} = zext i32 %{pfx}_n{eid} to i64", f"  %{pfx}_lp{eid} = getelementptr inbounds [16 x i8], [16 x i8] addrspace(3)* {sm_lut}, i64 0, i64 %{pfx}_z{eid}", f"  %{pfx}_t{eid} = load i8, i8 addrspace(3)* %{pfx}_lp{eid}, align 1"]
                        b0, vg = wi * 8 + g * 4, wi * 2 + g
                        ul += [
                            f"  %{pfx}_v{vg}a = insertelement <4 x i8> undef, i8 %{pfx}_t{b0}, i32 0",
                            f"  %{pfx}_v{vg}b = insertelement <4 x i8> %{pfx}_v{vg}a, i8 %{pfx}_t{b0+1}, i32 1",
                            f"  %{pfx}_v{vg}c = insertelement <4 x i8> %{pfx}_v{vg}b, i8 %{pfx}_t{b0+2}, i32 2",
                            f"  %{pfx}_v{vg} = insertelement <4 x i8> %{pfx}_v{vg}c, i8 %{pfx}_t{b0+3}, i32 3",
                            *_store_v4_i8(buf_ptr, vg, f"%{pfx}_v{vg}", pfx),
                        ]
            elif bulk_kind == "lut2_i8":
                wpt = ep_t // 16
                ul += [
                    f"  %{pfx}_kbb = lshr i64 {kb_var}, 2",
                    f"  %{pfx}_boff = add nuw i64 %u_bbase, %{pfx}_kbb",
                    f"  %{pfx}_bp8 = getelementptr inbounds i8, i8 addrspace(1)* %W_data, i64 %{pfx}_boff",
                    f"  %{pfx}_bp32 = bitcast i8 addrspace(1)* %{pfx}_bp8 to i32 addrspace(1)*",
                ]
                for wi in range(wpt):
                    ul += [f"  %{pfx}_wp{wi} = getelementptr inbounds i32, i32 addrspace(1)* %{pfx}_bp32, i64 {wi}", f"  %{pfx}_w{wi} = load i32, i32 addrspace(1)* %{pfx}_wp{wi}, align 4"]
                    for g in range(4):
                        for j in range(4):
                            sh, eid = (g * 4 + j) * 2, wi * 16 + g * 4 + j
                            ul += ([f"  %{pfx}_n{eid} = and i32 %{pfx}_w{wi}, 3"] if sh == 0 else [f"  %{pfx}_s{eid} = lshr i32 %{pfx}_w{wi}, {sh}", f"  %{pfx}_n{eid} = and i32 %{pfx}_s{eid}, 3"])
                            ul += [f"  %{pfx}_z{eid} = zext i32 %{pfx}_n{eid} to i64", f"  %{pfx}_lp{eid} = getelementptr inbounds [4 x i8], [4 x i8] addrspace(3)* {sm_lut}, i64 0, i64 %{pfx}_z{eid}", f"  %{pfx}_t{eid} = load i8, i8 addrspace(3)* %{pfx}_lp{eid}, align 1"]
                        b0, vg = wi * 16 + g * 4, wi * 4 + g
                        ul += [
                            f"  %{pfx}_v{vg}a = insertelement <4 x i8> undef, i8 %{pfx}_t{b0}, i32 0",
                            f"  %{pfx}_v{vg}b = insertelement <4 x i8> %{pfx}_v{vg}a, i8 %{pfx}_t{b0+1}, i32 1",
                            f"  %{pfx}_v{vg}c = insertelement <4 x i8> %{pfx}_v{vg}b, i8 %{pfx}_t{b0+2}, i32 2",
                            f"  %{pfx}_v{vg} = insertelement <4 x i8> %{pfx}_v{vg}c, i8 %{pfx}_t{b0+3}, i32 3",
                            *_store_v4_i8(buf_ptr, vg, f"%{pfx}_v{vg}", pfx),
                        ]
            elif bulk_kind == "nvfp4":
                nsb = ep_t // 16  # 2 or 4 block-16 sub-blocks per thread
                ul += [
                    f"  %{pfx}_kbb = lshr i64 {kb_var}, 1",
                    f"  %{pfx}_boff = add nuw i64 %u_bbase, %{pfx}_kbb",
                    f"  %{pfx}_bp8 = getelementptr inbounds i8, i8 addrspace(1)* %W_data, i64 %{pfx}_boff",
                    f"  %{pfx}_bp32 = bitcast i8 addrspace(1)* %{pfx}_bp8 to i32 addrspace(1)*",
                    f"  %{pfx}_kbs = lshr i64 {kb_var}, 4",
                    f"  %{pfx}_soff = add nuw i64 %u_sbase, %{pfx}_kbs",
                    f"  %{pfx}_invp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_invsw}, i64 0, i64 %u_r64",
                    f"  %{pfx}_invr = load float, float addrspace(3)* %{pfx}_invp, align 4",
                ]
                for sb in range(nsb):
                    ul += [
                        f"  %{pfx}_so{sb} = add nuw i64 %{pfx}_soff, {sb}",
                        f"  %{pfx}_sp{sb} = getelementptr inbounds i8, i8 addrspace(1)* %W_scale, i64 %{pfx}_so{sb}",
                        f"  %{pfx}_sb{sb} = load i8, i8 addrspace(1)* %{pfx}_sp{sb}, align 1",
                        f"  %{pfx}_su{sb} = zext i8 %{pfx}_sb{sb} to i32",
                        f"  %{pfx}_se{sb} = lshr i32 %{pfx}_su{sb}, 3",
                        f"  %{pfx}_sea{sb} = and i32 %{pfx}_se{sb}, 15",
                        f"  %{pfx}_sm{sb} = and i32 %{pfx}_su{sb}, 7",
                        f"  %{pfx}_sz{sb} = icmp eq i32 %{pfx}_sea{sb}, 0",
                        f"  %{pfx}_smf{sb} = sitofp i32 %{pfx}_sm{sb} to float",
                        f"  %{pfx}_ssub{sb} = fmul fast float %{pfx}_smf{sb}, {_f32_llvm_hex(2.0**-9)}",
                        f"  %{pfx}_sep{sb} = add nuw i32 %{pfx}_sea{sb}, 120",
                        f"  %{pfx}_ses{sb} = shl i32 %{pfx}_sep{sb}, 23",
                        f"  %{pfx}_sms{sb} = shl i32 %{pfx}_sm{sb}, 20",
                        f"  %{pfx}_sfb{sb} = or i32 %{pfx}_ses{sb}, %{pfx}_sms{sb}",
                        f"  %{pfx}_snrm{sb} = bitcast i32 %{pfx}_sfb{sb} to float",
                        f"  %{pfx}_sf{sb} = select i1 %{pfx}_sz{sb}, float %{pfx}_ssub{sb}, float %{pfx}_snrm{sb}",
                        f"  %{pfx}_rb{sb} = fmul fast float %{pfx}_sf{sb}, %{pfx}_invr",
                        f"  %{pfx}_rbr{sb} = call fast float @air.fast_rint.f32(float %{pfx}_rb{sb}) #11",
                        f"  %{pfx}_qb{sb} = fptosi float %{pfx}_rbr{sb} to i32",
                    ]
                    for wj in range(2):
                        wi = sb * 2 + wj
                        ul += [f"  %{pfx}_wp{wi} = getelementptr inbounds i32, i32 addrspace(1)* %{pfx}_bp32, i64 {wi}", f"  %{pfx}_w{wi} = load i32, i32 addrspace(1)* %{pfx}_wp{wi}, align 4"]
                        for g in range(2):
                            for j in range(4):
                                sh, eid = (g * 4 + j) * 4, wi * 8 + g * 4 + j
                                ul += ([f"  %{pfx}_n{eid} = and i32 %{pfx}_w{wi}, 15"] if sh == 0 else [f"  %{pfx}_s{eid} = lshr i32 %{pfx}_w{wi}, {sh}", f"  %{pfx}_n{eid} = and i32 %{pfx}_s{eid}, 15"])
                                ul += [
                                    f"  %{pfx}_z{eid} = zext i32 %{pfx}_n{eid} to i64",
                                    f"  %{pfx}_lp{eid} = getelementptr inbounds [16 x i32], [16 x i32] addrspace(3)* {sm_lut}, i64 0, i64 %{pfx}_z{eid}",
                                    f"  %{pfx}_ev{eid} = load i32, i32 addrspace(3)* %{pfx}_lp{eid}, align 4",
                                    f"  %{pfx}_pr{eid} = mul nsw i32 %{pfx}_ev{eid}, %{pfx}_qb{sb}",
                                    f"  %{pfx}_pa{eid} = add nsw i32 %{pfx}_pr{eid}, 128",
                                    f"  %{pfx}_sh{eid} = ashr i32 %{pfx}_pa{eid}, 8",
                                    f"  %{pfx}_t{eid} = trunc i32 %{pfx}_sh{eid} to i8",
                                ]
                            b0, vg = wi * 8 + g * 4, wi * 2 + g
                            ul += [
                                f"  %{pfx}_v{vg}a = insertelement <4 x i8> undef, i8 %{pfx}_t{b0}, i32 0",
                                f"  %{pfx}_v{vg}b = insertelement <4 x i8> %{pfx}_v{vg}a, i8 %{pfx}_t{b0+1}, i32 1",
                                f"  %{pfx}_v{vg}c = insertelement <4 x i8> %{pfx}_v{vg}b, i8 %{pfx}_t{b0+2}, i32 2",
                                f"  %{pfx}_v{vg} = insertelement <4 x i8> %{pfx}_v{vg}c, i8 %{pfx}_t{b0+3}, i32 3",
                                *_store_v4_i8(buf_ptr, vg, f"%{pfx}_v{vg}", pfx),
                            ]
            ul += [f"  br label %{pfx}_done", f"{pfx}_zero:"]
            for vg in range(ep_t // 4):
                ul += _store_v4_i8(buf_ptr, vg, "zeroinitializer", pfx, tag="z")
            return "\n".join(ul + [f"  br label %{pfx}_done", f"{pfx}_done:"])

        # Build bulk INT8@INT8 stratum IR
        if bulk_kind == "int8":
            lo_bk, lo_rel, lo_mode = _BK_FULL, 0, 0
            tb1_al = ""
            bulk_ir = (
                f"  %alo_r0 = mul nuw i64 %row0_64, {K}\n  %alo_off = add nuw i64 %alo_r0, {k_hi}\n"
                "  %alo_p = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %alo_off\n"
                f"  store i32 {k_lo}, i32* %eA0, align 4\n  store i32 %em, i32* %eA1, align 4\n"
                f"  store i32 1, i32* %sA0, align 4\n  store i32 {K}, i32* %sA1, align 4\n"
                f"{_ct_tensor_init('global', '%tA', '%alo_p', '%eA_p', '%sA_p', tc_i8)}\n"
                f"  %blo_off = mul nuw i64 %col0_64, {k_lo}\n"
                "  %blo_p = getelementptr inbounds i8, i8 addrspace(1)* %W_data, i64 %blo_off\n"
                f"  store i32 {k_lo}, i32* %eB0, align 4\n  store i32 %en, i32* %eB1, align 4\n"
                f"  store i32 1, i32* %sB0, align 4\n  store i32 {k_lo}, i32* %sB1, align 4\n"
                f"{_ct_tensor_init('global', '%tB', '%blo_p', '%eB_p', '%sB_p', tc_i8)}\n"
                f"{_ct_init(BM, BN, lo_bk, '%clo_raw', dt_i8, dt_i8, dt_i32, '%nt', 0, 1, lo_rel, lo_mode)}\n"
                f"{_ct_desc_copy('%d_lo', desc_lo, 'dlo')}\n"
                f"{_ct_ptr('%clo_base', BM, BN, lo_bk, '%clo_raw', -1, dt_i8, dt_i8, dt_i32, 0, 1, lo_rel, lo_mode)}\n"
                f"{_ct_run(dv_i8_run, '%d_lo', '%tA_raw', '%tB_raw', '%clo_base', '%nt')}\n"
                f"{_ct_num('%num_el', BM, BN, lo_bk, '%clo_raw', dt_i8, dt_i8, '%nt', 0, 1, lo_rel, lo_mode)}\n"
                "  br label %bulk_done\nbulk_done:"
            )
        else:
            lo_bk, lo_rel, lo_mode = eff_bk, 1, 1
            tb1_al = "  %tB1_raw = alloca i8, i64 %tsz, align 8\n"
            row_bytes_map = {"int4": k_lo // 2, "int6": (k_lo * 3) // 4, "lut4_i8": k_lo // 2, "lut2_i8": k_lo // 4, "nvfp4": k_lo // 2}
            ch_bytes_map = {"int4": ep_t // 2, "int6": (ep_t * 3) // 4, "lut4_i8": ep_t // 2, "lut2_i8": ep_t // 4, "nvfp4": ep_t // 2}
            u_setup = [
                f"  %u_r = lshr i32 %tid, {cpr_sh}", "  %u_rok = icmp ult i32 %u_r, %en",
                "  %u_r64 = zext i32 %u_r to i64", f"  %u_dst_r = shl nuw i64 %u_r64, {bk_sh}",
                f"  %u_ch = and i32 %tid, {cpr - 1}" if cpr > 1 else "  %u_ch = add nuw i32 0, 0",
                "  %u_ch64 = zext i32 %u_ch to i64",
                f"  %u_src_co = mul nuw i64 %u_ch64, {ch_bytes_map[bulk_kind]}",
                f"  %u_dst_co = mul nuw i64 %u_ch64, {ep_t}",
                "  %u_dst_base = add nuw i64 %u_dst_r, %u_dst_co",
                "  %u_gn = add nuw i64 %col0_64, %u_r64",
                f"  %u_brow = mul nuw i64 %u_gn, {row_bytes_map[bulk_kind]}",
                "  %u_bbase = add nuw i64 %u_brow, %u_src_co",
            ]
            if bulk_kind == "nvfp4":
                u_setup += [
                    f"  %u_srow = mul nuw i64 %u_gn, {k_lo // 16}",
                    f"  %u_sco = mul nuw i64 %u_ch64, {ep_t // 16}",
                    "  %u_sbase = add nuw i64 %u_srow, %u_sco",
                ]
            smb_init = (
                f"  %smc_alias_b = getelementptr inbounds [{BM * BN} x float], [{BM * BN} x float] addrspace(3)* {sm_c}, i64 0, i64 0\n"
                "  %smb0_base = bitcast float addrspace(3)* %smc_alias_b to i8 addrspace(3)*\n"
                f"  %smb1_base = getelementptr inbounds i8, i8 addrspace(3)* %smb0_base, i64 {BN * eff_bk}"
                if k_hi > 0 else
                f"  %smb0_base = getelementptr inbounds [{2 * BN * eff_bk} x i8], [{2 * BN * eff_bk} x i8] addrspace(3)* {sm_c}, i64 0, i64 0\n"
                f"  %smb1_base = getelementptr inbounds i8, i8 addrspace(3)* %smb0_base, i64 {BN * eff_bk}"
            )
            if (k_lo // eff_bk) == 1:
                kloop = (
                    f"{_unpack_stage('0', '%smb0_base', 'u0')}\n  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                    "  %alo_p0 = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %alo_row_off\n"
                    f"{_ct_tensor_init('global', '%tA', '%alo_p0', '%eA_p', '%sA_p', tc_i8)}\n"
                    f"{_ct_run(tg_run, '%d_lo', '%tA_raw', '%tB_raw', '%clo_base', '%nt')}\n  br label %bulk_done"
                )
            else:
                kloop = (
                    f"{_unpack_stage('0', '%smb0_base', 'up')}\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  br label %lo_kloop\n"
                    f"lo_kloop:\n  %kb = phi i32 [ 0, %up_done ], [ %kb_n, %lo_klatch ]\n  %kb_64 = zext i32 %kb to i64\n"
                    f"  %kb_step = lshr i32 %kb, {bk_sh}\n  %par = and i32 %kb_step, 1\n  %is_p0 = icmp eq i32 %par, 0\n"
                    "  %alo_off = add nuw i64 %alo_row_off, %kb_64\n  %alo_p = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %alo_off\n"
                    f"{_ct_tensor_init('global', '%tA', '%alo_p', '%eA_p', '%sA_p', tc_i8)}\n"
                    f"  %kb_n = add nuw i32 %kb, {eff_bk}\n  %kb_n64 = zext i32 %kb_n to i64\n  %has_nx = icmp ult i32 %kb_n, {k_lo}\n"
                    "  br i1 %is_p0, label %mma_b0, label %mma_b1\n"
                    f"mma_b0:\n{_ct_run(tg_run, '%d_lo', '%tA_raw', '%tB_raw', '%clo_base', '%nt')}\n  br i1 %has_nx, label %upk_b1, label %bulk_done\n"
                    f"upk_b1:\n{_unpack_stage('%kb_n64', '%smb1_base', 'u1')}\n  br label %lo_klatch\n"
                    f"mma_b1:\n{_ct_run(tg_run, '%d_lo', '%tA_raw', '%tB1_raw', '%clo_base', '%nt')}\n  br i1 %has_nx, label %upk_b0, label %bulk_done\n"
                    f"upk_b0:\n{_unpack_stage('%kb_n64', '%smb0_base', 'u0')}\n  br label %lo_klatch\n"
                    "lo_klatch:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  br label %lo_kloop"
                )
            bulk_ir = (
                f"{_ct_init(BM, BN, eff_bk, '%clo_raw', dt_i8, dt_i8, dt_i32, '%nt', 0, 1, 1, 1)}\n"
                f"{_ct_desc_copy('%d_lo', desc_lo, 'dlo')}\n"
                f"{_ct_ptr('%clo_base', BM, BN, eff_bk, '%clo_raw', -1, dt_i8, dt_i8, dt_i32, 0, 1, 1, 1)}\n"
                f"{_ct_num('%num_el', BM, BN, eff_bk, '%clo_raw', dt_i8, dt_i8, '%nt', 0, 1, 1, 1)}\n  br label %z_lo_hdr\n"
                f"{_emit_coop_zero_loop('z_lo_hdr', 'z_lo_body', '%lo_pre', 'lo_body_start', BM, BN, eff_bk, '%clo_raw', dt_i8, dt_i8, dt_i32)}\n"
                f"lo_body_start:\n  %alo_r0 = mul nuw i64 %row0_64, {K}\n  %alo_row_off = add nuw i64 %alo_r0, {k_hi}\n"
                f"  store i32 {eff_bk}, i32* %eA0, align 4\n  store i32 %em, i32* %eA1, align 4\n"
                f"  store i32 1, i32* %sA0, align 4\n  store i32 {K}, i32* %sA1, align 4\n"
                f"{smb_init}\n"
                f"  store i32 {eff_bk}, i32* %eB0, align 4\n  store i32 %en, i32* %eB1, align 4\n"
                f"  store i32 1, i32* %sB0, align 4\n  store i32 {eff_bk}, i32* %sB1, align 4\n"
                f"{_ct_tensor_init('local', '%tB', '%smb0_base', '%eB_p', '%sB_p', tc_i8)}\n"
                "  %tB1 = bitcast i8* %tB1_raw to %struct._tensor_t*\n"
                f"{_ct_tensor_init('local', '%tB1', '%smb1_base', '%eB_p', '%sB_p', tc_i8)}\n"
                f"{chr(10).join(u_setup)}\n{kloop}\nbulk_done:"
            )

        if k_hi > 0:
            hi_decls = (
                f'{desc_hi} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BM}, i32 {BN}, i32 {_BK_FULL}, i8 0, i8 1, i8 0, i32 0 }}\n'
                f"{_ct_sz_fn(sz_hi, BM, BN, _BK_FULL, 0, 1, 0, 0, dt_bf16, dt_bf16, dt_f32, sg_sh)}\n"
            )
            hi_allocas = (
                '  %d_hi = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4\n'
                f"  %tC_raw = alloca i8, i64 %tsz, align 8\n  %hsz = tail call i64 {sz_hi}() #9\n  %chi_raw = alloca i8, i64 %hsz, align 4\n"
                + _emit_strided_allocas("C") + "\n"
            )
            hi_ir = (
                "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                f"  %ahi_off = mul nuw i64 %row0_64, {K}\n"
                "  %ahi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %A_hi, i64 %ahi_off\n"
                "  %ahi_i8 = bitcast bfloat addrspace(1)* %ahi_p to i8 addrspace(1)*\n"
                f"  store i32 {k_hi}, i32* %eA0, align 4\n  store i32 %em, i32* %eA1, align 4\n"
                f"  store i32 1, i32* %sA0, align 4\n  store i32 {K}, i32* %sA1, align 4\n"
                f"{_ct_tensor_init('global', '%tA', '%ahi_i8', '%eA_p', '%sA_p', tc_bf16)}\n"
                f"  %bhi_off = mul nuw i64 %col0_64, {k_hi}\n"
                "  %bhi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %W_hi, i64 %bhi_off\n"
                "  %bhi_i8 = bitcast bfloat addrspace(1)* %bhi_p to i8 addrspace(1)*\n"
                f"  store i32 {k_hi}, i32* %eB0, align 4\n  store i32 %en, i32* %eB1, align 4\n"
                f"  store i32 1, i32* %sB0, align 4\n  store i32 {k_hi}, i32* %sB1, align 4\n"
                f"{_ct_tensor_init('global', '%tB', '%bhi_i8', '%eB_p', '%sB_p', tc_bf16)}\n"
                f"{_ct_init(BM, BN, _BK_FULL, '%chi_raw', dt_bf16, dt_bf16, dt_f32, '%nt')}\n"
                f"{_ct_desc_copy('%d_hi', desc_hi, 'dhi')}\n"
                f"{_ct_ptr('%chi_base', BM, BN, _BK_FULL, '%chi_raw', -1, dt_bf16, dt_bf16, dt_f32)}\n"
                f"{_ct_run(_NAX_OP_RUN[('bf16', 'bf16')], '%d_hi', '%tA_raw', '%tB_raw', '%chi_base', '%nt')}\n"
                f"  %smc_base = getelementptr inbounds [{BM * BN} x float], [{BM * BN} x float] addrspace(3)* {sm_c}, i64 0, i64 0\n"
                "  %smc_i8 = bitcast float addrspace(3)* %smc_base to i8 addrspace(3)*\n"
                f"{_emit_strided_tensor_2d('C', '%smc_i8', BN, BM, 1, BN, tc_f32, space='local')}\n"
                f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_tg_f32({_ct_desc(BM, BN, _BK_FULL)}, i8* noundef nonnull %chi_raw, i8* noundef nonnull %tC_raw, i32 noundef 2, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12\n"
                "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            )
            hi_add = (
                f"  %sm_row = shl nuw i64 %lr64, {bn_sh}\n  %sm_idx = or i64 %sm_row, %lc64\n"
                f"  %sm_p = getelementptr inbounds [{BM * BN} x float], [{BM * BN} x float] addrspace(3)* {sm_c}, i64 0, i64 %sm_idx\n"
                "  %hi_v = load float, float addrspace(3)* %sm_p, align 4\n  %sum_f = fadd fast float %hi_v, %lo_sc\n"
            )
        else:
            hi_decls, hi_allocas, hi_ir = "", "", "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            hi_add = "  %sum_f = fadd fast float %lo_sc, 0.000000e+00\n"

        tO_init = (
            f"  %o_row = mul nuw i64 %row0_64, {N}\n  %o_off = add nuw i64 %o_row, %col0_64\n"
            "  %o_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %o_off\n"
            "  %o_i8 = bitcast bfloat addrspace(1)* %o_ptr to i8 addrspace(1)*\n"
            f"{_emit_strided_tensor_2d('O', '%o_i8', '%en', '%em', 1, N, tc_bf16)}\n"
        )
        ir = f"""
{hi_decls}{desc_lo} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BM}, i32 {BN}, i32 {lo_bk}, i8 0, i8 1, i8 {lo_rel}, i32 {lo_mode} }}
{chr(10).join(sm_decls)}
{_ct_sz_fn(sz_lo, BM, BN, lo_bk, 0, 1, lo_rel, lo_mode, dt_i8, dt_i8, dt_i32, sg_sh)}
{_ct_sz_fn(sz_d, BM, BN, lo_bk, 0, 1, lo_rel, lo_mode, dt_i8, dt_i8, dt_bf16, sg_sh)}
define void @{name}({', '.join(sig_parts)}) local_unnamed_addr #0 {{
entry:
  %coord = alloca [2 x i32], align 4
{_emit_strided_allocas('A', 'B', 'O')}
  %d_lo = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %tsz = tail call i64 @mesh_tensor_size() #9
  %tA_raw = alloca i8, i64 %tsz, align 8
  %tB_raw = alloca i8, i64 %tsz, align 8
{tb1_al}  %tO_raw = alloca i8, i64 %tsz, align 8
  %lsz = tail call i64 {sz_lo}() #9
  %clo_raw = alloca i8, i64 %lsz, align 4
  %dsz = tail call i64 {sz_d}() #9
  %d_raw = alloca i8, i64 %dsz, align 2
{hi_allocas}  %gx = extractelement <2 x i32> %group, i64 0
  %gy = extractelement <2 x i32> %group, i64 1
  %row0 = shl nuw i32 %gx, {bm_sh}
  %col0 = shl nuw i32 %gy, {bn_sh}
  %row0_64 = zext i32 %row0 to i64
  %col0_64 = zext i32 %col0 to i64
{_emit_clamp_ext(M, N, BM, BN, m_var='%em', n_var='%en', lt_m='%lt_m', lt_n='%lt_n')}  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sgsz, {sg_sh}
{_emit_tensor_meta_setup('A', None, None)}
{_emit_tensor_meta_setup('B', None, None)}
{_emit_tg_scale_load_ir(BM, BN, '%em', '%en', '%sA', '%sW', sm_sa, sm_sw, pfx_a='sa', pfx_b='sw', next_lbl='sc_bar')}
  call void @air.wg.barrier(i32 2, i32 1) #15
{chr(10).join(extra_init)}
  br label %lo_pre
lo_pre:
{bulk_ir}
{hi_ir}{_ct_init(BM, BN, lo_bk, '%d_raw', dt_i8, dt_i8, dt_bf16, '%nt', 0, 1, lo_rel, lo_mode)}
{_emit_coord_ptrs()}
  br label %epi_hdr
epi_hdr:
  %i = phi i16 [ 0, %bulk_done ], [ %i_n, %epi_latch ]
  %done = icmp eq i16 %i, %num_el
  br i1 %done, label %do_store, label %epi_body
epi_body:
{_ct_valid('%ok', BM, BN, lo_bk, '%clo_raw', '%i', dt_i8, dt_i8, dt_i32, '%nt', 0, 1, lo_rel, lo_mode)}
  br i1 %ok, label %epi_val, label %epi_latch
epi_val:
{_ct_coord(BM, BN, lo_bk, '%clo_raw', '%i', '%coord_i8', dt_i32, '%nt', dt_i8, dt_i8, dt_i32, 0, 1, lo_rel, lo_mode)}
  %lc = load i32, i32* %coord_0, align 4
  %lr = load i32, i32* %coord_1, align 4
  %lr64 = zext i32 %lr to i64
  %lc64 = zext i32 %lc to i64
{_ct_ptr('%cp', BM, BN, lo_bk, '%clo_raw', '%i', dt_i8, dt_i8, dt_i32, 0, 1, lo_rel, lo_mode)}
  %cp_i = bitcast i8* %cp to i32*
  %ci = load i32, i32* %cp_i, align 4
  %cf_lo = call fast float @air.convert.f.f32.s.i32(i32 %ci) #11
  %sap = getelementptr inbounds [{BM} x float], [{BM} x float] addrspace(3)* {sm_sa}, i64 0, i64 %lr64
  %swp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_sw}, i64 0, i64 %lc64
  %sav = load float, float addrspace(3)* %sap, align 4
  %swv = load float, float addrspace(3)* %swp, align 4
  %sab = fmul fast float %sav, %swv
  %lo_sc = fmul fast float %cf_lo, %sab
{hi_add}{sc_epi}  %out_bf = fptrunc float %fin_f to bfloat
{_ct_ptr('%dp', BM, BN, lo_bk, '%d_raw', '%i', dt_i8, dt_i8, dt_bf16, 0, 1, lo_rel, lo_mode)}
  %dp_b = bitcast i8* %dp to bfloat*
  store bfloat %out_bf, bfloat* %dp_b, align 2
  br label %epi_latch
epi_latch:
  %i_n = add nuw i16 %i, 1
  br label %epi_hdr, !llvm.loop !99
do_store:
{tO_init}  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_b16({_ct_desc(BM, BN, lo_bk, 0, 1, lo_rel, lo_mode)}, i8* noundef nonnull %d_raw, i8* noundef nonnull %tO_raw, i32 noundef 2, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_bf16}, i32 noundef %nt) #12
  ret void
}}
"""
        return self._register(AirKernelSpec(name, "air_dyn", max_wg, dyn_args=dyn_args), ir)

    def emit_nax_ks4_32x32_gemm(
        self, name: str, K: int, N: int, atom_a: str, atom_b: str, *,
        accum_out: bool = False, M_exact: Optional[int] = None,
        has_softcap: bool = False, pub_mode: bool = False, epilogue_spec: Any = None,
        plan: Any = None, sram_budget_bytes: Optional[int] = None,
    ) -> AirKernelSpec:
        is_bf16, b_is_i4 = (atom_a == "bf16" and atom_b == "bf16"), (atom_a == "i8" and atom_b == "i4")
        if (atom_a, atom_b) not in _NAX_OP_RUN:
            raise ValueError(f"Unsupported NAX KS4 atom pair: ({atom_a!r}, {atom_b!r})")
        if b_is_i4 and self.cap.abi_version < 2:
            raise ValueError(f"NAX KS4 i8@i4 requires TensorOps ABI v2, got abi_version={self.cap.abi_version}")
        if plan is not None and (int(plan.bm) != 32 or int(plan.bn) != 32 or int(plan.num_subgroups) != 4 or int(plan.split_factor) != 4):
            raise ValueError(
                f"emit_nax_ks4_32x32_gemm requires plan (32,32,nsg=4,split=4), got ({plan.bm},{plan.bn},nsg={plan.num_subgroups},split={plan.split_factor})"
            )
        if sram_budget_bytes is not None:
            req_sram = 4096 * 4 + (0 if is_bf16 else 64 * 4)
            if req_sram > int(sram_budget_bytes):
                raise ValueError(f"emit_nax_ks4_32x32_gemm required TG SRAM ({req_sram} B) exceeds sram_budget_bytes={sram_budget_bytes}")
        pub_dyn_args = _pub_gemm_dyn_args(is_bf16, has_softcap) if pub_mode else ()
        kind = "air_dyn" if pub_mode else (("gemm_bf16_ks4_sc" if has_softcap else "gemm_bf16_ks4") if is_bf16 else ("gemm_i8_sc" if has_softcap else "gemm_i8"))
        if name in self._seen:
            return AirKernelSpec(name, kind, 128, dyn_args=pub_dyn_args)
        pred = M_exact is not None and ((M_exact % 32) != 0 or (N % 32) != 0)
        if (not is_bf16) and (K < 256 or K % 64 != 0 or (not pred and N % 32 != 0)):
            raise ValueError(f"i8_ks4_32x32 requires K>=256, K%64==0, N%32==0 (unless pred), got K={K}, N={N}")

        k_len_val, k_split_ir = _emit_k_split4_ir(K)
        w_row_elems = (K // 2) if b_is_i4 else K
        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_a, dt_b, dt_i32, dt_acc = dc[atom_a], dc[atom_b], dc["i32"], dc["f32" if is_bf16 else "i32"]
        acc_ty, tc_a, tc_b, op_run = ("float" if is_bf16 else "i32"), tdc[atom_a], tdc[atom_b], _NAX_OP_RUN[(atom_a, atom_b)]
        desc_g, sz_c, sm_red, sm_sx, sm_sw = f"@{name}_desc", f"@{name}_szc", f"@{name}_red", f"@{name}_sx", f"@{name}_sw"
        sc_arg = ', float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %SC' if has_softcap else ""
        sc_load = "  %sc_val = load float, float addrspace(2)* %SC, align 4\n" if has_softcap else ""
        ext_m, ext_n = ("%s_rows", "%s_cols") if pred else ("32", "32")
        clamp_ext = _emit_clamp_ext(int(M_exact), N, 32, 32) if (pred and M_exact is not None) else ""

        if pred:
            epi_lines = [f"  %row_ok = icmp ult i32 %rg, {M_exact}", "  br i1 %row_ok, label %epi_row, label %epi_done", "epi_row:"]
            for j in range(8):
                p = f"e{j}"
                epi_lines += [
                    f"  %{p}_lc = add nuw i32 %col_base, {j}", f"  %{p}_cg = add nuw i32 %col0, %{p}_lc",
                    f"  %{p}_cok = icmp ult i32 %{p}_cg, {N}", f"  br i1 %{p}_cok, label %{p}_do, label %{p}_nx", f"{p}_do:",
                    f"  %{p}_idx = or i32 %r_sh5, %{p}_lc", f"  %{p}_i0 = zext i32 %{p}_idx to i64",
                    f"  %{p}_i1 = add nuw i64 %{p}_i0, 1024", f"  %{p}_i2 = add nuw i64 %{p}_i0, 2048", f"  %{p}_i3 = add nuw i64 %{p}_i0, 3072",
                ] + [f"  %{p}_p{q} = getelementptr inbounds [4096 x {acc_ty}], [4096 x {acc_ty}] addrspace(3)* {sm_red}, i64 0, i64 %{p}_i{q}\n  %{p}_v{q} = load {acc_ty}, {acc_ty} addrspace(3)* %{p}_p{q}, align 4" for q in range(4)] + [f"  %{p}_lc64 = zext i32 %{p}_lc to i64"]
                if is_bf16:
                    epi_lines += [f"  %{p}_s01 = fadd fast float %{p}_v0, %{p}_v1", f"  %{p}_s23 = fadd fast float %{p}_v2, %{p}_v3", f"  %{p}_val = fadd fast float %{p}_s01, %{p}_s23"]
                else:
                    epi_lines += [f"  %{p}_s01 = add i32 %{p}_v0, %{p}_v1", f"  %{p}_s23 = add i32 %{p}_v2, %{p}_v3", f"  %{p}_tot = add i32 %{p}_s01, %{p}_s23", f"  %{p}_f = call fast float @air.convert.f.f32.s.i32(i32 %{p}_tot) #11", f"  %{p}_swp = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sw}, i64 0, i64 %{p}_lc64", f"  %{p}_sw = load float, float addrspace(3)* %{p}_swp, align 4", f"  %{p}_m0 = fmul fast float %{p}_f, %sx_s", f"  %{p}_val = fmul fast float %{p}_m0, %{p}_sw"]
                epi_lines += [f"  %{p}_yoff = add nuw i64 %y_rbase, %{p}_lc64", f"  %{p}_yp = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %{p}_yoff"]
                epi_lines += ([f"  %{p}_ob = load bfloat, bfloat addrspace(1)* %{p}_yp, align 2", f"  %{p}_of = fpext bfloat %{p}_ob to float", f"  %{p}_pre = fadd fast float %{p}_of, %{p}_val"] if accum_out else [f"  %{p}_pre = fadd fast float %{p}_val, 0.000000e+00"])
                epi_lines.append(_emit_nax_epilogue_f32(f"%{p}_pre", has_softcap, epilogue_spec, p, f"%{p}_fin").rstrip())
                epi_lines.append(f"  %{p}_outb = fptrunc float %{p}_fin to bfloat")
                if pub_mode:
                    epi_lines += [f"  %{p}_outi = bitcast bfloat %{p}_outb to i16", f"  %{p}_ypi = bitcast bfloat addrspace(1)* %{p}_yp to i16 addrspace(1)*", f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %{p}_outi, i16 addrspace(1)* noundef align 2 %{p}_ypi) #9"]
                else:
                    epi_lines.append(f"  store bfloat %{p}_outb, bfloat addrspace(1)* %{p}_yp, align 2")
                epi_lines += [f"  br label %{p}_nx", f"{p}_nx:"]
            epi_ir = "\n".join(epi_lines + ["  br label %epi_done", "epi_done:"])
        else:
            chunks = []
            for ci, off in enumerate((0, 4)):
                p = f"c{ci}"
                ls = [f"  %{p}_col = add nuw i32 %col_base, {off}", f"  %{p}_e0 = or i32 %r_sh5, %{p}_col", f"  %{p}_e0_64 = zext i32 %{p}_e0 to i64", f"  %{p}_e1_64 = add nuw i64 %{p}_e0_64, 1024", f"  %{p}_e2_64 = add nuw i64 %{p}_e0_64, 2048", f"  %{p}_e3_64 = add nuw i64 %{p}_e0_64, 3072"]
                for q in range(4):
                    ls += [f"  %{p}_p{q} = getelementptr inbounds [4096 x {acc_ty}], [4096 x {acc_ty}] addrspace(3)* {sm_red}, i64 0, i64 %{p}_e{q}_64", f"  %{p}_vp{q} = bitcast {acc_ty} addrspace(3)* %{p}_p{q} to <4 x {acc_ty}> addrspace(3)*", f"  %{p}_v{q} = load <4 x {acc_ty}>, <4 x {acc_ty}> addrspace(3)* %{p}_vp{q}, align 16"]
                ls.append(f"  %{p}_col64 = zext i32 %{p}_col to i64")
                if is_bf16:
                    ls += [f"  %{p}_s01 = fadd fast <4 x float> %{p}_v0, %{p}_v1", f"  %{p}_s23 = fadd fast <4 x float> %{p}_v2, %{p}_v3", f"  %{p}_val = fadd fast <4 x float> %{p}_s01, %{p}_s23"]
                else:
                    ls += [f"  %{p}_s01 = add <4 x i32> %{p}_v0, %{p}_v1", f"  %{p}_s23 = add <4 x i32> %{p}_v2, %{p}_v3", f"  %{p}_tot = add <4 x i32> %{p}_s01, %{p}_s23", f"  %{p}_fv = tail call fast <4 x float> @air.convert.f.v4f32.s.v4i32(<4 x i32> %{p}_tot) #11", f"  %{p}_swp = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sw}, i64 0, i64 %{p}_col64", f"  %{p}_swvp = bitcast float addrspace(3)* %{p}_swp to <4 x float> addrspace(3)*", f"  %{p}_swv = load <4 x float>, <4 x float> addrspace(3)* %{p}_swvp, align 16", f"  %{p}_sc0 = fmul fast <4 x float> %{p}_fv, %sx_vec", f"  %{p}_val = fmul fast <4 x float> %{p}_sc0, %{p}_swv"]
                ls += [f"  %{p}_yoff = add nuw i64 %y_rbase, %{p}_col64", f"  %{p}_yp = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %{p}_yoff", f"  %{p}_yvp = bitcast bfloat addrspace(1)* %{p}_yp to <4 x bfloat> addrspace(1)*"]
                ls += ([f"  %{p}_oldb = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %{p}_yvp, align 8", f"  %{p}_oldf = fpext <4 x bfloat> %{p}_oldb to <4 x float>", f"  %{p}_pref = fadd fast <4 x float> %{p}_oldf, %{p}_val"] if accum_out else [f"  %{p}_pref = fadd fast <4 x float> %{p}_val, zeroinitializer"])
                if has_softcap or _epilogue_is_active(epilogue_spec):
                    for k4 in range(4):
                        ls.append(f"  %{p}_se{k4} = extractelement <4 x float> %{p}_pref, i64 {k4}")
                        ls.append(_emit_nax_epilogue_f32(f"%{p}_se{k4}", has_softcap, epilogue_spec, f"{p}_k{k4}", f"%{p}_sf{k4}").rstrip())
                    ls += [f"  %{p}_sv0 = insertelement <4 x float> undef, float %{p}_sf0, i64 0", f"  %{p}_sv1 = insertelement <4 x float> %{p}_sv0, float %{p}_sf1, i64 1", f"  %{p}_sv2 = insertelement <4 x float> %{p}_sv1, float %{p}_sf2, i64 2", f"  %{p}_finf = insertelement <4 x float> %{p}_sv2, float %{p}_sf3, i64 3"]
                else:
                    ls.append(f"  %{p}_finf = fadd fast <4 x float> %{p}_pref, zeroinitializer")
                ls.append(f"  %{p}_outb = fptrunc <4 x float> %{p}_finf to <4 x bfloat>")
                ls += ([f"  %{p}_out64 = bitcast <4 x bfloat> %{p}_outb to i64", f"  %{p}_yp64 = bitcast bfloat addrspace(1)* %{p}_yp to i64 addrspace(1)*", f"  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %{p}_out64, i64 addrspace(1)* noundef align 8 %{p}_yp64) #9"] if pub_mode else [f"  store <4 x bfloat> %{p}_outb, <4 x bfloat> addrspace(1)* %{p}_yvp, align 8"])
                chunks.append("\n".join(ls))
            epi_ir = "\n".join(chunks)

        pub_sig = ', i64 addrspace(1)* noundef %pub_ring, i32 addrspace(1)* noundef %pub_done, i32 addrspace(1)* noundef readonly %pub_cfg' if pub_mode else ""
        if is_bf16:
            sm_sc, ld_sc, mm_lbl, red_sx = "", "", "%entry", ""
            sig = f'bfloat addrspace(1)* noundef "air-buffer-no-alias" %X, bfloat addrspace(1)* noundef "air-buffer-no-alias" %W, bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y{sc_arg}{pub_sig}, i32 noundef %tid, <2 x i32> noundef %group'
            ptr_a = f"  %x_row = mul nuw i64 %row0_64, {K}\n  %x_off = add nuw i64 %x_row, %k_off\n  %x_ptr_t = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %x_off\n  %x_i8 = bitcast bfloat addrspace(1)* %x_ptr_t to i8 addrspace(1)*\n"
            ptr_b = f"  %w_row = mul nuw i64 %col0_64, {K}\n  %w_off = add nuw i64 %w_row, %k_off\n  %w_ptr_t = getelementptr inbounds bfloat, bfloat addrspace(1)* %W, i64 %w_off\n  %w_i8 = bitcast bfloat addrspace(1)* %w_ptr_t to i8 addrspace(1)*\n"
        else:
            sm_sc = f"{sm_sx} = internal addrspace(3) global [32 x float] undef, align 16\n{sm_sw} = internal addrspace(3) global [32 x float] undef, align 16\n"
            sig = f'i8 addrspace(1)* noundef "air-buffer-no-alias" %X, i8 addrspace(1)* noundef "air-buffer-no-alias" %W, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SX, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SW, bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y{sc_arg}{pub_sig}, i32 noundef %tid, <2 x i32> noundef %group'
            ld_sc, mm_lbl = _emit_tg_scale_load_ir(32, 32, ext_m, ext_n, "%SX", "%SW", sm_sx, sm_sw, lbl_sfx="_b"), "%do_mm"
            ptr_a = f"  %x_row = mul nuw i64 %row0_64, {K}\n  %x_off = add nuw i64 %x_row, %k_off\n  %x_i8 = getelementptr inbounds i8, i8 addrspace(1)* %X, i64 %x_off\n"
            ptr_b = f"  %wk_off = {'lshr i64 %k_off, 1' if b_is_i4 else 'add nuw i64 %k_off, 0'}\n  %w_row = mul nuw i64 %col0_64, {w_row_elems}\n  %w_off = add nuw i64 %w_row, %wk_off\n  %w_i8 = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %w_off\n"
            red_sx = f"  %r_loc64 = zext i32 %r_loc to i64\n  %sxp_r = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sx}, i64 0, i64 %r_loc64\n  %sx_s = load float, float addrspace(3)* %sxp_r, align 4\n  %sx_v0 = insertelement <4 x float> undef, float %sx_s, i64 0\n  %sx_vec = shufflevector <4 x float> %sx_v0, <4 x float> undef, <4 x i32> zeroinitializer\n"

        ir = f"""
{desc_g} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 32, i32 32, i32 {_BK_FULL}, i8 0, i8 1, i8 0, i32 0 }}
{sm_red} = internal addrspace(3) global [4096 x {acc_ty}] undef, align 16
{sm_sc}{_ct_sz_fn(sz_c, 32, 32, _BK_FULL, 0, 1, 0, 0, dt_a, dt_b, dt_acc)}
define void @{name}({sig}) local_unnamed_addr #0 {{
entry:
  %coord = alloca [2 x i32], align 4
{_emit_strided_allocas('A', 'B')}
  %desc = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %tsz = tail call i64 @mesh_tensor_size() #9
  %tA_raw = alloca i8, i64 %tsz, align 8
  %tB_raw = alloca i8, i64 %tsz, align 8
  %csz = tail call i64 {sz_c}() #9
  %c_raw = alloca i8, i64 %csz, align 4
{sc_load}  %gx = extractelement <2 x i32> %group, i64 0
  %row0 = shl i32 %gx, 5
  %gy = extractelement <2 x i32> %group, i64 1
  %col0 = shl i32 %gy, 5
  %sg = lshr i32 %tid, 5
{clamp_ext}{ld_sc}  %sg64 = zext i32 %sg to i64
{k_split_ir}  %row0_64 = zext i32 %row0 to i64
  %col0_64 = zext i32 %col0 to i64
{ptr_a}{_emit_strided_tensor_2d('A', '%x_i8', k_len_val, ext_m, 1, K, tc_a)}
{ptr_b}{_emit_strided_tensor_2d('B', '%w_i8', k_len_val, ext_n, 1, K, tc_b)}
  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
{_ct_init(32, 32, _BK_FULL, '%c_raw', dt_a, dt_b, dt_acc, '%sgsz')}
{_ct_desc_copy('%desc', desc_g, 'desc')}
{_ct_ptr('%c_base', 32, 32, _BK_FULL, '%c_raw', -1, dt_a, dt_b, dt_acc)}
{_ct_run(op_run, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%sgsz')}
  %sg_base = shl nuw i32 %sg, 10
{_emit_coord_ptrs()}
{_ct_num('%sc_nel', 32, 32, _BK_FULL, '%c_raw', dt_a, dt_b, '%sgsz')}
{_emit_ks4_scatter_loop(mm_lbl, 'reduce', sm_red, acc_ty, dt_a, dt_b, dt_acc, dt_i32)}
reduce:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %r_loc = lshr i32 %tid, 2
  %r_sh5 = shl nuw i32 %r_loc, 5
  %c_grp = and i32 %tid, 3
  %col_base = shl nuw i32 %c_grp, 3
{red_sx}  %rg = add nuw i32 %row0, %r_loc
  %rg64 = zext i32 %rg to i64
  %y_row = mul nuw i64 %rg64, {N}
  %y_rbase = add nuw i64 %y_row, %col0_64
{epi_ir}
{_emit_air_pub_epilogue_ir('%gx', pfx='ks4pub') if pub_mode else ''}  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, 128, dyn_args=pub_dyn_args), ir)

    def emit_streaming_softmax(
        self,
        name: str,
        sc: Any,
        *,
        num_splits: int = 1,
        bv_tile: Optional[int] = None,
        sram_budget_bytes: Optional[int] = None,
        plan: Any = None,
    ) -> AirKernelSpec:
        """FA4-scheduled pure-AIR streaming online-softmax (BF16 & INT8, causal/window/softcap/Split-KV)."""
        from .contract_ir import TensorAtom

        sched = sc.schedule
        if sched is None:
            raise ValueError(
                f"emit_streaming_softmax({name!r}) requires sc.schedule (solved StreamingSoftmaxSchedule); "
                "inline fallback solver select_streaming_softmax_schedule was removed"
            )
        if getattr(sc, "index_gather", None) is not None:
            raise ValueError(f"emit_streaming_softmax({name!r}) does not support index_gather; refusing to silently drop it")
        if bool(getattr(sc, "adjoint_scatter", False)):
            raise ValueError(f"emit_streaming_softmax({name!r}) does not support adjoint_scatter; refusing to silently drop it")

        q_dom = sc.q_domain or sched.q_domain
        k_dom = sc.k_domain or sched.k_domain
        v_dom = sc.v_domain or sched.v_domain
        if q_dom is not None:
            if len(q_dom.strata) != 1 or q_dom.primary_atom not in (TensorAtom.BF16, TensorAtom.INT8_SYM):
                raise ValueError(
                    f"emit_streaming_softmax({name!r}) unsupported q_domain={q_dom!r}; expected single-stratum BF16 or INT8_SYM"
                )
        is_i8, is_skv = (q_dom is not None and q_dom.primary_atom == TensorAtom.INT8_SYM), (int(num_splits) > 1)
        expected_k_atom = TensorAtom.INT8_SYM if is_i8 else TensorAtom.BF16
        if k_dom is not None:
            if len(k_dom.strata) != 1 or k_dom.primary_atom != expected_k_atom:
                raise ValueError(
                    f"emit_streaming_softmax({name!r}) unsupported k_domain={k_dom!r}; expected single-stratum {expected_k_atom!r}"
                )
        if v_dom is not None:
            if len(v_dom.strata) != 1 or v_dom.primary_atom != TensorAtom.BF16:
                raise ValueError(
                    f"emit_streaming_softmax({name!r}) unsupported v_domain={v_dom!r}; PV cooperative matmul requires single-stratum BF16"
                )
        p_quant_atom = getattr(sched, "p_quant_atom", TensorAtom.BF16)
        if p_quant_atom != TensorAtom.BF16:
            raise ValueError(
                f"emit_streaming_softmax({name!r}) unsupported p_quant_atom={p_quant_atom!r}; PV cooperative matmul requires BF16"
            )

        eff_plan = plan if plan is not None else getattr(getattr(sched, "tile_program", None), "selected_plan", None)
        sched_warps = int(getattr(sched, "num_warps", 4))
        plan_warps = int(getattr(eff_plan, "num_subgroups", 0)) if eff_plan is not None else 0
        if plan_warps > 0 and sched_warps > 0 and plan_warps != sched_warps:
            raise ValueError(
                f"emit_streaming_softmax({name!r}) subgroup count mismatch: plan.num_subgroups={plan_warps} vs sched.num_warps={sched_warps}"
            )
        num_warps = plan_warps if plan_warps > 0 else sched_warps
        if num_warps != 4:
            raise ValueError(
                f"emit_streaming_softmax({name!r}) requires num_warps/num_subgroups==4 for 4-SG NAX kernel, got {num_warps}"
            )
        eff_wg = num_warps * 32

        kind = (
            ("air_7b_qattn_skv_tid_u3" if is_skv else "air_6b_qattn_tid_u3")
            if is_i8
            else ("air_5b_skv_tid_u3" if is_skv else ("air_5b_lse_tid_u3" if sc.save_lse else "air_4b_tid_u3"))
        )
        if name in self._seen:
            return AirKernelSpec(name, kind, eff_wg)

        BQ, BKV = int(sched.bq), int(sched.bkv)
        Q_len, KV_len, D_k, D_v = int(sc.Q_len), int(sc.KV_len), int(sc.D_k), int(sc.D_v)
        if bv_tile is not None:
            BV = int(bv_tile)
        elif eff_plan is not None and int(getattr(eff_plan, "bn", 0)) in (32, 64, 128):
            BV = int(eff_plan.bn)
        else:
            BV = D_v if D_v in (32, 64, 128) else (128 if sched.full_dv_resident else 64)
        if BV not in (32, 64, 128):
            raise ValueError(f"emit_streaming_softmax requires BV in (32, 64, 128), got BV={BV}")
        bq_sh, bkv_sh, bv_sh = _log2_exact(BQ), _log2_exact(BKV), _log2_exact(BV)
        rows_per_sg, cols_per_lane, tile_elems, grid_q = BQ // num_warps, BKV // 32, BQ * BKV, (Q_len + BQ - 1) // BQ
        if sram_budget_bytes is not None:
            req_sram = tile_elems * 6 + 3 * BQ * 4 + 8 + ((BQ + BKV) * 4 if is_i8 else 0)
            if req_sram > int(sram_budget_bytes):
                raise ValueError(
                    f"emit_streaming_softmax required TG SRAM ({req_sram} B) exceeds sram_budget_bytes={sram_budget_bytes}"
                )
        rescale_thr = max(0.0, float(sched.rescale_threshold)) if bool(sched.conditional_rescale) else 0.0

        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_i32, dt_f32, dt_bf16, dt_i8 = dc["i32"], dc["f32"], dc["bf16"], dc["i8"]
        tc_bf16, tc_i8, tc_f32 = tdc["bf16"], tdc["i8"], 0
        LOG2E, LN2 = 1.4426950408889634, 0.6931471805599453
        scale_l2_hex = _f32_llvm_hex(float(sc.scale) * LOG2E)
        dt_qk, dt_s_acc, tc_qk, qk_ty = (dt_i8, dt_i32, tc_i8, "i8") if is_i8 else (dt_bf16, dt_f32, tc_bf16, "bfloat")
        qk_op = _NAX_OP_RUN[("i8", "i8") if is_i8 else ("bf16", "bf16")]

        desc_qk, desc_pv, sz_s, sz_o = f"@_fa_dqk_{name}", f"@_fa_dpv_{name}", f"@_fa_szs_{name}", f"@_fa_szo_{name}"
        sm_s, sm_p, sm_m, sm_l, sm_a, sm_rc, sm_sq, sm_sk = (f"@_fa_sm{x}_{name}" for x in ("s", "p", "m", "l", "a", "rc", "sq", "sk"))
        q_blk_ir = f"  %q_blk = sub nuw i32 {grid_q - 1}, %gx_raw" if (sc.causal and sched.reverse_causal_grid and grid_q > 1) else "  %q_blk = add nuw i32 %gx_raw, 0"

        if is_skv:
            sp_sh, sp_mask, kv_chunk = _log2_exact(num_splits), num_splits - 1, KV_len // num_splits
            bdec_ir = f"  %b_idx = lshr i32 %gz_raw, {sp_sh}\n  %sp_idx = and i32 %gz_raw, {sp_mask}\n  %b_idx64 = zext i32 %b_idx to i64\n  %gz64 = zext i32 %gz_raw to i64\n  %b_q = mul nuw i64 %b_idx64, {Q_len * D_k}\n  %b_k = mul nuw i64 %b_idx64, {KV_len * D_k}\n  %b_v = mul nuw i64 %b_idx64, {KV_len * D_v}\n  %b_o = mul nuw i64 %gz64, {Q_len * D_v}\n  %b_sq = mul nuw i64 %b_idx64, {Q_len}\n  %b_sk = mul nuw i64 %b_idx64, {KV_len}"
            boffs = {"q": "%b_q", "k": "%b_k", "v": "%b_v", "o": "%b_o"}
            k_lim_ir = f"  %k_start = mul nuw i32 %sp_idx, {kv_chunk}\n  %k_end = add nuw i32 %k_start, {kv_chunk}"
            k_full_ir = "  %k_full_end = add nuw i32 %k_end, 0"
        elif is_i8:
            bdec_ir = f"  %gz64 = zext i32 %gz_raw to i64\n  %b_q = mul nuw i64 %gz64, {Q_len * D_k}\n  %b_k = mul nuw i64 %gz64, {KV_len * D_k}\n  %b_v = mul nuw i64 %gz64, {KV_len * D_v}\n  %b_o = mul nuw i64 %gz64, {Q_len * D_v}\n  %b_sq = mul nuw i64 %gz64, {Q_len}\n  %b_sk = mul nuw i64 %gz64, {KV_len}"
            boffs = {"q": "%b_q", "k": "%b_k", "v": "%b_v", "o": "%b_o"}
        else:
            bdec_ir, boffs = _emit_batch_decode("%gz_raw", tuple(sc.batch_dims), [("q", tuple(sc.batch_strides_q)), ("k", tuple(sc.batch_strides_k)), ("v", tuple(sc.batch_strides_v)), ("o", tuple(sc.batch_strides_o))], pfx="fa")
            bdec_ir += "\n  %gz64 = zext i32 %gz_raw to i64"

        if not is_skv:
            kv_al = (KV_len // BKV) * BKV
            if sc.causal:
                cd = int(sc.causal_diag)
                k_lim_ir = f"  %k_start = add nuw i32 0, 0\n  %kl_q = add i32 %q0, {BQ - 1 + cd}\n  %kl_pos = icmp sgt i32 %kl_q, 0\n  %kl_c0 = select i1 %kl_pos, i32 %kl_q, i32 0\n  %kl_lt = icmp ult i32 %kl_c0, {KV_len}\n  %k_end = select i1 %kl_lt, i32 %kl_c0, i32 {KV_len}"
                k_full_ir = (f"  %kf_q = add i32 %q0, {cd}\n  %kf_pos = icmp sgt i32 %kf_q, 0\n  %kf_c0 = select i1 %kf_pos, i32 %kf_q, i32 0\n  %kf_al = and i32 %kf_c0, {~(BKV - 1)}\n  %kf_lt = icmp ult i32 %kf_al, {kv_al}\n  %k_full_end = select i1 %kf_lt, i32 %kf_al, i32 {kv_al}") if (sched.split_causal_loops and sc.window_size == 0) else "  %k_full_end = add nuw i32 0, 0"
            else:
                k_lim_ir = f"  %k_start = add nuw i32 0, 0\n  %k_end = add nuw i32 0, {KV_len}"
                k_full_ir = f"  %k_full_end = add nuw i32 0, {kv_al}" if (sched.split_causal_loops and sc.window_size == 0) else "  %k_full_end = add nuw i32 0, 0"

        sq_m, sq_d, sk_l, sk_d, sv_l, sv_d, so_m, so_d = (D_k, 1, D_k, 1, D_v, 1, D_v, 1) if is_i8 else (int(sc.stride_q_m), int(sc.stride_q_d), int(sc.stride_k_l), int(sc.stride_k_d), int(sc.stride_v_l), int(sc.stride_v_d), int(sc.stride_o_m), int(sc.stride_o_d))

        def _logit_xform(src: str, dst: str, tag: str, slot: int) -> str:
            if is_i8:
                base = f"  %{tag}_f = fmul fast float %sqv_{tag}, {'%skv0_t' if slot == 0 else '%skv1_t'}\n  %{tag}_sc = fmul fast float {src}, %{tag}_f\n"
                if sc.softcap != 0.0:
                    return base + f"  %{tag}_cd = fmul fast float %{tag}_sc, {_f32_llvm_hex(1.0 / (float(sc.softcap) * LOG2E))}\n  %{tag}_ct = call fast float @air.fast_tanh.f32(float %{tag}_cd) #11\n  {dst} = fmul fast float %{tag}_ct, {_f32_llvm_hex(float(sc.softcap) * LOG2E)}\n"
                return base + f"  {dst} = fadd fast float %{tag}_sc, 0.000000e+00\n"
            if sc.softcap != 0.0:
                return f"  %{tag}_cd = fmul fast float {src}, {_f32_llvm_hex(float(sc.scale) / float(sc.softcap))}\n  %{tag}_ct = call fast float @air.fast_tanh.f32(float %{tag}_cd) #11\n  {dst} = fmul fast float %{tag}_ct, {_f32_llvm_hex(float(sc.softcap) * LOG2E)}\n"
            return f"  {dst} = fmul fast float {src}, {scale_l2_hex}\n"

        def _bound_mask(vin: str, vout: str, kg: str, qg: str, tag: str) -> str:
            ls = [f"  %{tag}_oob = icmp uge i32 {kg}, {KV_len}"]
            mv = f"%{tag}_oob"
            if sc.causal:
                ls += [f"  %{tag}_qlim = add i32 {qg}, {int(sc.causal_diag)}", f"  %{tag}_cau = icmp sge i32 {kg}, %{tag}_qlim", f"  %{tag}_m1 = or i1 {mv}, %{tag}_cau"]; mv = f"%{tag}_m1"
            if sc.window_size > 0:
                ls += [f"  %{tag}_qdif = sub i32 {qg}, {kg}", f"  %{tag}_win = icmp sge i32 %{tag}_qdif, {int(sc.window_size)}", f"  %{tag}_m2 = or i1 {mv}, %{tag}_win"]; mv = f"%{tag}_m2"
            return "\n".join(ls + [f"  {vout} = select i1 {mv}, float {_f32_llvm_hex(-1.0e30)}, float {vin}"]) + "\n"

        def _sm_row_body(is_inner: bool) -> str:
            t = "in" if is_inner else "bd"
            loads = [f"  %ri0_{t} = or i64 %rs_{t}, %lane64"] + ([f"  %ri1_{t} = or i64 %ri0_{t}, 32"] if cols_per_lane == 2 else [])
            for sl in range(cols_per_lane):
                loads += [f"  %sp{sl}_{t} = getelementptr inbounds [{tile_elems} x float], [{tile_elems} x float] addrspace(3)* {sm_s}, i64 0, i64 %ri{sl}_{t}", f"  %raw{sl}_{t} = load float, float addrspace(3)* %sp{sl}_{t}, align 4"]
            if is_i8:
                loads += [f"  %sqp_x0_{t} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_sq}, i64 0, i64 %r64_{t}", f"  %sqv_x0_{t} = load float, float addrspace(3)* %sqp_x0_{t}, align 4"] + ([f"  %sqv_x1_{t} = fadd fast float %sqv_x0_{t}, 0.000000e+00"] if cols_per_lane == 2 else [])
            for sl in range(cols_per_lane):
                loads.append(_logit_xform(f"%raw{sl}_{t}", f"%sc{sl}_{t}", f"x{sl}_{t}", sl).rstrip())
            svs, exps, sts = [], [], []
            if not is_inner:
                svs += [f"  %kg0_{t} = add nuw i32 %k0, %lane"] + ([f"  %kg1_{t} = add nuw i32 %kg0_{t}, 32"] if cols_per_lane == 2 else []) + [f"  %qg_{t} = add nuw i32 %q0, %r_{t}"]
            for sl in range(cols_per_lane):
                if is_inner:
                    svs.append(f"  %sv{sl}_{t} = fadd fast float %sc{sl}_{t}, 0.000000e+00")
                    exps += [f"  %dv{sl}_{t} = fsub fast float %sv{sl}_{t}, %mn_{t}", f"  %pf{sl}_{t} = call fast float @air.fast_exp2.f32(float %dv{sl}_{t}) #11"]
                else:
                    svs.append(_bound_mask(f"%sc{sl}_{t}", f"%sv{sl}_{t}", f"%kg{sl}_{t}", f"%qg_{t}", f"m{sl}_{t}").rstrip())
                    exps += [f"  %s{sl}m_{t} = fcmp ole float %sv{sl}_{t}, {_f32_llvm_hex(-1.0e20)}", f"  %dv{sl}_{t} = fsub fast float %sv{sl}_{t}, %mn_{t}", f"  %p{sl}r_{t} = call fast float @air.fast_exp2.f32(float %dv{sl}_{t}) #11", f"  %pf{sl}_{t} = select i1 %s{sl}m_{t}, float 0.000000e+00, float %p{sl}r_{t}"]
                sts += [f"  %pb{sl}_{t} = fptrunc float %pf{sl}_{t} to bfloat", f"  %pp{sl}_{t} = getelementptr inbounds [{tile_elems} x bfloat], [{tile_elems} x bfloat] addrspace(3)* {sm_p}, i64 0, i64 %ri{sl}_{t}", f"  store bfloat %pb{sl}_{t}, bfloat addrspace(3)* %pp{sl}_{t}, align 2"]
            max_ir = (f"  %m01_{t} = call fast float @air.fast_fmax.f32(float %sv0_{t}, float %sv1_{t}) #11\n  %mt_{t} = call fast float @air.simd_max.f32(float %m01_{t}) #15") if cols_per_lane == 2 else f"  %mt_{t} = call fast float @air.simd_max.f32(float %sv0_{t}) #15"
            sum_ir = (f"  %p01_{t} = fadd fast float %pf0_{t}, %pf1_{t}\n  %lt_{t} = call fast float @air.simd_sum.f32(float %p01_{t}) #15") if cols_per_lane == 2 else f"  %lt_{t} = call fast float @air.simd_sum.f32(float %pf0_{t}) #15"
            jmp_cmp_ir = (
                f"  %mo_thr_{t} = fadd fast float %mo_{t}, {_f32_llvm_hex(rescale_thr)}\n  %do_jmp_{t} = fcmp ogt float %mt_{t}, %mo_thr_{t}"
                if rescale_thr > 0.0
                else f"  %do_jmp_{t} = fcmp ogt float %mt_{t}, %mo_{t}"
            )
            return f"""sm_hdr_{t}:
  %rr_{t} = phi i32 [ 0, %sm_pre_{t} ], [ %rr_n_{t}, %sm_latch_{t} ]
  %rr_sh_{t} = shl nuw i32 %rr_{t}, 2
  %r_{t} = or i32 %rr_sh_{t}, %sg
  %r64_{t} = zext i32 %r_{t} to i64
  %rs_{t} = shl nuw i64 %r64_{t}, {bkv_sh}
{chr(10).join(loads)}
{chr(10).join(svs)}
{max_ir}
  %mp_{t} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 %r64_{t}
  %mo_{t} = load float, float addrspace(3)* %mp_{t}, align 4
{jmp_cmp_ir}
  %is_k0_{t} = icmp eq i32 %k0, %k_start
  %use_new_{t} = or i1 %is_k0_{t}, %do_jmp_{t}
  %mn_{t} = select i1 %use_new_{t}, float %mt_{t}, float %mo_{t}
  %mo_msk_{t} = fcmp ole float %mo_{t}, {_f32_llvm_hex(-1.0e20)}
  %dm_{t} = fsub fast float %mo_{t}, %mn_{t}
  %al_raw_{t} = call fast float @air.fast_exp2.f32(float %dm_{t}) #11
  %al_upd_{t} = select i1 %mo_msk_{t}, float 0.000000e+00, float %al_raw_{t}
  %al_{t} = select i1 %use_new_{t}, float %al_upd_{t}, float 1.000000e+00
{chr(10).join(exps)}
{sum_ir}
{chr(10).join(sts)}
  %lp_{t} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %r64_{t}
  %lo_{t} = load float, float addrspace(3)* %lp_{t}, align 4
  %ls_{t} = fmul fast float %lo_{t}, %al_{t}
  %ln_{t} = fadd fast float %ls_{t}, %lt_{t}
  br i1 %is_l0, label %st_ml_{t}, label %sm_latch_{t}
st_ml_{t}:
  store float %mn_{t}, float addrspace(3)* %mp_{t}, align 4
  store float %ln_{t}, float addrspace(3)* %lp_{t}, align 4
  %ap_{t} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_a}, i64 0, i64 %r64_{t}
  store float %al_{t}, float addrspace(3)* %ap_{t}, align 4
  %need_rc_{t} = and i1 %do_jmp_{t}, %not_k0
  br i1 %need_rc_{t}, label %mark_rc_{t}, label %sm_latch_{t}
mark_rc_{t}:
  store i32 1, i32 addrspace(3)* %rc_cur_p, align 4
  br label %sm_latch_{t}
sm_latch_{t}:
  %rr_n_{t} = add nuw i32 %rr_{t}, 1
  %rr_more_{t} = icmp ult i32 %rr_n_{t}, {rows_per_sg}
  br i1 %rr_more_{t}, label %sm_hdr_{t}, label %after_sm"""

        extra_smem = f"{sm_sq} = internal addrspace(3) global [{BQ} x float] undef, align 16\n{sm_sk} = internal addrspace(3) global [{BKV} x float] undef, align 16\n" if is_i8 else ""
        scale_sig = 'float addrspace(1)* noundef "air-buffer-no-alias" %sQ, float addrspace(1)* noundef "air-buffer-no-alias" %sK, ' if is_i8 else ""
        has_lse = is_skv or bool(sc.save_lse)
        out_sig = ('float addrspace(1)* noundef "air-buffer-no-alias" %O, float addrspace(1)* noundef "air-buffer-no-alias" %LSE' if is_skv else ('bfloat addrspace(1)* noundef "air-buffer-no-alias" %O, float addrspace(1)* noundef "air-buffer-no-alias" %LSE' if sc.save_lse else 'bfloat addrspace(1)* noundef "air-buffer-no-alias" %O'))
        o_store_ir = "  %o_ptr = getelementptr inbounds float, float addrspace(1)* %O, i64 %o_off\n  store float %no_fin, float addrspace(1)* %o_ptr, align 4" if is_skv else "  %no_bf = fptrunc float %no_fin to bfloat\n  %o_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %o_off\n  store bfloat %no_bf, bfloat addrspace(1)* %o_ptr, align 2"
        lse_done = "%do_lse_chk" if has_lse else "%exit"
        lse_val_ir = (f"  %llog2 = fmul fast float %llog, {_f32_llvm_hex(LOG2E)}\n  %lse_out = fadd fast float %lmv_l2, %llog2") if is_skv else (f"  %lmv = fmul fast float %lmv_l2, {_f32_llvm_hex(LN2)}\n  %lse_out = fadd fast float %lmv, %llog")
        lse_store_ir = f"""do_lse_chk:
  %gy0 = icmp eq i32 %gy_raw, 0
  %t_ok = icmp ult i32 %tid, %s_rows
  %wr_lse = and i1 %gy0, %t_ok
  br i1 %wr_lse, label %do_lse, label %exit
do_lse:
  %tz64 = zext i32 %tid to i64
  %lmp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 %tz64
  %llp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %tz64
  %lmv_l2 = load float, float addrspace(3)* %lmp, align 4
  %llv = load float, float addrspace(3)* %llp, align 4
  %llv_s = call fast float @air.fast_fmax.f32(float %llv, float {_f32_llvm_hex(1e-12)}) #11
  %llog = call fast float @air.fast_log.f32(float %llv_s) #11
{lse_val_ir}
  %b_lse = mul nuw i64 %gz64, {Q_len}
  %lse_q = add nuw i64 %b_lse, %q0_64
  %lse_i = add nuw i64 %lse_q, %tz64
  %lsep = getelementptr inbounds float, float addrspace(1)* %LSE, i64 %lse_i
  store float %lse_out, float addrspace(1)* %lsep, align 4
  br label %exit""" if has_lse else ""

        init_sq_ir = f"  %sq_g_i = add nuw i64 %b_sq, %q0_64\n  %sq_g_i2 = add nuw i64 %sq_g_i, %tbq_64\n  %sq_inb = icmp ult i32 %tid, %s_rows\n  %sq_g_c = select i1 %sq_inb, i64 %sq_g_i2, i64 %b_sq\n  %sq_gp = getelementptr inbounds float, float addrspace(1)* %sQ, i64 %sq_g_c\n  %sq_gv = load float, float addrspace(1)* %sq_gp, align 4\n  %sq_l2v = fmul fast float %sq_gv, {scale_l2_hex}\n  %sq_sp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_sq}, i64 0, i64 %tbq_64\n  store float %sq_l2v, float addrspace(3)* %sq_sp, align 4" if is_i8 else ""
        ts_alloc = "" if is_i8 else (_emit_strided_allocas("S") + "\n  %tS_raw = alloca i8, i64 %tsz, align 8")
        ts_init = "" if is_i8 else f"  %s_tg_base = getelementptr inbounds [{tile_elems} x float], [{tile_elems} x float] addrspace(3)* {sm_s}, i64 0, i64 0\n  %s_tg_i8 = bitcast float addrspace(3)* %s_tg_base to i8 addrspace(3)*\n{_emit_strided_tensor_2d('S', '%s_tg_i8', BKV, BQ, 1, BKV, tc_f32, space='local')}"
        num_el_s_ir = _ct_num("%num_el_s", BQ, BKV, _BK_FULL, "%s_raw", dt_i8, dt_i8, "%nt") if is_i8 else ""
        ld_sk_ir = f"ld_sk_chk:\n  %lt_bkv = icmp ult i32 %tid, {BKV}\n  br i1 %lt_bkv, label %ld_sk, label %do_qk\nld_sk:\n  %tbkv_64 = zext i32 %tid to i64\n  %sk_g_i = add nuw i64 %b_sk, %k0_64\n  %sk_g_i2 = add nuw i64 %sk_g_i, %tbkv_64\n  %sk_inb = icmp ult i32 %tid, %k_len\n  %sk_g_c = select i1 %sk_inb, i64 %sk_g_i2, i64 %b_sk\n  %sk_gp = getelementptr inbounds float, float addrspace(1)* %sK, i64 %sk_g_c\n  %sk_gv = load float, float addrspace(1)* %sk_gp, align 4\n  %sk_sp = getelementptr inbounds [{BKV} x float], [{BKV} x float] addrspace(3)* {sm_sk}, i64 0, i64 %tbkv_64\n  store float %sk_gv, float addrspace(3)* %sk_sp, align 4\n  br label %do_qk" if is_i8 else "ld_sk_chk:\n  br label %do_qk"
        q_cast = "  %q_i8 = getelementptr inbounds i8, i8 addrspace(1)* %Q, i64 %q_off" if is_i8 else "  %q_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %Q, i64 %q_off\n  %q_i8 = bitcast bfloat addrspace(1)* %q_ptr to i8 addrspace(1)*"
        k_cast = "  %k_i8 = getelementptr inbounds i8, i8 addrspace(1)* %K, i64 %k_off" if is_i8 else "  %k_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %K, i64 %k_off\n  %k_i8 = bitcast bfloat addrspace(1)* %k_ptr to i8 addrspace(1)*"
        if is_i8:
            sk_ld = f"  %skp0_t = getelementptr inbounds [{BKV} x float], [{BKV} x float] addrspace(3)* {sm_sk}, i64 0, i64 %lane64\n  %skv0_t = load float, float addrspace(3)* %skp0_t, align 4\n" + (f"  %l32_t = or i64 %lane64, 32\n  %skp1_t = getelementptr inbounds [{BKV} x float], [{BKV} x float] addrspace(3)* {sm_sk}, i64 0, i64 %l32_t\n  %skv1_t = load float, float addrspace(3)* %skp1_t, align 4\n" if cols_per_lane == 2 else "")
            store_s_ir = f"  br label %sc_hdr\nsc_hdr:\n  %si = phi i16 [ 0, %do_qk ], [ %si_n, %sc_latch ]\n  %sdone = icmp eq i16 %si, %num_el_s\n  br i1 %sdone, label %sc_done, label %sc_body\nsc_body:\n{_ct_valid('%sok', BQ, BKV, _BK_FULL, '%s_raw', '%si', dt_i8, dt_i8, dt_i32, '%nt')}\n  br i1 %sok, label %sc_val, label %sc_latch\nsc_val:\n{_ct_coord(BQ, BKV, _BK_FULL, '%s_raw', '%si', '%coord_i8', dt_i32, '%nt', dt_i8, dt_i8, dt_i32)}\n  %slk = load i32, i32* %coord_0, align 4\n  %slq = load i32, i32* %coord_1, align 4\n  %slk64 = zext i32 %slk to i64\n  %slq64 = zext i32 %slq to i64\n{_ct_ptr('%sep', BQ, BKV, _BK_FULL, '%s_raw', '%si', dt_i8, dt_i8, dt_i32)}\n  %sep_i = bitcast i8* %sep to i32*\n  %sv_i = load i32, i32* %sep_i, align 4\n  %sv_f = call fast float @air.convert.f.f32.s.i32(i32 %sv_i) #11\n  %s_tg_row = shl nuw i64 %slq64, {bkv_sh}\n  %s_tg_idx = or i64 %s_tg_row, %slk64\n  %s_tg_p = getelementptr inbounds [{tile_elems} x float], [{tile_elems} x float] addrspace(3)* {sm_s}, i64 0, i64 %s_tg_idx\n  store float %sv_f, float addrspace(3)* %s_tg_p, align 4\n  br label %sc_latch\nsc_latch:\n  %si_n = add nuw i16 %si, 1\n  br label %sc_hdr, !llvm.loop !99\nsc_done:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n{sk_ld}"
        else:
            store_s_ir = f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_tg_f32({_ct_desc(BQ, BKV, _BK_FULL)}, i8* noundef nonnull %s_raw, i8* noundef nonnull %tS_raw, i32 noundef 2, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12\n  call void @air.wg.barrier(i32 2, i32 1) #15"

        ir = f"""
{desc_qk} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BQ}, i32 {BKV}, i32 {_BK_FULL}, i8 0, i8 1, i8 0, i32 0 }}
{desc_pv} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BV}, i32 {BQ}, i32 {BKV}, i8 1, i8 1, i8 1, i32 1 }}
{sm_s} = internal addrspace(3) global [{tile_elems} x float] undef, align 16
{sm_p} = internal addrspace(3) global [{tile_elems} x bfloat] undef, align 16
{sm_m} = internal addrspace(3) global [{BQ} x float] undef, align 16
{sm_l} = internal addrspace(3) global [{BQ} x float] undef, align 16
{sm_a} = internal addrspace(3) global [{BQ} x float] undef, align 16
{sm_rc} = internal addrspace(3) global [2 x i32] undef, align 4
{extra_smem}{_ct_sz_fn(sz_s, BQ, BKV, _BK_FULL, 0, 1, 0, 0, dt_qk, dt_qk, dt_s_acc, 2)}
{_ct_sz_fn(sz_o, BV, BQ, BKV, 1, 1, 1, 1, dt_bf16, dt_bf16, dt_f32, 2)}
define void @{name}({qk_ty} addrspace(1)* noundef "air-buffer-no-alias" %Q, {qk_ty} addrspace(1)* noundef "air-buffer-no-alias" %K, bfloat addrspace(1)* noundef "air-buffer-no-alias" %V, {scale_sig}{out_sig}, i32 noundef %tid, <3 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %coord = alloca [2 x i32], align 4
{_emit_strided_allocas('Q', 'K', 'V', 'P')}
  %dqk = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %dpv = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %tsz = tail call i64 @mesh_tensor_size() #9
  %tQ_raw = alloca i8, i64 %tsz, align 8
  %tK_raw = alloca i8, i64 %tsz, align 8
  %tV_raw = alloca i8, i64 %tsz, align 8
  %tP_raw = alloca i8, i64 %tsz, align 8
{ts_alloc}
  %ssz = tail call i64 {sz_s}() #9
  %s_raw = alloca i8, i64 %ssz, align 4
  %osz = tail call i64 {sz_o}() #9
  %o_raw = alloca i8, i64 %osz, align 4
  %gx_raw = extractelement <3 x i32> %group, i64 0
  %gy_raw = extractelement <3 x i32> %group, i64 1
  %gz_raw = extractelement <3 x i32> %group, i64 2
{bdec_ir}
{q_blk_ir}
  %q0 = shl nuw i32 %q_blk, {bq_sh}
  %v0 = shl nuw i32 %gy_raw, {bv_sh}
  %q0_64 = zext i32 %q0 to i64
  %v0_64 = zext i32 %v0 to i64
  %rem_q = sub i32 {Q_len}, %q0
  %lt_q = icmp ult i32 %rem_q, {BQ}
  %s_rows = select i1 %lt_q, i32 %rem_q, i32 {BQ}
  %rem_v = sub i32 {D_v}, %v0
  %lt_v = icmp ult i32 %rem_v, {BV}
  %s_cols = select i1 %lt_v, i32 %rem_v, i32 {BV}
{k_lim_ir}
{k_full_ir}
  %sg = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %lane64 = zext i32 %lane to i64
  %is_l0 = icmp eq i32 %lane, 0
  %is_t0 = icmp eq i32 %tid, 0
  %lt_bq = icmp ult i32 %tid, {BQ}
  br i1 %lt_bq, label %init_ml, label %init_tensors
init_ml:
  %tbq_64 = zext i32 %tid to i64
  %im_p = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 %tbq_64
  %il_p = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %tbq_64
  store float {_f32_llvm_hex(-1.0e30)}, float addrspace(3)* %im_p, align 4
  store float 0.000000e+00, float addrspace(3)* %il_p, align 4
{init_sq_ir}
  br i1 %is_t0, label %init_rc, label %init_tensors
init_rc:
  %rc0_i = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* {sm_rc}, i64 0, i64 0
  %rc1_i = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* {sm_rc}, i64 0, i64 1
  store i32 0, i32 addrspace(3)* %rc0_i, align 4
  store i32 0, i32 addrspace(3)* %rc1_i, align 4
  br label %init_tensors
init_tensors:
  %q_m = mul nuw i64 %q0_64, {sq_m}
  %q_off = add nuw i64 {boffs['q']}, %q_m
{q_cast}
{_emit_strided_tensor_2d('Q', '%q_i8', D_k, '%s_rows', sq_d, sq_m, tc_qk)}
{ts_init}
{_emit_tensor_meta_setup('K', sk_d, sk_l, e0=D_k)}
{_emit_tensor_meta_setup('V', sv_d, sv_l, e0='%s_cols')}
  %p_base = getelementptr inbounds [{tile_elems} x bfloat], [{tile_elems} x bfloat] addrspace(3)* {sm_p}, i64 0, i64 0
  %p_i8 = bitcast bfloat addrspace(3)* %p_base to i8 addrspace(3)*
{_emit_tensor_meta_setup('P', 1, BKV, e1='%s_rows' if is_i8 else BQ)}
  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sgsz, 2
{_ct_desc_copy('%dqk', desc_qk, 'dqk')}
{_ct_desc_copy('%dpv', desc_pv, 'dpv')}
{_ct_init(BQ, BKV, _BK_FULL, '%s_raw', dt_qk, dt_qk, dt_s_acc, '%nt')}
{_ct_ptr('%s_base', BQ, BKV, _BK_FULL, '%s_raw', -1, dt_qk, dt_qk, dt_s_acc)}
{num_el_s_ir}
{_ct_init(BV, BQ, BKV, '%o_raw', dt_bf16, dt_bf16, dt_f32, '%nt', 1, 1, 1, 1)}
{_ct_ptr('%o_base', BV, BQ, BKV, '%o_raw', -1, dt_bf16, dt_bf16, dt_f32, 1, 1, 1, 1)}
{_ct_num('%num_el_o', BV, BQ, BKV, '%o_raw', dt_bf16, dt_bf16, '%nt', 1, 1, 1, 1)}
{_emit_coord_ptrs()}
  br label %zero_o_hdr
{_emit_coop_zero_loop('zero_o_hdr', 'zero_o_body', '%init_tensors', 'kv_pre', BV, BQ, BKV, '%o_raw', dt_bf16, dt_bf16, dt_f32, is_f32=True, ta=1, tb=1, rel=1, mode=1, num_var='%num_el_o')}
kv_pre:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %v_col_off = mul nuw i64 %v0_64, {sv_d}
  %v_base_b = add nuw i64 {boffs['v']}, %v_col_off
  %has_kv = icmp ult i32 %k_start, %k_end
  br i1 %has_kv, label %kv_loop, label %finalize
kv_loop:
  %k0 = phi i32 [ %k_start, %kv_pre ], [ %k0_next, %kv_latch ]
  %k0_64 = zext i32 %k0 to i64
  %rem_k = sub i32 {KV_len}, %k0
  %lt_k = icmp ult i32 %rem_k, {BKV}
  %k_len = select i1 %lt_k, i32 %rem_k, i32 {BKV}
  %not_k0 = icmp ne i32 %k0, %k_start
  %k_idx = lshr i32 %k0, {bkv_sh}
  %par = and i32 %k_idx, 1
  %par_nx = xor i32 %par, 1
  %par64 = zext i32 %par to i64
  %par_nx64 = zext i32 %par_nx to i64
  %rc_cur_p = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* {sm_rc}, i64 0, i64 %par64
  %rc_nx_p = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* {sm_rc}, i64 0, i64 %par_nx64
  br i1 %is_t0, label %clr_rc_nx, label %ld_sk_chk
clr_rc_nx:
  store i32 0, i32 addrspace(3)* %rc_nx_p, align 4
  br label %ld_sk_chk
{ld_sk_ir}
do_qk:
  %k_l_off = mul nuw i64 %k0_64, {sk_l}
  %k_off = add nuw i64 {boffs['k']}, %k_l_off
{k_cast}
  store i32 %k_len, i32* %eK1, align 4
{_ct_tensor_init('global', '%tK', '%k_i8', '%eK_p', '%sK_p', tc_qk)}
{_ct_run(qk_op, '%dqk', '%tQ_raw', '%tK_raw', '%s_base', '%nt')}
{store_s_ir}
  %is_inner = icmp ult i32 %k0, %k_full_end
  br i1 %is_inner, label %sm_pre_in, label %sm_pre_bd
sm_pre_in:
  br label %sm_hdr_in
{_sm_row_body(True)}
sm_pre_bd:
  br label %sm_hdr_bd
{_sm_row_body(False)}
after_sm:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %rc_flag = load i32, i32 addrspace(3)* %rc_cur_p, align 4
  %do_rc = icmp ne i32 %rc_flag, 0
  br i1 %do_rc, label %resc_pre, label %do_pv
resc_pre:
  br label %resc_hdr
resc_hdr:
  %ri = phi i16 [ 0, %resc_pre ], [ %ri_n, %resc_latch ]
  %rdone = icmp eq i16 %ri, %num_el_o
  br i1 %rdone, label %do_pv, label %resc_body
resc_body:
{_ct_valid('%rok', BV, BQ, BKV, '%o_raw', '%ri', dt_bf16, dt_bf16, dt_f32, '%nt', 1, 1, 1, 1)}
  br i1 %rok, label %resc_val, label %resc_latch
resc_val:
{_ct_coord(BV, BQ, BKV, '%o_raw', '%ri', '%coord_i8', dt_i32, '%nt', dt_bf16, dt_bf16, dt_f32, 1, 1, 1, 1)}
  %olc = load i32, i32* %coord_0, align 4
  %olc64 = zext i32 %olc to i64
  %rap = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_a}, i64 0, i64 %olc64
  %rav = load float, float addrspace(3)* %rap, align 4
{_ct_ptr('%op_el', BV, BQ, BKV, '%o_raw', '%ri', dt_bf16, dt_bf16, dt_f32, 1, 1, 1, 1)}
  %op_f = bitcast i8* %op_el to float*
  %ov_old = load float, float* %op_f, align 4
  %ov_new = fmul fast float %ov_old, %rav
  store float %ov_new, float* %op_f, align 4
  br label %resc_latch
resc_latch:
  %ri_n = add nuw i16 %ri, 1
  br label %resc_hdr, !llvm.loop !99
do_pv:
  %v_l_off = mul nuw i64 %k0_64, {sv_l}
  %v_off = add nuw i64 %v_base_b, %v_l_off
  %v_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %V, i64 %v_off
  %v_i8 = bitcast bfloat addrspace(1)* %v_ptr to i8 addrspace(1)*
  store i32 %k_len, i32* %eV1, align 4
{_ct_tensor_init('global', '%tV', '%v_i8', '%eV_p', '%sV_p', tc_bf16)}
  store i32 %k_len, i32* %eP0, align 4
{_ct_tensor_init('local', '%tP', '%p_i8', '%eP_p', '%sP_p', tc_bf16)}
{_ct_run('@__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_b16_f32_v2', '%dpv', '%tV_raw', '%tP_raw', '%o_base', '%nt')}
  br label %kv_latch
kv_latch:
  %k0_next = add nuw i32 %k0, {BKV}
  %more_kv = icmp ult i32 %k0_next, %k_end
  br i1 %more_kv, label %kv_loop, label %finalize
finalize:
  br label %norm_hdr
norm_hdr:
  %ni = phi i16 [ 0, %finalize ], [ %ni_n, %norm_latch ]
  %ndone = icmp eq i16 %ni, %num_el_o
  br i1 %ndone, label {lse_done}, label %norm_body
norm_body:
{_ct_valid('%nok', BV, BQ, BKV, '%o_raw', '%ni', dt_bf16, dt_bf16, dt_f32, '%nt', 1, 1, 1, 1)}
  br i1 %nok, label %norm_val, label %norm_latch
norm_val:
{_ct_coord(BV, BQ, BKV, '%o_raw', '%ni', '%coord_i8', dt_i32, '%nt', dt_bf16, dt_bf16, dt_f32, 1, 1, 1, 1)}
  %nlc = load i32, i32* %coord_0, align 4
  %nlr = load i32, i32* %coord_1, align 4
  %n_qok = icmp ult i32 %nlc, %s_rows
  %n_vok = icmp ult i32 %nlr, %s_cols
  %n_inb = and i1 %n_qok, %n_vok
  br i1 %n_inb, label %norm_st, label %norm_latch
norm_st:
  %nlc64 = zext i32 %nlc to i64
  %nlr64 = zext i32 %nlr to i64
  %nlp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %nlc64
  %nlv = load float, float addrspace(3)* %nlp, align 4
  %nl_safe = call fast float @air.fast_fmax.f32(float %nlv, float {_f32_llvm_hex(1e-12)}) #11
{_ct_ptr('%nop', BV, BQ, BKV, '%o_raw', '%ni', dt_bf16, dt_bf16, dt_f32, 1, 1, 1, 1)}
  %nop_f = bitcast i8* %nop to float*
  %nov = load float, float* %nop_f, align 4
  %no_fin = fdiv fast float %nov, %nl_safe
  %qg_64 = add nuw i64 %q0_64, %nlc64
  %vg_64 = add nuw i64 %v0_64, %nlr64
  %o_m = mul nuw i64 %qg_64, {so_m}
  %o_d = mul nuw i64 %vg_64, {so_d}
  %o_md = add nuw i64 %o_m, %o_d
  %o_off = add nuw i64 {boffs['o']}, %o_md
{o_store_ir}
  br label %norm_latch
norm_latch:
  %ni_n = add nuw i16 %ni, 1
  br label %norm_hdr, !llvm.loop !99
{lse_store_ir}
exit:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, eff_wg), ir)

    def emit_monoid_split_combine(self, name: str, total_batch: int, Q_len: int, D_v: int, num_splits: int) -> AirKernelSpec:
        """L1 MonoidFold combine for ALG_C1_LIFTED (OnlineSoftmax) Split-KV partials."""
        b_tot, q_len, d_v, splits = int(total_batch), int(Q_len), int(D_v), int(num_splits)
        if b_tot < 1 or q_len < 1 or d_v < 1 or splits < 2:
            raise ValueError(
                f"emit_monoid_split_combine({name!r}) invalid dims: "
                f"total_batch={b_tot}, Q_len={q_len}, D_v={d_v}, num_splits={splits}"
            )
        kind = "air_3b_skv_red_tid_u2"
        if name in self._seen:
            return AirKernelSpec(name, kind, d_v)
        lines: List[str] = []
        for s in range(splits):
            lines += [f"  %ls_b{s} = add nuw i64 %b_sp, {s}", f"  %ls_bq{s} = mul nuw i64 %ls_b{s}, {q_len}", f"  %ls_i{s} = add nuw i64 %ls_bq{s}, %q64", f"  %ls_p{s} = getelementptr inbounds float, float addrspace(1)* %LSE, i64 %ls_i{s}", f"  %lse{s} = load float, float addrspace(1)* %ls_p{s}, align 4"]
        cur_m = "%lse0"
        for s in range(1, splits):
            lines.append(f"  %mmax_{s} = call fast float @air.fast_fmax.f32(float {cur_m}, float %lse{s}) #11"); cur_m = f"%mmax_{s}"
        for s in range(splits):
            lines += [f"  %dl{s} = fsub fast float %lse{s}, {cur_m}", f"  %w{s} = call fast float @air.fast_exp2.f32(float %dl{s}) #11", f"  %op_b{s} = mul nuw i64 %ls_i{s}, {d_v}", f"  %op_i{s} = add nuw i64 %op_b{s}, %d64", f"  %op_p{s} = getelementptr inbounds float, float addrspace(1)* %O_part, i64 %op_i{s}", f"  %ov{s} = load float, float addrspace(1)* %op_p{s}, align 4", f"  %wo{s} = fmul fast float %w{s}, %ov{s}"]
        cur_w, cur_o = "%w0", "%wo0"
        for s in range(1, splits):
            lines += [f"  %ws_{s} = fadd fast float {cur_w}, %w{s}", f"  %os_{s} = fadd fast float {cur_o}, %wo{s}"]; cur_w, cur_o = f"%ws_{s}", f"%os_{s}"
        lines += [
            f"  %w_safe = call fast float @air.fast_fmax.f32(float {cur_w}, float {_f32_llvm_hex(1e-12)}) #11",
            f"  %o_fin = fdiv fast float {cur_o}, %w_safe", "  %o_bf = fptrunc float %o_fin to bfloat",
            f"  %ob_q = mul nuw i64 %b64, {q_len}", "  %ob_qi = add nuw i64 %ob_q, %q64",
            f"  %ob_d = mul nuw i64 %ob_qi, {d_v}", "  %ob_idx = add nuw i64 %ob_d, %d64",
            "  %out_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %ob_idx",
            "  store bfloat %o_bf, bfloat addrspace(1)* %out_p, align 2",
        ]
        ir = f"""
define void @{name}(float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %O_part, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %LSE, bfloat addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %O, i32 noundef %tid, <2 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %q = extractelement <2 x i32> %group, i64 0
  %b = extractelement <2 x i32> %group, i64 1
  %q_ok = icmp ult i32 %q, {q_len}
  %b_ok = icmp ult i32 %b, {b_tot}
  %d_ok = icmp ult i32 %tid, {d_v}
  %qb_ok = and i1 %q_ok, %b_ok
  %inb = and i1 %qb_ok, %d_ok
  br i1 %inb, label %body, label %exit
body:
  %q64 = zext i32 %q to i64
  %b64 = zext i32 %b to i64
  %d64 = zext i32 %tid to i64
  %b_sp = mul nuw i64 %b64, {splits}
{chr(10).join(lines)}
  br label %exit
exit:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, d_v), ir)

    def add_mixed_stratum_contraction_air(
        self, name: str, M: int, N: int, K_bf16: int, K_q: int, *,
        q_bits: int = 8, scale: float = 1.0, BM: int = 64, BN: int = 64, nsg: int = 4,
        bk_step: Optional[int] = None, sram_budget_bytes: Optional[int] = None,
        alias_sm: Optional[bool] = None, plan: Any = None,
    ) -> AirKernelSpec:
        """Single-kernel intra-tensor mixed-stratum BF16 + INT8/INT4 NAX contraction."""
        if q_bits not in (4, 8):
            raise ValueError(f"add_mixed_stratum_contraction_air requires q_bits in (4, 8), got q_bits={q_bits}")
        if plan is not None and (int(plan.bm) != BM or int(plan.bn) != BN or int(plan.num_subgroups) != nsg):
            raise ValueError(
                f"add_mixed_stratum_contraction_air tile mismatch: explicit=({BM},{BN},{nsg}) vs plan=({plan.bm},{plan.bn},{plan.num_subgroups})"
            )
        unpack_i4_tg = (q_bits == 4) and (self.cap.abi_version < 2)
        eff_lo_bk = int(bk_step) if bk_step is not None else (int(plan.bk) if plan is not None else 64)
        if unpack_i4_tg and eff_lo_bk != 64:
            raise ValueError(
                f"add_mixed_stratum_contraction_air ABI-v1 i4 unpack requires bk_step=64, got bk_step={eff_lo_bk}"
            )
        kind, max_wg = ("air_7b_mixed_tid_u3" if unpack_i4_tg else "air_7b_mixed_u3"), nsg * 32
        if name in self._seen:
            return AirKernelSpec(name, kind, max_wg)

        bm_sh, bn_sh, sg_sh = _log2_exact(BM), _log2_exact(BN), _log2_exact(nsg)
        b_is_i4 = (q_bits == 4) and (self.cap.abi_version >= 2)
        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_bf16, dt_f32, dt_i8, dt_i32 = dc["bf16"], dc["f32"], dc["i8"], dc["i32"]
        dt_b = dc["i4"] if b_is_i4 else dt_i8
        tc_bf16, tc_f32, tc_i8 = tdc["bf16"], tdc["f32"], tdc["i8"]
        tc_b, op_q = (tdc["i4"] if b_is_i4 else tc_i8), _NAX_OP_RUN[("i8", "i4") if b_is_i4 else ("i8", "i8")]
        bq_row_bytes, scale_hex = ((K_q // 2) if (q_bits == 4) else K_q), _f32_llvm_hex(float(scale))
        desc_hi, desc_lo, sm_c, sz_hi, sz_lo = f"@_mx_dhi_{name}", f"@_mx_dlo_{name}", f"@_mx_smc_{name}", f"@_mx_szhi_{name}", f"@_mx_szlo_{name}"
        eff_sram_budget = (
            int(sram_budget_bytes) if sram_budget_bytes is not None
            else (int(getattr(plan, "sram_bytes", 0)) if (plan is not None and int(getattr(plan, "sram_bytes", 0)) > 0) else None)
        )
        req_unaliased_sram = BM * BN * 4 + 2 * BN * eff_lo_bk + (BM + BN) * 4
        if alias_sm is not None:
            if bool(alias_sm) and not unpack_i4_tg:
                raise ValueError("add_mixed_stratum_contraction_air alias_sm=True requires ABI-v1 i4 TG unpack")
            eff_alias_sm = bool(alias_sm)
            if unpack_i4_tg and not eff_alias_sm and sram_budget_bytes is not None and req_unaliased_sram > int(sram_budget_bytes):
                raise ValueError(
                    f"add_mixed_stratum_contraction_air unaliased SRAM ({req_unaliased_sram} B) exceeds sram_budget_bytes={sram_budget_bytes}"
                )
        else:
            eff_alias_sm = unpack_i4_tg and eff_sram_budget is not None and (req_unaliased_sram > eff_sram_budget)
        alias_sm = eff_alias_sm

        if unpack_i4_tg:
            sm_b0, sm_b1, sm_sa, sm_sb = f"@_mx_smb0_{name}", f"@_mx_smb1_{name}", f"@_mx_smsa_{name}", f"@_mx_smsb_{name}"
            lo_bk, lo_rel, lo_mode, tid_arg, tb1_al, epi_pred = 64, 1, 1, "i32 noundef %tid, ", "  %tB1_raw = alloca i8, i64 %tsz, align 8\n", "%epi_pre"
            if alias_sm and 2 * BN * 64 > BM * BN * 4:
                raise ValueError(f"Aliased TG scratch too small for BM={BM}, BN={BN}")
            sm_b_decl = "" if alias_sm else f"{sm_b0} = internal addrspace(3) global [{BN * 64} x i8] undef, align 16\n{sm_b1} = internal addrspace(3) global [{BN * 64} x i8] undef, align 16\n{sm_sa} = internal addrspace(3) global [{BM} x float] undef, align 16\n{sm_sb} = internal addrspace(3) global [{BN} x float] undef, align 16\n"
            if (BN * 8) % max_wg != 0:
                raise ValueError(f"BN*8={BN * 8} not divisible by wg={max_wg}")
            wpt = (BN * 8) // max_wg
            cpr = 8 // wpt
            cpr_sh = _log2_exact(cpr)

            def _unpack_stage(kb_var: str, buf_ptr: str, pfx: str) -> str:
                ul = [f"  br i1 %u_rok, label %{pfx}_ld, label %{pfx}_zero", f"{pfx}_ld:", f"  %{pfx}_kb_b = lshr i64 {kb_var}, 1", f"  %{pfx}_boff = add nuw i64 %u_bbase, %{pfx}_kb_b", f"  %{pfx}_bp8 = getelementptr inbounds i8, i8 addrspace(1)* %B_lo, i64 %{pfx}_boff", f"  %{pfx}_bp32 = bitcast i8 addrspace(1)* %{pfx}_bp8 to i32 addrspace(1)*"]
                for wi in range(wpt):
                    ul += [f"  %{pfx}_wp{wi} = getelementptr inbounds i32, i32 addrspace(1)* %{pfx}_bp32, i64 {wi}", f"  %{pfx}_w{wi} = load i32, i32 addrspace(1)* %{pfx}_wp{wi}, align 4"]
                    for g in range(2):
                        for j in range(4):
                            lsh, eid = 28 - (g * 4 + j) * 4, wi * 8 + g * 4 + j
                            ul += ([f"  %{pfx}_s{eid} = shl i32 %{pfx}_w{wi}, {lsh}", f"  %{pfx}_a{eid} = ashr i32 %{pfx}_s{eid}, 28"] if lsh > 0 else [f"  %{pfx}_a{eid} = ashr i32 %{pfx}_w{wi}, 28"]) + [f"  %{pfx}_t{eid} = trunc i32 %{pfx}_a{eid} to i8"]
                        b0, vg = wi * 8 + g * 4, wi * 2 + g
                        ul += [f"  %{pfx}_v{vg}a = insertelement <4 x i8> undef, i8 %{pfx}_t{b0}, i32 0", f"  %{pfx}_v{vg}b = insertelement <4 x i8> %{pfx}_v{vg}a, i8 %{pfx}_t{b0+1}, i32 1", f"  %{pfx}_v{vg}c = insertelement <4 x i8> %{pfx}_v{vg}b, i8 %{pfx}_t{b0+2}, i32 2", f"  %{pfx}_v{vg} = insertelement <4 x i8> %{pfx}_v{vg}c, i8 %{pfx}_t{b0+3}, i32 3", f"  %{pfx}_d{vg}o = add nuw i64 %u_dst_base, {vg * 4}", f"  %{pfx}_d{vg}p8 = getelementptr inbounds i8, i8 addrspace(3)* {buf_ptr}, i64 %{pfx}_d{vg}o", f"  %{pfx}_d{vg}p4 = bitcast i8 addrspace(3)* %{pfx}_d{vg}p8 to <4 x i8> addrspace(3)*", f"  store <4 x i8> %{pfx}_v{vg}, <4 x i8> addrspace(3)* %{pfx}_d{vg}p4, align 4"]
                ul += [f"  br label %{pfx}_done", f"{pfx}_zero:"]
                for vg in range(wpt * 2):
                    ul += [f"  %{pfx}_z{vg}o = add nuw i64 %u_dst_base, {vg * 4}", f"  %{pfx}_z{vg}p8 = getelementptr inbounds i8, i8 addrspace(3)* {buf_ptr}, i64 %{pfx}_z{vg}o", f"  %{pfx}_z{vg}p4 = bitcast i8 addrspace(3)* %{pfx}_z{vg}p8 to <4 x i8> addrspace(3)*", f"  store <4 x i8> zeroinitializer, <4 x i8> addrspace(3)* %{pfx}_z{vg}p4, align 4"]
                return "\n".join(ul + [f"  br label %{pfx}_done", f"{pfx}_done:"])

            u_setup = [f"  %u_r = lshr i32 %tid, {cpr_sh}", "  %u_rok = icmp ult i32 %u_r, %en", "  %u_r64 = zext i32 %u_r to i64", "  %u_dst_r = shl nuw i64 %u_r64, 6"]
            u_setup += ([f"  %u_ch = and i32 %tid, {cpr - 1}", "  %u_ch64 = zext i32 %u_ch to i64", f"  %u_src_co = mul nuw i64 %u_ch64, {wpt * 4}", f"  %u_dst_co = mul nuw i64 %u_ch64, {wpt * 8}", "  %u_dst_base = add nuw i64 %u_dst_r, %u_dst_co"] if cpr > 1 else ["  %u_src_co = add nuw i64 0, 0", "  %u_dst_base = add nuw i64 %u_dst_r, 0"])
            u_setup += ["  %u_gn = add nuw i64 %col0_64, %u_r64", f"  %u_brow = mul nuw i64 %u_gn, {bq_row_bytes}", "  %u_bbase = add nuw i64 %u_brow, %u_src_co"]
            if alias_sm or BM > max_wg or BN > max_wg:
                sc_ld, epi_sc = "  br label %lo_pre\nlo_pre:\n", "  %sap = getelementptr inbounds float, float addrspace(1)* %sA, i64 %gm\n  %sbp = getelementptr inbounds float, float addrspace(1)* %sB, i64 %gn\n  %sav = load float, float addrspace(1)* %sap, align 4\n  %sbv = load float, float addrspace(1)* %sbp, align 4"
            else:
                sc_ld = _emit_tg_scale_load_ir(BM, BN, "%em", "%en", "%sA", "%sB", sm_sa, sm_sb, pfx_a="sa", pfx_b="sb", next_lbl="lo_pre")
                epi_sc = f"  %sap = getelementptr inbounds [{BM} x float], [{BM} x float] addrspace(3)* {sm_sa}, i64 0, i64 %lr64\n  %sbp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_sb}, i64 0, i64 %lc64\n  %sav = load float, float addrspace(3)* %sap, align 4\n  %sbv = load float, float addrspace(3)* %sbp, align 4"
            smb_init = (f"  %smc_alias_b = getelementptr inbounds [{BM * BN} x float], [{BM * BN} x float] addrspace(3)* {sm_c}, i64 0, i64 0\n  %smb0_base = bitcast float addrspace(3)* %smc_alias_b to i8 addrspace(3)*\n  %smb1_base = getelementptr inbounds i8, i8 addrspace(3)* %smb0_base, i64 {BN * 64}") if alias_sm else f"  %smb0_base = getelementptr inbounds [{BN * 64} x i8], [{BN * 64} x i8] addrspace(3)* {sm_b0}, i64 0, i64 0\n  %smb1_base = getelementptr inbounds [{BN * 64} x i8], [{BN * 64} x i8] addrspace(3)* {sm_b1}, i64 0, i64 0"
            tg_run = "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32_v2"
            if (K_q // 64) == 1:
                kloop = f"{_unpack_stage('0', '%smb0_base', 'u0')}\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  %alo_p0 = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %alo_row_off\n{_ct_tensor_init('global', '%tA', '%alo_p0', '%eA_p', '%sA_p', tc_i8)}\n{_ct_run(tg_run, '%d_lo', '%tA_raw', '%tB_raw', '%clo_base', '%nt')}\n  br label %epi_pre"
            else:
                kloop = f"{_unpack_stage('0', '%smb0_base', 'up')}\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  br label %lo_kloop\nlo_kloop:\n  %kb = phi i32 [ 0, %up_done ], [ %kb_n, %lo_klatch ]\n  %kb_64 = zext i32 %kb to i64\n  %kb_step = lshr i32 %kb, 6\n  %par = and i32 %kb_step, 1\n  %is_p0 = icmp eq i32 %par, 0\n  %alo_off = add nuw i64 %alo_row_off, %kb_64\n  %alo_p = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %alo_off\n{_ct_tensor_init('global', '%tA', '%alo_p', '%eA_p', '%sA_p', tc_i8)}\n  %kb_n = add nuw i32 %kb, 64\n  %kb_n64 = zext i32 %kb_n to i64\n  %has_nx = icmp ult i32 %kb_n, {K_q}\n  br i1 %is_p0, label %mma_b0, label %mma_b1\nmma_b0:\n{_ct_run(tg_run, '%d_lo', '%tA_raw', '%tB_raw', '%clo_base', '%nt')}\n  br i1 %has_nx, label %upk_b1, label %epi_pre\nupk_b1:\n{_unpack_stage('%kb_n64', '%smb1_base', 'u1')}\n  br label %lo_klatch\nmma_b1:\n{_ct_run(tg_run, '%d_lo', '%tA_raw', '%tB1_raw', '%clo_base', '%nt')}\n  br i1 %has_nx, label %upk_b0, label %epi_pre\nupk_b0:\n{_unpack_stage('%kb_n64', '%smb0_base', 'u0')}\n  br label %lo_klatch\nlo_klatch:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  br label %lo_kloop"
            stratum1_ir = f"""{_ct_init(BM, BN, 64, '%clo_raw', dt_i8, dt_i8, dt_i32, '%nt', 0, 1, 1, 1)}
{_ct_desc_copy('%d_lo', desc_lo, 'dlo')}
{_ct_ptr('%clo_base', BM, BN, 64, '%clo_raw', -1, dt_i8, dt_i8, dt_i32, 0, 1, 1, 1)}
{_ct_num('%num_el', BM, BN, 64, '%clo_raw', dt_i8, dt_i8, '%nt', 0, 1, 1, 1)}
  br label %z_lo_hdr
{_emit_coop_zero_loop('z_lo_hdr', 'z_lo_body', '%entry', 'sc_ld_entry', BM, BN, 64, '%clo_raw', dt_i8, dt_i8, dt_i32)}
sc_ld_entry:
{sc_ld}  %alo_row_off = mul nuw i64 %row0_64, {K_q}
  store i32 64, i32* %eA0, align 4
  store i32 %em, i32* %eA1, align 4
  store i32 1, i32* %sA0, align 4
  store i32 {K_q}, i32* %sA1, align 4
{smb_init}
  store i32 64, i32* %eB0, align 4
  store i32 %en, i32* %eB1, align 4
  store i32 1, i32* %sB0, align 4
  store i32 64, i32* %sB1, align 4
{_ct_tensor_init('local', '%tB', '%smb0_base', '%eB_p', '%sB_p', tc_i8)}
  %tB1 = bitcast i8* %tB1_raw to %struct._tensor_t*
{_ct_tensor_init('local', '%tB1', '%smb1_base', '%eB_p', '%sB_p', tc_i8)}
{chr(10).join(u_setup)}
{kloop}
epi_pre:"""
        else:
            lo_bk, lo_rel, lo_mode, sm_b_decl, tid_arg, tb1_al, epi_pred = _BK_FULL, 0, 0, "", "", "", "%entry"
            epi_sc = "  %sap = getelementptr inbounds float, float addrspace(1)* %sA, i64 %gm\n  %sbp = getelementptr inbounds float, float addrspace(1)* %sB, i64 %gn\n  %sav = load float, float addrspace(1)* %sap, align 4\n  %sbv = load float, float addrspace(1)* %sbp, align 4"
            stratum1_ir = f"""  %alo_off = mul nuw i64 %row0_64, {K_q}
  %alo_p = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %alo_off
  store i32 {K_q}, i32* %eA0, align 4
  store i32 %em, i32* %eA1, align 4
  store i32 1, i32* %sA0, align 4
  store i32 {K_q}, i32* %sA1, align 4
{_ct_tensor_init('global', '%tA', '%alo_p', '%eA_p', '%sA_p', tc_i8)}
  %blo_off = mul nuw i64 %col0_64, {bq_row_bytes}
  %blo_p = getelementptr inbounds i8, i8 addrspace(1)* %B_lo, i64 %blo_off
  store i32 {K_q}, i32* %eB0, align 4
  store i32 %en, i32* %eB1, align 4
  store i32 1, i32* %sB0, align 4
  store i32 {K_q}, i32* %sB1, align 4
{_ct_tensor_init('global', '%tB', '%blo_p', '%eB_p', '%sB_p', tc_b)}
{_ct_init(BM, BN, lo_bk, '%clo_raw', dt_i8, dt_b, dt_i32, '%nt', 0, 1, lo_rel, lo_mode)}
{_ct_desc_copy('%d_lo', desc_lo, 'dlo')}
{_ct_ptr('%clo_base', BM, BN, lo_bk, '%clo_raw', -1, dt_i8, dt_b, dt_i32, 0, 1, lo_rel, lo_mode)}
{_ct_run(op_q, '%d_lo', '%tA_raw', '%tB_raw', '%clo_base', '%nt')}
  call void @air.wg.barrier(i32 2, i32 1) #15
{_ct_num('%num_el', BM, BN, lo_bk, '%clo_raw', dt_i8, dt_b, '%nt', 0, 1, lo_rel, lo_mode)}"""

        stratum0_ir = f"""  %ahi_off = mul nuw i64 %row0_64, {K_bf16}
  %ahi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %A_hi, i64 %ahi_off
  %ahi_i8 = bitcast bfloat addrspace(1)* %ahi_p to i8 addrspace(1)*
  store i32 {K_bf16}, i32* %eA0, align 4
  store i32 %em, i32* %eA1, align 4
  store i32 1, i32* %sA0, align 4
  store i32 {K_bf16}, i32* %sA1, align 4
{_ct_tensor_init('global', '%tA', '%ahi_i8', '%eA_p', '%sA_p', tc_bf16)}
  %bhi_off = mul nuw i64 %col0_64, {K_bf16}
  %bhi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %B_hi, i64 %bhi_off
  %bhi_i8 = bitcast bfloat addrspace(1)* %bhi_p to i8 addrspace(1)*
  store i32 {K_bf16}, i32* %eB0, align 4
  store i32 %en, i32* %eB1, align 4
  store i32 1, i32* %sB0, align 4
  store i32 {K_bf16}, i32* %sB1, align 4
{_ct_tensor_init('global', '%tB', '%bhi_i8', '%eB_p', '%sB_p', tc_bf16)}
{_ct_init(BM, BN, _BK_FULL, '%chi_raw', dt_bf16, dt_bf16, dt_f32, '%nt')}
{_ct_desc_copy('%d_hi', desc_hi, 'dhi')}
{_ct_ptr('%chi_base', BM, BN, _BK_FULL, '%chi_raw', -1, dt_bf16, dt_bf16, dt_f32)}
{_ct_run(_NAX_OP_RUN[('bf16', 'bf16')], '%d_hi', '%tA_raw', '%tB_raw', '%chi_base', '%nt')}
  %smc_base = getelementptr inbounds [{BM * BN} x float], [{BM * BN} x float] addrspace(3)* {sm_c}, i64 0, i64 0
  %smc_i8 = bitcast float addrspace(3)* %smc_base to i8 addrspace(3)*
{_emit_strided_tensor_2d('C', '%smc_i8', BN, BM, 1, BN, tc_f32, space='local')}
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_tg_f32({_ct_desc(BM, BN, _BK_FULL)}, i8* noundef nonnull %chi_raw, i8* noundef nonnull %tC_raw, i32 noundef 2, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12"""
        body_strata = f"{stratum1_ir}\n  call void @air.wg.barrier(i32 2, i32 1) #15\n{stratum0_ir}\n  call void @air.wg.barrier(i32 2, i32 1) #15" if alias_sm else f"{stratum0_ir}\n{stratum1_ir}"

        ir = f"""
{desc_hi} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BM}, i32 {BN}, i32 {_BK_FULL}, i8 0, i8 1, i8 0, i32 0 }}
{desc_lo} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BM}, i32 {BN}, i32 {lo_bk}, i8 0, i8 1, i8 {lo_rel}, i32 {lo_mode} }}
{sm_c} = internal addrspace(3) global [{BM * BN} x float] undef, align 16
{sm_b_decl}{_ct_sz_fn(sz_hi, BM, BN, _BK_FULL, 0, 1, 0, 0, dt_bf16, dt_bf16, dt_f32, sg_sh)}
{_ct_sz_fn(sz_lo, BM, BN, lo_bk, 0, 1, lo_rel, lo_mode, dt_i8, dt_b, dt_i32, sg_sh)}
define void @{name}(bfloat addrspace(1)* noundef "air-buffer-no-alias" %A_hi, bfloat addrspace(1)* noundef "air-buffer-no-alias" %B_hi, i8 addrspace(1)* noundef "air-buffer-no-alias" %A_lo, i8 addrspace(1)* noundef "air-buffer-no-alias" %B_lo, float addrspace(1)* noundef "air-buffer-no-alias" %sA, float addrspace(1)* noundef "air-buffer-no-alias" %sB, bfloat addrspace(1)* noundef "air-buffer-no-alias" %O, {tid_arg}<3 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %coord = alloca [2 x i32], align 4
{_emit_strided_allocas('A', 'B', 'C')}
  %d_hi = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %d_lo = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %tsz = tail call i64 @mesh_tensor_size() #9
  %tA_raw = alloca i8, i64 %tsz, align 8
  %tB_raw = alloca i8, i64 %tsz, align 8
{tb1_al}  %tC_raw = alloca i8, i64 %tsz, align 8
  %hsz = tail call i64 {sz_hi}() #9
  %chi_raw = alloca i8, i64 %hsz, align 4
  %lsz = tail call i64 {sz_lo}() #9
  %clo_raw = alloca i8, i64 %lsz, align 4
  %gx = extractelement <3 x i32> %group, i64 0
  %gy = extractelement <3 x i32> %group, i64 1
  %row0 = shl nuw i32 %gx, {bm_sh}
  %col0 = shl nuw i32 %gy, {bn_sh}
  %row0_64 = zext i32 %row0 to i64
  %col0_64 = zext i32 %col0 to i64
{_emit_clamp_ext(M, N, BM, BN, m_var='%em', n_var='%en', lt_m='%lt_m', lt_n='%lt_n')}  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sgsz, {sg_sh}
{_emit_tensor_meta_setup('A', None, None)}
{_emit_tensor_meta_setup('B', None, None)}
{body_strata}
{_emit_coord_ptrs()}
  br label %epi_hdr
epi_hdr:
  %i = phi i16 [ 0, {epi_pred} ], [ %i_n, %epi_latch ]
  %done = icmp eq i16 %i, %num_el
  br i1 %done, label %exit, label %epi_body
epi_body:
{_ct_valid('%ok', BM, BN, lo_bk, '%clo_raw', '%i', dt_i8, dt_b, dt_i32, '%nt', 0, 1, lo_rel, lo_mode)}
  br i1 %ok, label %epi_val, label %epi_latch
epi_val:
{_ct_coord(BM, BN, lo_bk, '%clo_raw', '%i', '%coord_i8', dt_i32, '%nt', dt_i8, dt_b, dt_i32, 0, 1, lo_rel, lo_mode)}
  %lc = load i32, i32* %coord_0, align 4
  %lr = load i32, i32* %coord_1, align 4
  %mok = icmp ult i32 %lr, %em
  %nok = icmp ult i32 %lc, %en
  %inb = and i1 %mok, %nok
  br i1 %inb, label %epi_st, label %epi_latch
epi_st:
  %lr64 = zext i32 %lr to i64
  %lc64 = zext i32 %lc to i64
{_ct_ptr('%cp', BM, BN, lo_bk, '%clo_raw', '%i', dt_i8, dt_b, dt_i32, 0, 1, lo_rel, lo_mode)}
  %cp_i = bitcast i8* %cp to i32*
  %ci = load i32, i32* %cp_i, align 4
  %cf_lo = call fast float @air.convert.f.f32.s.i32(i32 %ci) #11
  %gm = add nuw i64 %row0_64, %lr64
  %gn = add nuw i64 %col0_64, %lc64
{epi_sc}
  %sab = fmul fast float %sav, %sbv
  %lo_sc = fmul fast float %cf_lo, %sab
  %sm_row = shl nuw i64 %lr64, {bn_sh}
  %sm_idx = or i64 %sm_row, %lc64
  %sm_p = getelementptr inbounds [{BM * BN} x float], [{BM * BN} x float] addrspace(3)* {sm_c}, i64 0, i64 %sm_idx
  %hi_v = load float, float addrspace(3)* %sm_p, align 4
  %sum_v = fadd fast float %hi_v, %lo_sc
  %fin_v = fmul fast float %sum_v, {scale_hex}
  %out_bf = fptrunc float %fin_v to bfloat
  %om = mul nuw i64 %gm, {N}
  %oi = add nuw i64 %om, %gn
  %op = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %oi
  store bfloat %out_bf, bfloat addrspace(1)* %op, align 2
  br label %epi_latch
epi_latch:
  %i_n = add nuw i16 %i, 1
  br label %epi_hdr, !llvm.loop !99
exit:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, max_wg), ir)

    def add_mixed_stratum_ks4_air(
        self, name: str, M: int, N: int, K_bf16: int, K_q: int, *,
        q_bits: int = 8, scale: float = 1.0, sram_budget_bytes: Optional[int] = None, plan: Any = None,
    ) -> AirKernelSpec:
        """4-SG in-TG 32x32 Split-K NAX mixed-stratum (BF16 + INT8/INT4) contraction."""
        kind = "air_7b_mixed_tid_u3"
        if name in self._seen:
            return AirKernelSpec(name, kind, 128)
        if q_bits not in (4, 8):
            raise ValueError(f"add_mixed_stratum_ks4_air requires q_bits in (4, 8), got q_bits={q_bits}")
        if q_bits == 4 and self.cap.abi_version < 2:
            raise ValueError(
                f"add_mixed_stratum_ks4_air with q_bits=4 requires TensorOps ABI v2 "
                f"(cap={self.cap.key!r} has abi_version={self.cap.abi_version}); "
                "refusing to silently emit an i8 kernel with bq_row_bytes=K_q"
            )
        if plan is not None and (int(plan.bm) != 32 or int(plan.bn) != 32 or int(plan.num_subgroups) != 4 or int(plan.split_factor) != 4):
            raise ValueError(
                f"add_mixed_stratum_ks4_air requires plan (32,32,nsg=4,split=4), got ({plan.bm},{plan.bn},nsg={plan.num_subgroups},split={plan.split_factor})"
            )
        if K_q < 256 or (K_q % 64) != 0:
            raise ValueError(f"add_mixed_stratum_ks4_air requires K_q>=256, K_q%64==0, got K_q={K_q}")
        if sram_budget_bytes is not None:
            req_sram = 4096 * 4 + 64 * 4 + (1024 * 4 if K_bf16 > 0 else 0)
            if req_sram > int(sram_budget_bytes):
                raise ValueError(
                    f"add_mixed_stratum_ks4_air required TG SRAM ({req_sram} B) exceeds sram_budget_bytes={sram_budget_bytes}"
                )
        b_is_i4 = q_bits == 4
        k_len_val, k_split_ir = _emit_k_split4_ir(K_q)
        bq_row_bytes = (K_q // 2) if b_is_i4 else K_q
        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_bf16, dt_f32, dt_i8, dt_i32 = dc["bf16"], dc["f32"], dc["i8"], dc["i32"]
        dt_b, tc_bf16, tc_i8 = (dc["i4"] if b_is_i4 else dt_i8), tdc["bf16"], tdc["i8"]
        tc_b, op_q = (tdc["i4"] if b_is_i4 else tc_i8), _NAX_OP_RUN[("i8", "i4") if b_is_i4 else ("i8", "i8")]
        scale_hex, has_scale = _f32_llvm_hex(float(scale)), (abs(float(scale) - 1.0) > 1e-12)
        desc_g, sz_lo, sz_hi, sm_red, sm_hi, sm_sa, sm_sb = (f"@_mxk4_{x}_{name}" for x in ("d", "szl", "szh", "red", "hi", "sa", "sb"))
        wk_off_ir = "  %wk_off = lshr i64 %k_off, 1\n" if b_is_i4 else "  %wk_off = add nuw i64 %k_off, 0\n"
        hi_sz_def = f"{_ct_sz_fn(sz_hi, 32, 32, _BK_FULL, 0, 1, 0, 0, dt_bf16, dt_bf16, dt_f32)}\n{sm_hi} = internal addrspace(3) global [1024 x float] undef, align 16\n" if K_bf16 > 0 else ""
        hi_run_ir = (
            f"  %is_sg0 = icmp eq i32 %sg, 0\n  br i1 %is_sg0, label %hi_run, label %reduce\nhi_run:\n"
            f"  %hsz = tail call i64 {sz_hi}() #9\n  %h_raw = alloca i8, i64 %hsz, align 4\n"
            f"  %ahi_row = mul nuw i64 %row0_64, {K_bf16}\n  %ahi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %A_hi, i64 %ahi_row\n  %ahi_i8 = bitcast bfloat addrspace(1)* %ahi_p to i8 addrspace(1)*\n"
            f"  store i32 {K_bf16}, i32* %eA0, align 4\n  store i32 %s_rows, i32* %eA1, align 4\n  store i32 1, i32* %sA0, align 4\n  store i32 {K_bf16}, i32* %sA1, align 4\n"
            f"{_ct_tensor_init('global', '%tA', '%ahi_i8', '%eA_p', '%sA_p', tc_bf16)}\n"
            f"  %bhi_row = mul nuw i64 %col0_64, {K_bf16}\n  %bhi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %B_hi, i64 %bhi_row\n  %bhi_i8 = bitcast bfloat addrspace(1)* %bhi_p to i8 addrspace(1)*\n"
            f"  store i32 {K_bf16}, i32* %eB0, align 4\n  store i32 %s_cols, i32* %eB1, align 4\n  store i32 1, i32* %sB0, align 4\n  store i32 {K_bf16}, i32* %sB1, align 4\n"
            f"{_ct_tensor_init('global', '%tB', '%bhi_i8', '%eB_p', '%sB_p', tc_bf16)}\n"
            f"{_ct_init(32, 32, _BK_FULL, '%h_raw', dt_bf16, dt_bf16, dt_f32, '%sgsz')}\n"
            f"{_ct_ptr('%h_base', 32, 32, _BK_FULL, '%h_raw', -1, dt_bf16, dt_bf16, dt_f32)}\n"
            f"{_ct_run(_NAX_OP_RUN[('bf16', 'bf16')], '%desc', '%tA_raw', '%tB_raw', '%h_base', '%sgsz')}\n"
            f"{_ct_num('%hi_nel', 32, 32, _BK_FULL, '%h_raw', dt_bf16, dt_bf16, '%sgsz')}\n"
            f"{_emit_ks4_scatter_loop('%hi_run', 'reduce', sm_hi, 'float', dt_bf16, dt_bf16, dt_f32, dt_i32, raw='%h_raw', pfx='hi', sm_len=1024, use_sg_base=False)}\n"
        ) if K_bf16 > 0 else "  br label %reduce\n"

        epi_lines = [f"  %row_ok = icmp ult i32 %rg, {M}", "  br i1 %row_ok, label %epi_row, label %epi_done", "epi_row:", "  %r_loc64 = zext i32 %r_loc to i64", f"  %sap = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sa}, i64 0, i64 %r_loc64", "  %sa_v = load float, float addrspace(3)* %sap, align 4"]
        for j in range(8):
            p = f"e{j}"
            epi_lines += [f"  %{p}_lc = add nuw i32 %col_base, {j}", f"  %{p}_cg = add nuw i32 %col0, %{p}_lc", f"  %{p}_cok = icmp ult i32 %{p}_cg, {N}", f"  br i1 %{p}_cok, label %{p}_do, label %{p}_nx", f"{p}_do:", f"  %{p}_idx = or i32 %r_sh5, %{p}_lc", f"  %{p}_i0 = zext i32 %{p}_idx to i64", f"  %{p}_i1 = add nuw i64 %{p}_i0, 1024", f"  %{p}_i2 = add nuw i64 %{p}_i0, 2048", f"  %{p}_i3 = add nuw i64 %{p}_i0, 3072"]
            epi_lines += [f"  %{p}_p{q} = getelementptr inbounds [4096 x i32], [4096 x i32] addrspace(3)* {sm_red}, i64 0, i64 %{p}_i{q}\n  %{p}_v{q} = load i32, i32 addrspace(3)* %{p}_p{q}, align 4" for q in range(4)]
            epi_lines += [f"  %{p}_s01 = add i32 %{p}_v0, %{p}_v1", f"  %{p}_s23 = add i32 %{p}_v2, %{p}_v3", f"  %{p}_tot = add i32 %{p}_s01, %{p}_s23", f"  %{p}_qf = call fast float @air.convert.f.f32.s.i32(i32 %{p}_tot) #11", f"  %{p}_lc64 = zext i32 %{p}_lc to i64", f"  %{p}_sbp = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sb}, i64 0, i64 %{p}_lc64", f"  %{p}_sbv = load float, float addrspace(3)* %{p}_sbp, align 4", f"  %{p}_m0 = fmul fast float %{p}_qf, %sa_v", f"  %{p}_qsc = fmul fast float %{p}_m0, %{p}_sbv"]
            epi_lines += ([f"  %{p}_hp = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* {sm_hi}, i64 0, i64 %{p}_i0", f"  %{p}_hv = load float, float addrspace(3)* %{p}_hp, align 4", f"  %{p}_sum = fadd fast float %{p}_qsc, %{p}_hv"] if K_bf16 > 0 else [f"  %{p}_sum = fadd fast float %{p}_qsc, 0.000000e+00"])
            epi_lines += [f"  %{p}_fin = {'fmul fast float %' + p + '_sum, ' + scale_hex if has_scale else 'fadd fast float %' + p + '_sum, 0.000000e+00'}", f"  %{p}_bf = fptrunc float %{p}_fin to bfloat", f"  %{p}_cg64 = zext i32 %{p}_cg to i64", f"  %{p}_oi = add nuw i64 %y_row_base, %{p}_cg64", f"  %{p}_op = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %{p}_oi", f"  store bfloat %{p}_bf, bfloat addrspace(1)* %{p}_op, align 2", f"  br label %{p}_nx", f"{p}_nx:"]
        epi_lines.append("  br label %epi_done")

        ir = f"""
{desc_g} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 32, i32 32, i32 {_BK_FULL}, i8 0, i8 1, i8 0, i32 0 }}
{sm_red} = internal addrspace(3) global [4096 x i32] undef, align 16
{sm_sa} = internal addrspace(3) global [32 x float] undef, align 16
{sm_sb} = internal addrspace(3) global [32 x float] undef, align 16
{hi_sz_def}{_ct_sz_fn(sz_lo, 32, 32, _BK_FULL, 0, 1, 0, 0, dt_i8, dt_b, dt_i32)}
define void @{name}(bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A_hi, bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B_hi, i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A_lo, i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B_lo, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %sA, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %sB, bfloat addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %O, i32 noundef %tid, <3 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %coord = alloca [2 x i32], align 4
{_emit_strided_allocas('A', 'B')}
  %desc = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %tsz = tail call i64 @mesh_tensor_size() #9
  %tA_raw = alloca i8, i64 %tsz, align 8
  %tB_raw = alloca i8, i64 %tsz, align 8
  %csz = tail call i64 {sz_lo}() #9
  %c_raw = alloca i8, i64 %csz, align 4
  %gx = extractelement <3 x i32> %group, i64 0
  %row0 = shl i32 %gx, 5
  %gy = extractelement <3 x i32> %group, i64 1
  %col0 = shl i32 %gy, 5
  %sg = lshr i32 %tid, 5
{_emit_clamp_ext(M, N, 32, 32)}{_emit_tg_scale_load_ir(32, 32, '%s_rows', '%s_cols', '%sA', '%sB', sm_sa, sm_sb, pfx_a='sa', pfx_b='sb')}  %sg64 = zext i32 %sg to i64
{k_split_ir}{wk_off_ir}  %row0_64 = zext i32 %row0 to i64
  %col0_64 = zext i32 %col0 to i64
  %x_row = mul nuw i64 %row0_64, {K_q}
  %x_off = add nuw i64 %x_row, %k_off
  %x_i8 = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %x_off
{_emit_strided_tensor_2d('A', '%x_i8', k_len_val, '%s_rows', 1, K_q, tc_i8)}
  %w_row = mul nuw i64 %col0_64, {bq_row_bytes}
  %w_off = add nuw i64 %w_row, %wk_off
  %w_i8 = getelementptr inbounds i8, i8 addrspace(1)* %B_lo, i64 %w_off
{_emit_strided_tensor_2d('B', '%w_i8', k_len_val, '%s_cols', 1, K_q, tc_b)}
  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
{_ct_init(32, 32, _BK_FULL, '%c_raw', dt_i8, dt_b, dt_i32, '%sgsz')}
{_ct_desc_copy('%desc', desc_g, 'desc')}
{_ct_ptr('%c_base', 32, 32, _BK_FULL, '%c_raw', -1, dt_i8, dt_b, dt_i32)}
{_ct_run(op_q, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%sgsz')}
  %sg_base = shl nuw i32 %sg, 10
{_emit_coord_ptrs()}
{_ct_num('%sc_nel', 32, 32, _BK_FULL, '%c_raw', dt_i8, dt_b, '%sgsz')}
{_emit_ks4_scatter_loop('%do_mm', 'after_lo', sm_red, 'i32', dt_i8, dt_b, dt_i32, dt_i32)}
after_lo:
{hi_run_ir}reduce:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %r_loc = lshr i32 %tid, 2
  %c_grp = and i32 %tid, 3
  %col_base = shl nuw i32 %c_grp, 3
  %r_sh5 = shl nuw i32 %r_loc, 5
  %rg = add nuw i32 %row0, %r_loc
  %rg64 = zext i32 %rg to i64
  %y_row_base = mul nuw i64 %rg64, {N}
{chr(10).join(epi_lines)}
epi_done:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, 128), ir)

    @staticmethod
    def _lower_tensorops_abi_v2_to_v1(body: str) -> str:
        """Exact mechanical IR lowering pass from macOS 27.0 TensorOps ABI v2 to macOS 26.5 ABI v1."""
        body = re.sub(
            r"@__tensorops_impl_matmul2d_op_cooperative_tensor_(load_dv_b16|store_dv_b16|store_tg_f32)\(i32 noundef 2, ([^)]+?), i32 noundef -?\d+, (i32 noundef %[A-Za-z0-9_]+)\)",
            r"@__tensorops_impl_matmul2d_op_cooperative_destination_tensor_\1(\2, \3)", body,
        )
        body = body.replace(
            "@__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, ",
            "@__tensorops_impl_matmul2d_op_cooperative_destination_data_size(",
        )
        body = re.sub(
            r"@__tensorops_impl_matmul2d_op_cooperative_tensor_(init|num_elements|get_element_pointer|is_valid_element|get_coordinate)\(i32 noundef 2, ",
            r"@__tensorops_impl_matmul2d_op_cooperative_destination_tensor_\1(", body,
        )
        return re.sub(
            r"@__tensorops_impl_matmul2d_op_run_cooperative_([a-z0-9_]+)_v2\(([^,]+), ([^,]+), i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -?\d+, i32 noundef -?\d+, ([^,]+), i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -?\d+, i32 noundef -?\d+, ([^,]+), ([^)]+)\)",
            r"@__tensorops_impl_matmul2d_op_run_cooperative_\1(\2, \3, i32 noundef 2, \4, i32 noundef 2, \5, \6)", body,
        )

    def build_ir(self) -> str:
        c = self.cap
        sdk_maj, sdk_min = c.sdk_version
        air_maj, air_min, air_pat = c.air_version
        mtl_maj, mtl_min, mtl_pat = c.metal_language_version

        v1 = c.abi_version == 1
        pfx = "cooperative_destination_tensor_" if v1 else "cooperative_tensor_"
        p0 = "" if v1 else "i32 noundef, "
        d7 = f"{p0}i32, i32, i32, i8, i8, i8, i32"
        sfx = ' local_unnamed_addr #7 section "air.externally_defined"'
        run_sig = '(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20), i8* noundef, i32 noundef, ' + (
            'i8* noundef, i32 noundef, i8* noundef, i32 noundef)' if v1 else ', '.join(['i32 noundef'] * 5) + ', i8* noundef, ' + ', '.join(['i32 noundef'] * 6) + ', i8* noundef, i32 noundef)'
        )
        run_ops = ("dv_i8_dv_i8_i32", "dv_i8_tg_i8_i32", "dv_b16_dv_b16_f32", "dv_b16_tg_b16_f32") + (() if v1 else ("dv_i8_dv_i4_i32",))
        tensorops_decls = "\n".join([
            f"declare i64 @__tensorops_impl_matmul2d_op_{'cooperative_destination_data_size' if v1 else 'cooperative_tensor_data_size'}({d7}, i32 noundef, i32 noundef, i32 noundef, i32 noundef){sfx}",
            f"declare void @__tensorops_impl_matmul2d_op_{pfx}init({d7}, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef){sfx}",
            f"declare i8* @__tensorops_impl_matmul2d_op_{pfx}get_element_pointer({d7}, i8* noundef, i16 noundef zeroext, i32 noundef, i32 noundef, i32 noundef){sfx}",
            f"declare zeroext i16 @__tensorops_impl_matmul2d_op_{pfx}num_elements({d7}, i8* noundef, i32 noundef, i32 noundef, i32 noundef){sfx}",
            f"declare zeroext i1 @__tensorops_impl_matmul2d_op_{pfx}is_valid_element({d7}, i8* noundef, i16 noundef zeroext, i32 noundef, i32 noundef, i32 noundef, i32 noundef){sfx}",
            f"declare void @__tensorops_impl_matmul2d_op_{pfx}get_coordinate({d7}, i8* noundef, i16 noundef zeroext, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef){sfx}",
            f"declare void @__tensorops_impl_matmul2d_op_{pfx}load_dv_b16({d7}, i8* noundef, i8* noundef, {', '.join(['i32 noundef'] * (5 if v1 else 6))}){sfx}",
            f"declare void @__tensorops_impl_matmul2d_op_{pfx}store_dv_b16({d7}, i8* noundef, i8* noundef, {', '.join(['i32 noundef'] * (4 if v1 else 5))}){sfx}",
            f"declare void @__tensorops_impl_matmul2d_op_{pfx}store_tg_f32({d7}, i8* noundef, i8* noundef, {', '.join(['i32 noundef'] * (4 if v1 else 5))}){sfx}",
            *(f"declare void @__tensorops_impl_matmul2d_op_run_cooperative_{op}{'' if v1 else '_v2'}{run_sig}{sfx}" for op in run_ops),
        ])

        header = f"""source_filename = "{self.module_name}"
target datalayout = "{c.datalayout}"
target triple = "{c.target_triple}"

%"struct.mpp::tensor_ops::matmul2d_descriptor" = type {{ i32, i32, i32, i8, i8, i8, i32 }}
%struct._tensor_t = type opaque

declare void @llvm.memcpy.p0i8.p0i8.i64(i8* noalias nocapture writeonly, i8* noalias nocapture readonly, i64, i1 immarg) #8
declare i16 @air.get_descriptor_size_tensor(i16, i16) local_unnamed_addr #4
declare i32 @air.get_simdgroup_size.i32() local_unnamed_addr #4
declare float @air.convert.f.f32.s.i32(i32) local_unnamed_addr #4
declare <4 x float> @air.convert.f.v4f32.s.v4i8(<4 x i8>) local_unnamed_addr #4
declare <4 x float> @air.convert.f.v4f32.s.v4i32(<4 x i32>) local_unnamed_addr #4
declare float @air.fma.f32(float, float, float) local_unnamed_addr #4
declare <4 x float> @air.fma.v4f32(<4 x float>, <4 x float>, <4 x float>) local_unnamed_addr #4
declare i8 @air.convert.s.i8.f.f32(float) local_unnamed_addr #4
declare float @air.fast_rsqrt.f32(float) local_unnamed_addr #4
declare float @air.fast_exp.f32(float) local_unnamed_addr #4
declare float @air.fast_exp2.f32(float) local_unnamed_addr #4
declare float @air.fast_log.f32(float) local_unnamed_addr #4
declare float @air.fast_tanh.f32(float) local_unnamed_addr #4
declare float @air.fast_fabs.f32(float) local_unnamed_addr #4
declare float @air.fast_fmax.f32(float, float) local_unnamed_addr #4
declare float @air.fast_rint.f32(float) local_unnamed_addr #4
declare float @air.fast_clamp.f32(float, float, float) local_unnamed_addr #4
declare float @air.simd_sum.f32(float) local_unnamed_addr #15
declare float @air.simd_max.f32(float) local_unnamed_addr #15
declare float @air.simd_shuffle_xor.f32(float, i16) local_unnamed_addr #15
declare void @air.wg.barrier(i32, i32) local_unnamed_addr #15
declare i16 @air.load.system_coherent.volatile.i16.p1i16(i16 addrspace(1)* noundef) local_unnamed_addr #9
declare i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef) local_unnamed_addr #9
declare i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef) local_unnamed_addr #9
declare void @air.store.system_coherent.volatile.i16.p1i16(i16, i16 addrspace(1)* noundef) local_unnamed_addr #9
declare void @air.store.system_coherent.volatile.i32.p1i32(i32, i32 addrspace(1)* noundef) local_unnamed_addr #9
declare void @air.store.system_coherent.volatile.i64.p1i64(i64, i64 addrspace(1)* noundef) local_unnamed_addr #9
declare void @air.atomic.fence(i32, i32, i32) local_unnamed_addr #9
declare i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture, i32, i32, i32, i1) local_unnamed_addr #9
declare void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture, i32, i32, i32, i1) local_unnamed_addr #9
declare <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float) local_unnamed_addr #15
declare <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p1bf16(bfloat addrspace(1)* nocapture readonly, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #17
declare <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p3bf16(bfloat addrspace(3)* nocapture readonly, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #17
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64f32(<64 x bfloat>, <64 x bfloat>, <64 x float>) local_unnamed_addr #15
declare void @air.simdgroup_matrix_8x8_store.v64bf16.p1bf16(<64 x bfloat>, bfloat addrspace(1)* nocapture writeonly, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #18
declare void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float>, float addrspace(3)* nocapture writeonly, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #18
declare void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture writeonly, i16, i8 addrspace(1)* readnone, i8* nocapture readonly, i8* nocapture readonly, i8) local_unnamed_addr #6
declare void @air.init_strided_private_tensor.i32.local(%struct._tensor_t* nocapture writeonly, i16, i8 addrspace(3)* readnone, i8* nocapture readonly, i8* nocapture readonly, i8) local_unnamed_addr #6
declare void @air.slice_private_tensor_private_tensor.s.i32(%struct._tensor_t* nocapture writeonly, %struct._tensor_t* nocapture readonly, i16, i8* nocapture readonly, i8* nocapture readonly) local_unnamed_addr #6
{tensorops_decls}

define linkonce_odr hidden i64 @mesh_tensor_size() local_unnamed_addr #2 {{
  %s = tail call i16 @air.get_descriptor_size_tensor(i16 2, i16 4) #11
  %z = zext i16 %s to i64
  ret i64 %z
}}
"""
        _TY_META = {"bfloat": (2, "bfloat"), "half": (2, "half"), "float": (4, "float"), "i32": (4, "int"), "i64": (8, "ulong"), "i8": (1, "char"), "u8": (1, "uchar"), "i16": (2, "short")}
        _SYS_META = {
            "lane": ("i32", "air.thread_index_in_simdgroup", "uint"),
            "sg": ("i32", "air.simdgroup_index_in_threadgroup", "uint"),
            "tid": ("i32", "air.thread_index_in_threadgroup", "uint"),
            "group_u1": ("i32", "air.threadgroup_position_in_grid", "uint"),
            "group_u2": ("<2 x i32>", "air.threadgroup_position_in_grid", "uint2"),
            "group_u3": ("<3 x i32>", "air.threadgroup_position_in_grid", "uint3"),
            "gid_u1": ("i32", "air.thread_position_in_grid", "uint"),
            "gid_u2": ("<2 x i32>", "air.thread_position_in_grid", "uint2"),
        }
        _SCHEMAS: Dict[str, Tuple[Tuple[str, str, str], ...]] = {
            "gemm_i8": (("buf_r", "i8", "X"), ("buf_r", "u8", "W"), ("buf_r", "float", "SX"), ("buf_r", "float", "SW"), ("buf_rw", "bfloat", "Y"), ("tid", "", "tid"), ("group_u2", "", "group")),
            "gemm_i8_sc": (("buf_r", "i8", "X"), ("buf_r", "u8", "W"), ("buf_r", "float", "SX"), ("buf_r", "float", "SW"), ("buf_rw", "bfloat", "Y"), ("const_f32", "float", "SC"), ("tid", "", "tid"), ("group_u2", "", "group")),
            "gemm_bf16": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_rw", "bfloat", "Y"), ("group_u2", "", "group")),
            "gemm_bf16_sc": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_rw", "bfloat", "Y"), ("const_f32", "float", "SC"), ("group_u2", "", "group")),
            "gemm_bf16_ks4": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_rw", "bfloat", "Y"), ("tid", "", "tid"), ("group_u2", "", "group")),
            "gemm_bf16_ks4_sc": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_rw", "bfloat", "Y"), ("const_f32", "float", "SC"), ("tid", "", "tid"), ("group_u2", "", "group")),
            "air_4b_tid_u3": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_r", "bfloat", "B2"), ("buf_rw", "bfloat", "O"), ("tid", "", "tid"), ("group_u3", "", "group")),
            "air_5b_lse_tid_u3": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_r", "bfloat", "B2"), ("buf_rw", "bfloat", "O"), ("buf_w", "float", "LSE"), ("tid", "", "tid"), ("group_u3", "", "group")),
            "air_5b_skv_tid_u3": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_r", "bfloat", "B2"), ("buf_w", "float", "O"), ("buf_w", "float", "LSE"), ("tid", "", "tid"), ("group_u3", "", "group")),
            "air_6b_qattn_tid_u3": (("buf_r", "i8", "Q"), ("buf_r", "i8", "K"), ("buf_r", "bfloat", "B2"), ("buf_r", "float", "sQ"), ("buf_r", "float", "sK"), ("buf_rw", "bfloat", "O"), ("tid", "", "tid"), ("group_u3", "", "group")),
            "air_7b_mixed_u3": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_r", "i8", "A_lo"), ("buf_r", "i8", "B_lo"), ("buf_r", "float", "sA"), ("buf_r", "float", "sB"), ("buf_rw", "bfloat", "O"), ("group_u3", "", "group")),
            "air_7b_mixed_tid_u3": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_r", "i8", "A_lo"), ("buf_r", "i8", "B_lo"), ("buf_r", "float", "sA"), ("buf_r", "float", "sB"), ("buf_rw", "bfloat", "O"), ("tid", "", "tid"), ("group_u3", "", "group")),
            "air_7b_qattn_skv_tid_u3": (("buf_r", "i8", "Q"), ("buf_r", "i8", "K"), ("buf_r", "bfloat", "B2"), ("buf_r", "float", "sQ"), ("buf_r", "float", "sK"), ("buf_w", "float", "O"), ("buf_w", "float", "LSE"), ("tid", "", "tid"), ("group_u3", "", "group")),
            "air_3b_skv_red_tid_u2": (("buf_r", "float", "A"), ("buf_r", "float", "B"), ("buf_w", "bfloat", "O"), ("tid", "", "tid"), ("group_u2", "", "group")),
        }

        k_meta_ids: List[str] = []
        k_meta_defs: List[str] = []
        schema_cache: Dict[Tuple[Tuple[str, str, str], ...], Tuple[str, str]] = {}
        mid = 400
        for sp in self._specs:
            args_schema = tuple(sp.dyn_args) if sp.kind == "air_dyn" else _SCHEMAS[sp.kind]
            cached = schema_cache.get(args_schema)
            if cached is None:
                sig_parts, arg_ids, buf_loc = [], [], 0
                for a_idx, (ak, aty, anm) in enumerate(args_schema):
                    aid = mid; mid += 1; arg_ids.append(f"!{aid}")
                    if ak in ("buf_r", "buf_w", "buf_rw"):
                        sz, mty = _TY_META[aty]
                        ir_ty = "i8" if aty == "u8" else aty
                        acc = "air.read" if ak == "buf_r" else ("air.read_write" if ak == "buf_rw" else "air.write")
                        sig_parts.append(f"{ir_ty} addrspace(1)*")
                        k_meta_defs.append(f'!{aid} = !{{i32 {a_idx}, !"air.buffer", !"air.location_index", i32 {buf_loc}, i32 1, !"{acc}", !"air.address_space", i32 1, !"air.arg_type_size", i32 {sz}, !"air.arg_type_align_size", i32 {sz}, !"air.arg_type_name", !"{mty}", !"air.arg_name", !"{anm}"}}')
                        buf_loc += 1
                    elif ak == "const_f32":
                        sig_parts.append("float addrspace(2)*")
                        k_meta_defs.append(f'!{aid} = !{{i32 {a_idx}, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 {buf_loc}, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"{anm}"}}')
                        buf_loc += 1
                    else:
                        ir_ty, air_attr, mty = _SYS_META[ak]
                        sig_parts.append(ir_ty)
                        k_meta_defs.append(f'!{aid} = !{{i32 {a_idx}, !"{air_attr}", !"air.arg_type_name", !"{mty}", !"air.arg_name", !"{anm}"}}')
                al_id = mid; mid += 1
                k_meta_defs.append(f'!{al_id} = !{{{", ".join(arg_ids)}}}')
                cached = (f"void ({', '.join(sig_parts)})*", f"!{al_id}")
                schema_cache[args_schema] = cached
            sig, arg_md = cached
            k_meta_ids.append(f"!{mid}")
            k_meta_defs += [f"!{mid} = !{{{sig} @{sp.name}, !10, {arg_md}, !{mid+1}}}", f'!{mid+1} = !{{!"air.max_work_group_size", i32 {sp.max_wg_size}}}']
            mid += 2

        footer = f"""
attributes #0 = {{ convergent nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }}
attributes #2 = {{ mustprogress nofree nosync readnone speculatable willreturn "deferred-static-alloca-size" }}
attributes #4 = {{ mustprogress nofree nosync nounwind readnone willreturn }}
attributes #6 = {{ argmemonly mustprogress nounwind willreturn }}
attributes #7 = {{ convergent "approx-func-fp-math"="true" "frame-pointer"="all" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }}
attributes #8 = {{ argmemonly mustprogress nofree nounwind willreturn }}
attributes #9 = {{ nounwind }}
attributes #10 = {{ argmemonly nounwind willreturn }}
attributes #11 = {{ nounwind readnone willreturn }}
attributes #12 = {{ convergent nobuiltin nounwind "no-builtins" }}
attributes #15 = {{ convergent nounwind willreturn }}
attributes #16 = {{ convergent nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="2048" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }}
attributes #17 = {{ convergent nounwind readonly willreturn }}
attributes #18 = {{ convergent nounwind willreturn writeonly }}

!llvm.module.flags = !{{!0, !1, !2, !3, !4, !5, !6, !7, !8}}
!air.kernel = !{{{", ".join(k_meta_ids)}}}
!air.compile_options = !{{!18, !19, !20}}
!llvm.ident = !{{!21}}
!air.version = !{{!22}}
!air.language_version = !{{!23}}

!0 = !{{i32 2, !"SDK Version", [2 x i32] [i32 {sdk_maj}, i32 {sdk_min}]}}
!1 = !{{i32 1, !"wchar_size", i32 4}}
!2 = !{{i32 7, !"frame-pointer", i32 2}}
!3 = !{{i32 7, !"air.max_device_buffers", i32 31}}
!4 = !{{i32 7, !"air.max_constant_buffers", i32 31}}
!5 = !{{i32 7, !"air.max_threadgroup_buffers", i32 31}}
!6 = !{{i32 7, !"air.max_textures", i32 128}}
!7 = !{{i32 7, !"air.max_read_write_textures", i32 8}}
!8 = !{{i32 7, !"air.max_samplers", i32 16}}
!10 = !{{}}
!18 = !{{!"air.compile.denorms_disable"}}
!19 = !{{!"air.compile.fast_math_enable"}}
!20 = !{{!"air.compile.framebuffer_fetch_enable"}}
!21 = !{{!"mesh-direct-air-emitter 2.0 ({c.key})"}}
!22 = !{{i32 {air_maj}, i32 {air_min}, i32 {air_pat}}}
!23 = !{{!"Metal", i32 {mtl_maj}, i32 {mtl_min}, i32 {mtl_pat}}}
!99 = distinct !{{!99, !100, !101}}
!100 = !{{!"llvm.loop.mustprogress"}}
!101 = !{{!"llvm.loop.unroll.full"}}
""" + "\n".join(k_meta_defs) + "\n"

        bodies = "".join(self._bodies)
        if v1:
            bodies = self._lower_tensorops_abi_v2_to_v1(bodies)
        return header + bodies + footer


def compile_air_metallib(
    ll_source: str, cap: AirCapability, *, toolchain: Optional[AirToolchain] = None,
    cache_dir: Optional[Path] = None, validate: bool = True,
) -> bytes:
    """Assemble and optimize AIR LLVM IR into a validated Metal 4 .metallib via ``ArtifactCache``."""
    cache = _AIR_CACHE if cache_dir is None else ArtifactCache(namespace="air", cache_dir=cache_dir)
    tc = toolchain or find_air_toolchain()
    key = ArtifactKey(
        target_arch=cap.key,
        ir_hash=sha256_hex(ll_source),
        toolchain_hash=sha256_hex(f"{tc.tool_dir if tc else 'none'}:{int(bool(cap.features.get('air_opt_o3', True)))}:{int(bool(validate))}"),
        artifact_kind="air_metallib",
        ext=".metallib",
    )

    def _build() -> bytes:
        if tc is None:
            raise RuntimeError("Apple AIR toolchain (air-as / air-opt / metallib) not found; install Xcode Metal Toolchain.")
        env = os.environ.copy()
        if tc.developer_dir:
            env["DEVELOPER_DIR"] = tc.developer_dir
        with tempfile.TemporaryDirectory(prefix="mesh_air_") as td:
            ll_p, bc_p, opt_p, lib_p = (os.path.join(td, fn) for fn in ("mod.ll", "mod.bc", "mod_opt.bc", "mod.metallib"))
            Path(ll_p).write_text(ll_source, encoding="utf-8")
            subprocess.check_call([tc.air_as, ll_p, "-o", bc_p], env=env)
            in_bc = opt_p if cap.features.get("air_opt_o3", True) else bc_p
            if cap.features.get("air_opt_o3", True):
                subprocess.check_call([tc.air_opt, "-O3", bc_p, "-o", opt_p], env=env)
            subprocess.check_call([tc.metallib, in_bc, "-o", lib_p], env=env)
            if validate and tc.air_validate:
                subprocess.check_call([tc.air_validate, lib_p], env=env)
            return Path(lib_p).read_bytes()

    return cache.get_or_build(key, _build)
