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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .air_target import AirCapability, AirToolchain, find_air_toolchain
from .artifact_cache import ArtifactCache, ArtifactKey, sha256_hex

_BK_FULL = 2147483647
_RAD_SIGN64_BASE = 0x965A3C69A5C3695A
_AIR_CACHE = ArtifactCache(namespace="air")
_DESC_TY = '%"struct.mpp::tensor_ops::matmul2d_descriptor"'

_NAX_OP_RUN: Dict[Tuple[str, str], str] = {
    ("bf16", "bf16"): "@__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_dv_b16_f32_v2",
    ("i8", "i8"): "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i8_i32_v2",
    ("i8", "i4"): "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i4_i32_v2",
}
_NAX_TG_RUN_BF16 = "@__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_b16_f32_v2"
_NAX_TG_RUN_I8 = "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32_v2"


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
        if ((_RAD_SIGN64_BASE >> j) & 1) ^ (((p & j).bit_count() ^ parity) & 1):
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
            f"  %{pfx}_bm{st} = and i32 {lane_var}, {mask}\n  %{pfx}_ng{st} = icmp ne i32 %{pfx}_bm{st}, 0\n"
            f"  %{pfx}_pa{st} = fadd fast float {ca}, %{pfx}_oa{st}\n  %{pfx}_ma{st} = fsub fast float %{pfx}_oa{st}, {ca}\n"
            f"  %{pfx}_na{st} = select i1 %{pfx}_ng{st}, float %{pfx}_ma{st}, float %{pfx}_pa{st}\n"
            f"  %{pfx}_pb{st} = fadd fast float {cb}, %{pfx}_ob{st}\n  %{pfx}_mb{st} = fsub fast float %{pfx}_ob{st}, {cb}\n"
            f"  %{pfx}_nb{st} = select i1 %{pfx}_ng{st}, float %{pfx}_mb{st}, float %{pfx}_pb{st}"
        )
        ca, cb = f"%{pfx}_na{st}", f"%{pfx}_nb{st}"
    lines += [f"  %{pfx}_za = fmul fast float {ca}, 1.250000e-01", f"  %{pfx}_zb = fmul fast float {cb}, 1.250000e-01"]
    return "\n".join(lines), f"%{pfx}_za", f"%{pfx}_zb"


def _emit_rad_sign_hoist(eff_mask: int) -> str:
    return (
        f"  %j0_64 = zext i32 %lane2 to i64\n  %j1_64 = or i64 %j0_64, 1\n"
        f"  %rb0 = lshr i64 {eff_mask}, %j0_64\n  %rp0 = and i64 %rb0, 1\n  %rc0 = icmp ne i64 %rp0, 0\n"
        f"  %rs0 = select i1 %rc0, float 1.000000e+00, float -1.000000e+00\n"
        f"  %rb1 = lshr i64 {eff_mask}, %j1_64\n  %rp1 = and i64 %rb1, 1\n  %rc1 = icmp ne i64 %rp1, 0\n"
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
            coords.append(cv)
            rem = nxt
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
        nxt = f"%{epx}_sc"
        lines.append(f"  {nxt} = fmul fast float {cur}, {_f32_llvm_hex(ep.scale)}")
        cur = nxt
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
        lines.append(f"  %{epx}_relu = call fast float @air.fast_fmax.f32(float {cur}, float 0.000000e+00) #11")
        cur = f"%{epx}_relu"
    elif act == "tanh":
        lines.append(f"  %{epx}_tanh = call fast float @air.fast_tanh.f32(float {cur}) #11")
        cur = f"%{epx}_tanh"
    return "\n".join(lines), cur


def _epilogue_is_active(ep: Any) -> bool:
    return ep is not None and (
        float(getattr(ep, "scale", 1.0)) != 1.0
        or float(getattr(ep, "softcap", 0.0)) != 0.0
        or bool(getattr(ep, "act", ""))
    )


def _emit_nax_epilogue_f32(val_var: str, has_softcap: bool, epilogue_spec: Any, pfx: str, dst_var: str) -> str:
    lines: List[str] = []
    cur = val_var
    if has_softcap:
        lines += [
            f"  %{pfx}_scd = fdiv fast float {cur}, %sc_val",
            f"  %{pfx}_sct = call fast float @air.fast_tanh.f32(float %{pfx}_scd) #11",
            f"  %{pfx}_scf = fmul fast float %{pfx}_sct, %sc_val",
        ]
        cur = f"%{pfx}_scf"
    if _epilogue_is_active(epilogue_spec):
        e_ir, cur = _emit_scalar_epilogue_f32(cur, epilogue_spec, pfx=pfx)
        if e_ir:
            lines.append(e_ir)
    lines.append(f"  {dst_var} = fadd fast float {cur}, 0.000000e+00")
    return "\n".join(lines) + "\n"


def _emit_air_pub_epilogue_ir(row_tg_var: str, pfx: str = "pub", *, sync_contract: Any = None) -> str:
    """Strip-aware AIR64 one-sided /mesh0 DIRECT_RING publish epilogue driven purely by solver sync_contract."""
    ao = int(getattr(sync_contract, "pub_atomic_order", 0))
    asc = int(getattr(sync_contract, "pub_atomic_scope", 2))
    all_w = bool(getattr(sync_contract, "pub_fence_all_warps", False))
    pre_fence = f"  call void @air.atomic.fence(i32 1, i32 5, i32 {asc}) #9\n" if all_w else ""
    acq_fence = f"  call void @air.atomic.fence(i32 1, i32 5, i32 {asc}) #9\n" if all_w else ""
    return (
        f"{pre_fence}  call void @air.wg.barrier(i32 1, i32 1) #15\n"
        f"  %{pfx}_is0 = icmp eq i32 %tid, 0\n  br i1 %{pfx}_is0, label %{pfx}_t0, label %{pfx}_done\n{pfx}_t0:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  %{pfx}_c0p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 0\n"
        f"  %{pfx}_ns = load i32, i32 addrspace(1)* %{pfx}_c0p, align 4\n"
        f"  %{pfx}_on = icmp ne i32 %{pfx}_ns, 0\n  br i1 %{pfx}_on, label %{pfx}_act, label %{pfx}_done\n{pfx}_act:\n"
        f"  %{pfx}_c1p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 1\n"
        f"  %{pfx}_exp = load i32, i32 addrspace(1)* %{pfx}_c1p, align 4\n"
        f"  %{pfx}_c2p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 2\n"
        f"  %{pfx}_rps = load i32, i32 addrspace(1)* %{pfx}_c2p, align 4\n"
        f"  %{pfx}_ms = icmp ugt i32 %{pfx}_ns, 1\n  br i1 %{pfx}_ms, label %{pfx}_div, label %{pfx}_s0\n{pfx}_div:\n"
        f"  %{pfx}_sd = udiv i32 {row_tg_var}, %{pfx}_rps\n  br label %{pfx}_s0\n{pfx}_s0:\n"
        f"  %{pfx}_s = phi i32 [ 0, %{pfx}_act ], [ %{pfx}_sd, %{pfx}_div ]\n"
        f"  %{pfx}_s64 = zext i32 %{pfx}_s to i64\n  %{pfx}_doff = shl nuw i64 %{pfx}_s64, 4\n"
        f"  %{pfx}_dp = getelementptr inbounds i32, i32 addrspace(1)* %pub_done, i64 %{pfx}_doff\n"
        f"  %{pfx}_old = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture %{pfx}_dp, i32 1, i32 {ao}, i32 {asc}, i1 true) #9\n"
        f"  %{pfx}_em1 = sub i32 %{pfx}_exp, 1\n  %{pfx}_last = icmp eq i32 %{pfx}_old, %{pfx}_em1\n"
        f"  br i1 %{pfx}_last, label %{pfx}_fire, label %{pfx}_done\n{pfx}_fire:\n"
        f"{acq_fence}  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %{pfx}_dp, i32 0, i32 {ao}, i32 {asc}, i1 true) #9\n"
        f"  %{pfx}_s2 = shl nuw i64 %{pfx}_s64, 1\n  %{pfx}_woi = add nuw i64 %{pfx}_s2, 4\n"
        f"  %{pfx}_wop = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_woi\n"
        f"  %{pfx}_wo = load i32, i32 addrspace(1)* %{pfx}_wop, align 4\n  %{pfx}_cti = add nuw i64 %{pfx}_s2, 5\n"
        f"  %{pfx}_ctp = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_cti\n"
        f"  %{pfx}_cnt = load i32, i32 addrspace(1)* %{pfx}_ctp, align 4\n  br label %{pfx}_lp\n{pfx}_lp:\n"
        f"  %{pfx}_k = phi i32 [ 0, %{pfx}_fire ], [ %{pfx}_kn, %{pfx}_lpb ]\n"
        f"  %{pfx}_km = icmp ult i32 %{pfx}_k, %{pfx}_cnt\n  br i1 %{pfx}_km, label %{pfx}_lpb, label %{pfx}_lpe\n{pfx}_lpb:\n"
        f"  %{pfx}_k3 = mul nuw i32 %{pfx}_k, 3\n  %{pfx}_b0 = add nuw i32 %{pfx}_wo, %{pfx}_k3\n"
        f"  %{pfx}_b0_64 = zext i32 %{pfx}_b0 to i64\n  %{pfx}_b1_64 = add nuw i64 %{pfx}_b0_64, 1\n  %{pfx}_b2_64 = add nuw i64 %{pfx}_b0_64, 2\n"
        f"  %{pfx}_p0 = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_b0_64\n"
        f"  %{pfx}_p1 = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_b1_64\n"
        f"  %{pfx}_p2 = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_b2_64\n"
        f"  %{pfx}_roff = load i32, i32 addrspace(1)* %{pfx}_p0, align 4\n"
        f"  %{pfx}_tlo = load i32, i32 addrspace(1)* %{pfx}_p1, align 4\n"
        f"  %{pfx}_thi = load i32, i32 addrspace(1)* %{pfx}_p2, align 4\n"
        f"  %{pfx}_tlo64 = zext i32 %{pfx}_tlo to i64\n  %{pfx}_thi64 = zext i32 %{pfx}_thi to i64\n"
        f"  %{pfx}_this = shl i64 %{pfx}_thi64, 32\n  %{pfx}_tok = or i64 %{pfx}_tlo64, %{pfx}_this\n"
        f"  %{pfx}_roff64 = zext i32 %{pfx}_roff to i64\n"
        f"  %{pfx}_rp = getelementptr inbounds i64, i64 addrspace(1)* %pub_ring, i64 %{pfx}_roff64\n"
        f"  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %{pfx}_tok, i64 addrspace(1)* noundef align 8 %{pfx}_rp) #9\n"
        f"  %{pfx}_kn = add nuw i32 %{pfx}_k, 1\n  br label %{pfx}_lp\n{pfx}_lpe:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n  br label %{pfx}_done\n{pfx}_done:\n"
    )


# ---------------------------------------------------------------------------
# 2. Cooperative-Tensor & NAX Parametric Helpers (Shared Across All NAX Kernels)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CtCfg:
    """Immutable Metal 4 NAX cooperative-tensor geometry & descriptor tuple."""

    bm: int
    bn: int
    bk: int
    dta: int
    dtb: int
    dtd: int
    ta: int = 0
    tb: int = 1
    rel: int = 0
    mode: int = 0

    def with_dtd(self, dtd: int) -> _CtCfg:
        return _CtCfg(self.bm, self.bn, self.bk, self.dta, self.dtb, dtd, self.ta, self.tb, self.rel, self.mode)

    @property
    def desc(self) -> str:
        return f"i32 noundef 2, i32 {self.bm}, i32 {self.bn}, i32 {self.bk}, i8 {self.ta}, i8 {self.tb}, i8 {self.rel}, i32 {self.mode}"

    def desc_const(self, sym: str) -> str:
        return f"{sym} = internal constant {_DESC_TY} {{ i32 {self.bm}, i32 {self.bn}, i32 {self.bk}, i8 {self.ta}, i8 {self.tb}, i8 {self.rel}, i32 {self.mode} }}"

    def sz_fn(self, sym: str, sg_shift: Optional[int] = None) -> str:
        nt_ir = f"  %nt = shl i32 %sg, {sg_shift}\n" if sg_shift is not None else ""
        nt_v = "%nt" if sg_shift is not None else "%sg"
        return (
            f"define internal i64 {sym}() local_unnamed_addr #2 {{\n"
            f"  %sg = tail call i32 @air.get_simdgroup_size.i32() #11\n{nt_ir}"
            f"  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size({self.desc}, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}, i32 noundef {nt_v}) #12\n"
            f"  ret i64 %r\n}}"
        )

    def init(self, raw: str, nt: str) -> str:
        return f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init({self.desc}, i8* noundef nonnull {raw}, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}, i32 noundef {nt}) #12"

    def ptr(self, dst: str, raw: str, idx: Any) -> str:
        return f"  {dst} = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer({self.desc}, i8* noundef nonnull {raw}, i16 noundef zeroext {idx}, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}) #12"

    def num(self, dst: str, raw: str, nt: str) -> str:
        return f"  {dst} = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements({self.desc}, i8* noundef nonnull {raw}, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {nt}) #12"

    def valid(self, dst: str, raw: str, idx: Any, nt: str) -> str:
        return f"  {dst} = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element({self.desc}, i8* noundef nonnull {raw}, i16 noundef zeroext {idx}, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}, i32 noundef {nt}) #12"

    def coord(self, raw: str, idx: Any, coord_p: str, dt_i32: int, nt: str) -> str:
        return f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate({self.desc}, i8* noundef nonnull {raw}, i16 noundef zeroext {idx}, i8* noundef nonnull {coord_p}, i32 noundef {dt_i32}, i32 noundef {nt}, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}) #12"

    def load_dv_b16(self, raw: str, t_raw: str, nt: str) -> str:
        return f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_b16({self.desc}, i8* noundef nonnull {raw}, i8* noundef nonnull {t_raw}, i32 noundef 2, i32 noundef 2, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}, i32 noundef {nt}) #12"

    def store_dv_b16(self, raw: str, t_raw: str, nt: str) -> str:
        return f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_b16({self.desc}, i8* noundef nonnull {raw}, i8* noundef nonnull {t_raw}, i32 noundef 2, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}, i32 noundef {nt}) #12"

    def store_tg_f32(self, raw: str, t_raw: str, nt: str) -> str:
        return f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_tg_f32({self.desc}, i8* noundef nonnull {raw}, i8* noundef nonnull {t_raw}, i32 noundef 2, i32 noundef {self.dta}, i32 noundef {self.dtb}, i32 noundef {self.dtd}, i32 noundef {nt}) #12"

    def zero_loop(self, hdr: str, body: str, pred_lbl: str, done_lbl: str, raw: str, *, is_f32: bool = False, num_var: str = "%num_el") -> str:
        ty, zval, ptr_v = ("float", "0.000000e+00", "%zp_f") if is_f32 else ("i32", "0", "%zp_i")
        return (
            f"{hdr}:\n  %zi = phi i16 [ 0, {pred_lbl} ], [ %zi_n, %{body} ]\n  %zdone = icmp eq i16 %zi, {num_var}\n"
            f"  br i1 %zdone, label %{done_lbl}, label %{body}\n{body}:\n{self.ptr('%zp', raw, '%zi')}\n"
            f"  {ptr_v} = bitcast i8* %zp to {ty}*\n  store {ty} {zval}, {ty}* {ptr_v}, align 4\n"
            f"  %zi_n = add nuw i16 %zi, 1\n  br label %{hdr}, !llvm.loop !99"
        )

    def iter_loop(self, pfx: str, pred_lbl: str, done_lbl: str, raw: str, num_var: str, nt: str, body_ir: str, *, iv: str = "%i", ok_v: str = "%val_ok") -> str:
        return (
            f"{pfx}_hdr:\n  {iv} = phi i16 [ 0, {pred_lbl} ], [ {iv}_n, %{pfx}_latch ]\n"
            f"  %{pfx}_dn = icmp eq i16 {iv}, {num_var}\n  br i1 %{pfx}_dn, label %{done_lbl}, label %{pfx}_body\n"
            f"{pfx}_body:\n{self.valid(ok_v, raw, iv, nt)}\n  br i1 {ok_v}, label %{pfx}_val, label %{pfx}_latch\n"
            f"{pfx}_val:\n{body_ir}  br label %{pfx}_latch\n"
            f"{pfx}_latch:\n  {iv}_n = add nuw i16 {iv}, 1\n  br label %{pfx}_hdr, !llvm.loop !99"
        )

    def scatter_loop(self, mm_lbl: str, done_lbl: str, sm_red: str, acc_ty: str, dt_i32: int, *, raw: str = "%c_raw", pfx: str = "sc", sm_len: int = 4096, use_sg_base: bool = True, nt: str = "%sgsz") -> str:
        idx_ir = f"  %{pfx}_ridx = or i32 %sg_base, %{pfx}_rc\n" if use_sg_base else f"  %{pfx}_ridx = add nuw i32 %{pfx}_rc, 0\n"
        body = (
            f"{self.coord(raw, f'%{pfx}_i', '%coord_i8', dt_i32, nt)}\n"
            f"  %{pfx}_lc = load i32, i32* %coord_0, align 4\n  %{pfx}_lr = load i32, i32* %coord_1, align 4\n"
            f"{self.ptr(f'%{pfx}_cp', raw, f'%{pfx}_i')}\n"
            f"  %{pfx}_cpt = bitcast i8* %{pfx}_cp to {acc_ty}*\n  %{pfx}_cv = load {acc_ty}, {acc_ty}* %{pfx}_cpt, align 4\n"
            f"  %{pfx}_lr5 = shl nuw i32 %{pfx}_lr, 5\n  %{pfx}_rc = or i32 %{pfx}_lr5, %{pfx}_lc\n{idx_ir}"
            f"  %{pfx}_ri64 = zext i32 %{pfx}_ridx to i64\n"
            f"  %{pfx}_rp = getelementptr inbounds [{sm_len} x {acc_ty}], [{sm_len} x {acc_ty}] addrspace(3)* {sm_red}, i64 0, i64 %{pfx}_ri64\n"
            f"  store {acc_ty} %{pfx}_cv, {acc_ty} addrspace(3)* %{pfx}_rp, align 4\n"
        )
        return f"  br label %{pfx}_hdr\n" + self.iter_loop(pfx, mm_lbl, done_lbl, raw, f"%{pfx}_nel", nt, body, iv=f"%{pfx}_i", ok_v=f"%{pfx}_ok")


def _ct_run(op_sym: str, desc_p: str, ta_raw: str, tb_raw: str, c_base: str, nt: str) -> str:
    return f"  call void {op_sym}({_DESC_TY}* noundef nonnull align 4 dereferenceable(20) {desc_p}, i8* noundef nonnull {ta_raw}, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull {tb_raw}, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef {c_base}, i32 noundef {nt}) #12"


def _ct_desc_copy(dst_p: str, desc_g: str, pfx: str) -> str:
    return (
        f"  %{pfx}_i8 = bitcast {_DESC_TY}* {dst_p} to i8*\n"
        f"  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %{pfx}_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast ({_DESC_TY}* {desc_g} to i8*), i64 20, i1 false) #9"
    )


def _ct_tensor_init(space: str, t_var: str, ptr_var: str, ep_var: str, sp_var: str, tc: int) -> str:
    as_n = 3 if space == "local" else 1
    return f"  call void @air.init_strided_private_tensor.i32.{space}(%struct._tensor_t* nocapture nonnull writeonly {t_var}, i16 2, i8 addrspace({as_n})* readnone {ptr_var}, i8* nocapture nonnull readonly {ep_var}, i8* nocapture nonnull readonly {sp_var}, i8 {tc}) #10"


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
    for ptr, val in ((f"%s{tag}0", s0), (f"%s{tag}1", s1), (f"%e{tag}0", e0), (f"%e{tag}1", e1)):
        if val is not None:
            lines.append(f"  store i32 {val}, i32* {ptr}, align 4")
    return "\n".join(lines)


def _emit_strided_tensor_2d(tag: str, ptr_var: str, e0: Any, e1: Any, s0: Any, s1: Any, tc: int, *, space: str = "global") -> str:
    return f"{_emit_tensor_meta_setup(tag, s0, s1, e0, e1)}\n{_ct_tensor_init(space, f'%t{tag}', ptr_var, f'%e{tag}_p', f'%s{tag}_p', tc)}"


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


def _emit_nax_ab_tensors(
    *, K: int, N: int, k_len: Any, ext_m: Any, ext_n: Any, is_bf16: bool, b_is_i4: bool,
    tc_a: int, tc_b: int, trans_a: bool, trans_b: bool, m_stride: Optional[int],
    k_off: Optional[str] = None, buf_a: str = "%X", buf_b: str = "%W",
) -> str:
    """Emit A and B 2D strided tensor descriptors honoring hardware NAX ``trans_a``/``trans_b``."""
    lines: List[str] = []
    # Operand A: [M, K] when trans_a=False (ta=0); [K, M] when trans_a=True (ta=1)
    if trans_a:
        assert m_stride is not None
        if k_off is not None:
            lines += [f"  %x_krow = mul nuw i64 {k_off}, {m_stride}", "  %x_off = add nuw i64 %x_krow, %row0_64"]
        else:
            lines.append("  %x_off = add nuw i64 %row0_64, 0")
        a_e0, a_e1, a_s1 = ext_m, k_len, m_stride
    else:
        lines.append(f"  %x_row = mul nuw i64 %row0_64, {K}")
        lines.append(f"  %x_off = add nuw i64 %x_row, {k_off}" if k_off is not None else "  %x_off = add nuw i64 %x_row, 0")
        a_e0, a_e1, a_s1 = k_len, ext_m, K
    if is_bf16:
        lines += [f"  %x_ptr_t = getelementptr inbounds bfloat, bfloat addrspace(1)* {buf_a}, i64 %x_off", "  %x_i8 = bitcast bfloat addrspace(1)* %x_ptr_t to i8 addrspace(1)*"]
    else:
        lines.append(f"  %x_i8 = getelementptr inbounds i8, i8 addrspace(1)* {buf_a}, i64 %x_off")
    lines.append(_emit_strided_tensor_2d("A", "%x_i8", a_e0, a_e1, 1, a_s1, tc_a))

    # Operand B: [N, K] when trans_b=True (tb=1); [K, N] when trans_b=False (tb=0)
    if trans_b:
        w_row_elems = (K // 2) if b_is_i4 else K
        lines.append(f"  %w_row = mul nuw i64 %col0_64, {w_row_elems}")
        if k_off is not None:
            wk = "  %wk_off = lshr i64 %k_off, 1" if b_is_i4 else f"  %wk_off = add nuw i64 {k_off}, 0"
            lines += [wk, "  %w_off = add nuw i64 %w_row, %wk_off"]
        else:
            lines.append("  %w_off = add nuw i64 %w_row, 0")
        b_e0, b_e1, b_s1 = k_len, ext_n, K
    else:
        w_row_elems = (N // 2) if b_is_i4 else N
        col_el = "%w_col_b" if b_is_i4 else "%col0_64"
        if b_is_i4:
            lines.append("  %w_col_b = lshr i64 %col0_64, 1")
        if k_off is not None:
            lines += [f"  %w_krow = mul nuw i64 {k_off}, {w_row_elems}", f"  %w_off = add nuw i64 %w_krow, {col_el}"]
        else:
            lines.append(f"  %w_off = add nuw i64 {col_el}, 0")
        b_e0, b_e1, b_s1 = ext_n, k_len, N
    if is_bf16:
        lines += [f"  %w_ptr_t = getelementptr inbounds bfloat, bfloat addrspace(1)* {buf_b}, i64 %w_off", "  %w_i8 = bitcast bfloat addrspace(1)* %w_ptr_t to i8 addrspace(1)*"]
    else:
        lines.append(f"  %w_i8 = getelementptr inbounds i8, i8 addrspace(1)* {buf_b}, i64 %w_off")
    lines.append(_emit_strided_tensor_2d("B", "%w_i8", b_e0, b_e1, 1, b_s1, tc_b))
    return "\n".join(lines) + "\n"


def _emit_out_tensor_b16(tag: str, buf: str, N: int, ext_m: Any, ext_n: Any, tc_bf16: int) -> str:
    p = tag.lower()
    return (
        f"  %{p}_row = mul nuw i64 %row0_64, {N}\n  %{p}_off = add nuw i64 %{p}_row, %col0_64\n"
        f"  %{p}_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* {buf}, i64 %{p}_off\n"
        f"  %{p}_i8 = bitcast bfloat addrspace(1)* %{p}_ptr to i8 addrspace(1)*\n"
        f"{_emit_strided_tensor_2d(tag, f'%{p}_i8', ext_n, ext_m, 1, N, tc_bf16)}\n"
    )


def _emit_bf16_hi_stratum_to_smem(
    ct_hi: _CtCfg, desc_hi: str, sm_c: str, a_stride: int, k_hi: int, b_buf: str,
    tc_bf16: int, tc_f32: int,
) -> str:
    """Shared BF16 outlier stratum NAX matmul -> TG FP32 ``sm_c`` store."""
    return (
        f"  %ahi_off = mul nuw i64 %row0_64, {a_stride}\n"
        f"  %ahi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %A_hi, i64 %ahi_off\n"
        f"  %ahi_i8 = bitcast bfloat addrspace(1)* %ahi_p to i8 addrspace(1)*\n"
        f"  store i32 {k_hi}, i32* %eA0, align 4\n  store i32 %em, i32* %eA1, align 4\n"
        f"  store i32 1, i32* %sA0, align 4\n  store i32 {a_stride}, i32* %sA1, align 4\n"
        f"{_ct_tensor_init('global', '%tA', '%ahi_i8', '%eA_p', '%sA_p', tc_bf16)}\n"
        f"  %bhi_off = mul nuw i64 %col0_64, {k_hi}\n"
        f"  %bhi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* {b_buf}, i64 %bhi_off\n"
        f"  %bhi_i8 = bitcast bfloat addrspace(1)* %bhi_p to i8 addrspace(1)*\n"
        f"  store i32 {k_hi}, i32* %eB0, align 4\n  store i32 %en, i32* %eB1, align 4\n"
        f"  store i32 1, i32* %sB0, align 4\n  store i32 {k_hi}, i32* %sB1, align 4\n"
        f"{_ct_tensor_init('global', '%tB', '%bhi_i8', '%eB_p', '%sB_p', tc_bf16)}\n"
        f"{ct_hi.init('%chi_raw', '%nt')}\n{_ct_desc_copy('%d_hi', desc_hi, 'dhi')}\n"
        f"{ct_hi.ptr('%chi_base', '%chi_raw', -1)}\n"
        f"{_ct_run(_NAX_OP_RUN[('bf16', 'bf16')], '%d_hi', '%tA_raw', '%tB_raw', '%chi_base', '%nt')}\n"
        f"  %smc_base = getelementptr inbounds [{ct_hi.bm * ct_hi.bn} x float], [{ct_hi.bm * ct_hi.bn} x float] addrspace(3)* {sm_c}, i64 0, i64 0\n"
        f"  %smc_i8 = bitcast float addrspace(3)* %smc_base to i8 addrspace(3)*\n"
        f"{_emit_strided_tensor_2d('C', '%smc_i8', ct_hi.bn, ct_hi.bm, 1, ct_hi.bn, tc_f32, space='local')}\n"
        f"{ct_hi.store_tg_f32('%chi_raw', '%tC_raw', '%nt')}"
    )


def _emit_pack_v4_i8_store(buf_ptr: str, vg: int, b0: int, pfx: str, *, bias_vec: Optional[str] = None) -> List[str]:
    v_last = f"%{pfx}_v{vg}d" if bias_vec else f"%{pfx}_v{vg}"
    lines = [
        f"  %{pfx}_v{vg}a = insertelement <4 x i8> undef, i8 %{pfx}_t{b0}, i32 0",
        f"  %{pfx}_v{vg}b = insertelement <4 x i8> %{pfx}_v{vg}a, i8 %{pfx}_t{b0 + 1}, i32 1",
        f"  %{pfx}_v{vg}c = insertelement <4 x i8> %{pfx}_v{vg}b, i8 %{pfx}_t{b0 + 2}, i32 2",
        f"  {v_last} = insertelement <4 x i8> %{pfx}_v{vg}c, i8 %{pfx}_t{b0 + 3}, i32 3",
    ]
    if bias_vec:
        lines.append(f"  %{pfx}_v{vg} = add <4 x i8> {v_last}, {bias_vec}")
    return lines + [
        f"  %{pfx}_d{vg}o = add nuw i64 %u_dst_base, {vg * 4}",
        f"  %{pfx}_d{vg}p8 = getelementptr inbounds i8, i8 addrspace(3)* {buf_ptr}, i64 %{pfx}_d{vg}o",
        f"  %{pfx}_d{vg}p4 = bitcast i8 addrspace(3)* %{pfx}_d{vg}p8 to <4 x i8> addrspace(3)*",
        f"  store <4 x i8> %{pfx}_v{vg}, <4 x i8> addrspace(3)* %{pfx}_d{vg}p4, align 4",
    ]


def _emit_i8_unpack_stage(
    bulk_kind: str, w_buf: str, ep_t: int, kb_var: str, buf_ptr: str, pfx: str,
    *, BN: int = 64, sm_lut: str = "", sm_invsw: str = "",
) -> str:
    """Shared TG-SRAM weight unpacker (int4/int6/lut4_i8/lut2_i8/nvfp4) into ``<4 x i8>`` stores."""
    ul = [f"  br i1 %u_rok, label %{pfx}_ld, label %{pfx}_zero", f"{pfx}_ld:"]
    if bulk_kind == "int6":
        ul += [f"  %{pfx}_kb3 = mul nuw i64 {kb_var}, 3", f"  %{pfx}_kbb = lshr i64 %{pfx}_kb3, 2"]
    else:
        ul.append(f"  %{pfx}_kbb = lshr i64 {kb_var}, {2 if bulk_kind == 'lut2_i8' else 1}")
    ul += [
        f"  %{pfx}_boff = add nuw i64 %u_bbase, %{pfx}_kbb",
        f"  %{pfx}_bp8 = getelementptr inbounds i8, i8 addrspace(1)* {w_buf}, i64 %{pfx}_boff",
        f"  %{pfx}_bp32 = bitcast i8 addrspace(1)* %{pfx}_bp8 to i32 addrspace(1)*",
    ]
    if bulk_kind == "int4":
        for wi in range(ep_t // 8):
            ul += [f"  %{pfx}_wp{wi} = getelementptr inbounds i32, i32 addrspace(1)* %{pfx}_bp32, i64 {wi}", f"  %{pfx}_w{wi} = load i32, i32 addrspace(1)* %{pfx}_wp{wi}, align 4"]
            for g in range(2):
                for j in range(4):
                    lsh, eid = 28 - (g * 4 + j) * 4, wi * 8 + g * 4 + j
                    ul += ([f"  %{pfx}_s{eid} = shl i32 %{pfx}_w{wi}, {lsh}", f"  %{pfx}_a{eid} = ashr i32 %{pfx}_s{eid}, 28"] if lsh > 0 else [f"  %{pfx}_a{eid} = ashr i32 %{pfx}_w{wi}, 28"]) + [f"  %{pfx}_t{eid} = trunc i32 %{pfx}_a{eid} to i8"]
                ul += _emit_pack_v4_i8_store(buf_ptr, wi * 2 + g, wi * 8 + g * 4, pfx)
    elif bulk_kind == "int6":
        for gi in range(ep_t // 16):
            for k3 in range(3):
                ul += [f"  %{pfx}_p{k3}_{gi} = getelementptr inbounds i32, i32 addrspace(1)* %{pfx}_bp32, i64 {gi * 3 + k3}", f"  %{pfx}_w{k3}_{gi} = load i32, i32 addrspace(1)* %{pfx}_p{k3}_{gi}, align 4"]
            wvars = (f"%{pfx}_w0_{gi}", f"%{pfx}_w1_{gi}", f"%{pfx}_w2_{gi}")
            for k_i in range(16):
                wi_l, sh_l, eid = (k_i * 6) // 32, (k_i * 6) % 32, gi * 16 + k_i
                if sh_l <= 26:
                    ul += ([f"  %{pfx}_e{eid} = and i32 {wvars[wi_l]}, 63"] if sh_l == 0 else [f"  %{pfx}_r{eid} = lshr i32 {wvars[wi_l]}, {sh_l}", f"  %{pfx}_e{eid} = and i32 %{pfx}_r{eid}, 63"])
                else:
                    ul += [f"  %{pfx}_lo{eid} = lshr i32 {wvars[wi_l]}, {sh_l}", f"  %{pfx}_hi{eid} = shl i32 {wvars[wi_l + 1]}, {32 - sh_l}", f"  %{pfx}_cb{eid} = or i32 %{pfx}_lo{eid}, %{pfx}_hi{eid}", f"  %{pfx}_e{eid} = and i32 %{pfx}_cb{eid}, 63"]
                ul.append(f"  %{pfx}_t{eid} = trunc i32 %{pfx}_e{eid} to i8")
            for q in range(4):
                ul += _emit_pack_v4_i8_store(buf_ptr, gi * 4 + q, gi * 16 + q * 4, pfx, bias_vec="<i8 -31, i8 -31, i8 -31, i8 -31>")
    elif bulk_kind in ("lut4_i8", "lut2_i8"):
        bits, mask, lut_n, epw, ng = (4, 15, 16, 8, 2) if bulk_kind == "lut4_i8" else (2, 3, 4, 16, 4)
        for wi in range(ep_t // epw):
            ul += [f"  %{pfx}_wp{wi} = getelementptr inbounds i32, i32 addrspace(1)* %{pfx}_bp32, i64 {wi}", f"  %{pfx}_w{wi} = load i32, i32 addrspace(1)* %{pfx}_wp{wi}, align 4"]
            for g in range(ng):
                for j in range(4):
                    sh, eid = (g * 4 + j) * bits, wi * epw + g * 4 + j
                    ul += ([f"  %{pfx}_n{eid} = and i32 %{pfx}_w{wi}, {mask}"] if sh == 0 else [f"  %{pfx}_s{eid} = lshr i32 %{pfx}_w{wi}, {sh}", f"  %{pfx}_n{eid} = and i32 %{pfx}_s{eid}, {mask}"])
                    ul += [f"  %{pfx}_z{eid} = zext i32 %{pfx}_n{eid} to i64", f"  %{pfx}_lp{eid} = getelementptr inbounds [{lut_n} x i8], [{lut_n} x i8] addrspace(3)* {sm_lut}, i64 0, i64 %{pfx}_z{eid}", f"  %{pfx}_t{eid} = load i8, i8 addrspace(3)* %{pfx}_lp{eid}, align 1"]
                ul += _emit_pack_v4_i8_store(buf_ptr, wi * ng + g, wi * epw + g * 4, pfx)
    elif bulk_kind == "nvfp4":
        ul += [
            f"  %{pfx}_kbs = lshr i64 {kb_var}, 4", f"  %{pfx}_soff = add nuw i64 %u_sbase, %{pfx}_kbs",
            f"  %{pfx}_invp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_invsw}, i64 0, i64 %u_r64",
            f"  %{pfx}_invr = load float, float addrspace(3)* %{pfx}_invp, align 4",
        ]
        for sb in range(ep_t // 16):
            ul += [
                f"  %{pfx}_so{sb} = add nuw i64 %{pfx}_soff, {sb}", f"  %{pfx}_sp{sb} = getelementptr inbounds i8, i8 addrspace(1)* %W_scale, i64 %{pfx}_so{sb}",
                f"  %{pfx}_sb{sb} = load i8, i8 addrspace(1)* %{pfx}_sp{sb}, align 1", f"  %{pfx}_su{sb} = zext i8 %{pfx}_sb{sb} to i32",
                f"  %{pfx}_se{sb} = lshr i32 %{pfx}_su{sb}, 3", f"  %{pfx}_sea{sb} = and i32 %{pfx}_se{sb}, 15", f"  %{pfx}_sm{sb} = and i32 %{pfx}_su{sb}, 7",
                f"  %{pfx}_sz{sb} = icmp eq i32 %{pfx}_sea{sb}, 0", f"  %{pfx}_smf{sb} = sitofp i32 %{pfx}_sm{sb} to float",
                f"  %{pfx}_ssub{sb} = fmul fast float %{pfx}_smf{sb}, {_f32_llvm_hex(2.0**-9)}",
                f"  %{pfx}_sep{sb} = add nuw i32 %{pfx}_sea{sb}, 120", f"  %{pfx}_ses{sb} = shl i32 %{pfx}_sep{sb}, 23",
                f"  %{pfx}_sms{sb} = shl i32 %{pfx}_sm{sb}, 20", f"  %{pfx}_sfb{sb} = or i32 %{pfx}_ses{sb}, %{pfx}_sms{sb}",
                f"  %{pfx}_snrm{sb} = bitcast i32 %{pfx}_sfb{sb} to float", f"  %{pfx}_sf{sb} = select i1 %{pfx}_sz{sb}, float %{pfx}_ssub{sb}, float %{pfx}_snrm{sb}",
                f"  %{pfx}_rb{sb} = fmul fast float %{pfx}_sf{sb}, %{pfx}_invr", f"  %{pfx}_rbr{sb} = call fast float @air.fast_rint.f32(float %{pfx}_rb{sb}) #11",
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
                    ul += _emit_pack_v4_i8_store(buf_ptr, wi * 2 + g, wi * 8 + g * 4, pfx)
    ul += [f"  br label %{pfx}_done", f"{pfx}_zero:"]
    for vg in range(ep_t // 4):
        ul += [
            f"  %{pfx}_z{vg}o = add nuw i64 %u_dst_base, {vg * 4}",
            f"  %{pfx}_z{vg}p8 = getelementptr inbounds i8, i8 addrspace(3)* {buf_ptr}, i64 %{pfx}_z{vg}o",
            f"  %{pfx}_z{vg}p4 = bitcast i8 addrspace(3)* %{pfx}_z{vg}p8 to <4 x i8> addrspace(3)*",
            f"  store <4 x i8> zeroinitializer, <4 x i8> addrspace(3)* %{pfx}_z{vg}p4, align 4",
        ]
    return "\n".join(ul + [f"  br label %{pfx}_done", f"{pfx}_done:"])


def _emit_i8_dbuf_kloop(
    k_lo: int, eff_bk: int, bk_sh: int, tc_i8: int, done_lbl: str,
    unpack_fn: Callable[[str, str, str], str],
) -> str:
    """Shared double-buffered TG-SRAM INT8@INT8 NAX K-loop (1-step or pipelined ping-pong)."""
    if (k_lo // eff_bk) == 1:
        return (
            f"{unpack_fn('0', '%smb0_base', 'u0')}\n  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            f"  %alo_p0 = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %alo_row_off\n"
            f"{_ct_tensor_init('global', '%tA', '%alo_p0', '%eA_p', '%sA_p', tc_i8)}\n"
            f"{_ct_run(_NAX_TG_RUN_I8, '%d_lo', '%tA_raw', '%tB_raw', '%clo_base', '%nt')}\n  br label %{done_lbl}"
        )
    return (
        f"{unpack_fn('0', '%smb0_base', 'up')}\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  br label %lo_kloop\n"
        f"lo_kloop:\n  %kb = phi i32 [ 0, %up_done ], [ %kb_n, %lo_klatch ]\n  %kb_64 = zext i32 %kb to i64\n"
        f"  %kb_step = lshr i32 %kb, {bk_sh}\n  %par = and i32 %kb_step, 1\n  %is_p0 = icmp eq i32 %par, 0\n"
        f"  %alo_off = add nuw i64 %alo_row_off, %kb_64\n  %alo_p = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %alo_off\n"
        f"{_ct_tensor_init('global', '%tA', '%alo_p', '%eA_p', '%sA_p', tc_i8)}\n"
        f"  %kb_n = add nuw i32 %kb, {eff_bk}\n  %kb_n64 = zext i32 %kb_n to i64\n  %has_nx = icmp ult i32 %kb_n, {k_lo}\n"
        f"  br i1 %is_p0, label %mma_b0, label %mma_b1\n"
        f"mma_b0:\n{_ct_run(_NAX_TG_RUN_I8, '%d_lo', '%tA_raw', '%tB_raw', '%clo_base', '%nt')}\n  br i1 %has_nx, label %upk_b1, label %{done_lbl}\n"
        f"upk_b1:\n{unpack_fn('%kb_n64', '%smb1_base', 'u1')}\n  br label %lo_klatch\n"
        f"mma_b1:\n{_ct_run(_NAX_TG_RUN_I8, '%d_lo', '%tA_raw', '%tB1_raw', '%clo_base', '%nt')}\n  br i1 %has_nx, label %upk_b0, label %{done_lbl}\n"
        f"upk_b0:\n{unpack_fn('%kb_n64', '%smb0_base', 'u0')}\n  br label %lo_klatch\n"
        f"lo_klatch:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  br label %lo_kloop"
    )


def _pub_gemm_dyn_args(is_bf16: bool, has_softcap: bool) -> Tuple[Tuple[str, str, str], ...]:
    base: Tuple[Tuple[str, str, str], ...] = (
        (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_rw", "bfloat", "Y"))
        if is_bf16
        else (("buf_r", "i8", "X"), ("buf_r", "u8", "W"), ("buf_r", "float", "SX"), ("buf_r", "float", "SW"), ("buf_rw", "bfloat", "Y"))
    )
    sc = (("const_f32", "float", "SC"),) if has_softcap else ()
    return base + sc + (("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg"), ("tid", "", "tid"), ("group_u2", "", "group"))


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
        f"  %is_ex = icmp ult i32 %sg, {rem_q}\n  %k_len = select i1 %is_ex, i32 {base_q + 64}, i32 {base_q}\n"
        f"  %ex_c = select i1 %is_ex, i32 %sg, i32 {rem_q}\n  %ex_c64 = zext i32 %ex_c to i64\n"
        f"  %k_off_b = mul nuw i64 %sg64, {base_q}\n  %k_off_a = shl nuw i64 %ex_c64, 6\n  %k_off = add nuw i64 %k_off_b, %k_off_a\n"
    )


def _emit_ks4_pred_epi(
    *, M: int, N: int, sm_red: str, acc_ty: str, is_bf16: bool, sm_sw: str, sx_val: str,
    out_buf: str, y_rbase_var: str, accum_out: bool = False, has_softcap: bool = False,
    epilogue_spec: Any = None, pub_mode: bool = False, sm_hi: str = "", scale_hex: Optional[str] = None,
    use_cg_offset: bool = False,
) -> str:
    """Shared 8-column predicated KS4 reduction epilogue (used by ``emit_nax_ks4_32x32_gemm`` & ``add_mixed_stratum_ks4_air``)."""
    ls = [f"  %row_ok = icmp ult i32 %rg, {M}", "  br i1 %row_ok, label %epi_row, label %epi_done", "epi_row:"]
    for j in range(8):
        p = f"e{j}"
        ls += [
            f"  %{p}_lc = add nuw i32 %col_base, {j}", f"  %{p}_cg = add nuw i32 %col0, %{p}_lc",
            f"  %{p}_cok = icmp ult i32 %{p}_cg, {N}", f"  br i1 %{p}_cok, label %{p}_do, label %{p}_nx", f"{p}_do:",
            f"  %{p}_idx = or i32 %r_sh5, %{p}_lc", f"  %{p}_i0 = zext i32 %{p}_idx to i64",
            f"  %{p}_i1 = add nuw i64 %{p}_i0, 1024", f"  %{p}_i2 = add nuw i64 %{p}_i0, 2048", f"  %{p}_i3 = add nuw i64 %{p}_i0, 3072",
        ] + [
            f"  %{p}_p{q} = getelementptr inbounds [4096 x {acc_ty}], [4096 x {acc_ty}] addrspace(3)* {sm_red}, i64 0, i64 %{p}_i{q}\n  %{p}_v{q} = load {acc_ty}, {acc_ty} addrspace(3)* %{p}_p{q}, align 4"
            for q in range(4)
        ] + [f"  %{p}_lc64 = zext i32 %{p}_lc to i64"]
        if is_bf16:
            ls += [f"  %{p}_s01 = fadd fast float %{p}_v0, %{p}_v1", f"  %{p}_s23 = fadd fast float %{p}_v2, %{p}_v3", f"  %{p}_val = fadd fast float %{p}_s01, %{p}_s23"]
        else:
            ls += [
                f"  %{p}_s01 = add i32 %{p}_v0, %{p}_v1", f"  %{p}_s23 = add i32 %{p}_v2, %{p}_v3", f"  %{p}_tot = add i32 %{p}_s01, %{p}_s23",
                f"  %{p}_f = call fast float @air.convert.f.f32.s.i32(i32 %{p}_tot) #11",
                f"  %{p}_swp = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sw}, i64 0, i64 %{p}_lc64",
                f"  %{p}_sw = load float, float addrspace(3)* %{p}_swp, align 4",
                f"  %{p}_m0 = fmul fast float %{p}_f, {sx_val}", f"  %{p}_qval = fmul fast float %{p}_m0, %{p}_sw",
            ]
            if sm_hi:
                ls += [
                    f"  %{p}_hp = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* {sm_hi}, i64 0, i64 %{p}_i0",
                    f"  %{p}_hv = load float, float addrspace(3)* %{p}_hp, align 4",
                    f"  %{p}_val = fadd fast float %{p}_qval, %{p}_hv",
                ]
            else:
                ls.append(f"  %{p}_val = fadd fast float %{p}_qval, 0.000000e+00")
        if use_cg_offset:
            ls += [f"  %{p}_cg64 = zext i32 %{p}_cg to i64", f"  %{p}_yoff = add nuw i64 {y_rbase_var}, %{p}_cg64"]
        else:
            ls.append(f"  %{p}_yoff = add nuw i64 {y_rbase_var}, %{p}_lc64")
        ls.append(f"  %{p}_yp = getelementptr inbounds bfloat, bfloat addrspace(1)* {out_buf}, i64 %{p}_yoff")
        if accum_out:
            ls += [f"  %{p}_ob = load bfloat, bfloat addrspace(1)* %{p}_yp, align 2", f"  %{p}_of = fpext bfloat %{p}_ob to float", f"  %{p}_pre = fadd fast float %{p}_of, %{p}_val"]
        else:
            ls.append(f"  %{p}_pre = fadd fast float %{p}_val, 0.000000e+00")
        if scale_hex is not None:
            ls.append(f"  %{p}_fin = fmul fast float %{p}_pre, {scale_hex}")
        else:
            ls.append(_emit_nax_epilogue_f32(f"%{p}_pre", has_softcap, epilogue_spec, p, f"%{p}_fin").rstrip())
        ls.append(f"  %{p}_outb = fptrunc float %{p}_fin to bfloat")
        if pub_mode:
            ls += [f"  %{p}_outi = bitcast bfloat %{p}_outb to i16", f"  %{p}_ypi = bitcast bfloat addrspace(1)* %{p}_yp to i16 addrspace(1)*", f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %{p}_outi, i16 addrspace(1)* noundef align 2 %{p}_ypi) #9"]
        else:
            ls.append(f"  store bfloat %{p}_outb, bfloat addrspace(1)* %{p}_yp, align 2")
        ls += [f"  br label %{p}_nx", f"{p}_nx:"]
    return "\n".join(ls + ["  br label %epi_done", "epi_done:"])


def _emit_pub_volatile_store(N: int, ext_m: Any, ext_n: Any, pred: bool, bf_var: str = "%bf", out_buf: str = "%Y") -> str:
    pguard = (
        f"  %lr_ok = icmp ult i32 %lr, {ext_m}\n  %lc_ok = icmp ult i32 %lc, {ext_n}\n"
        "  %l_ok = and i1 %lr_ok, %lc_ok\n  br i1 %l_ok, label %epi_st, label %epi_latch\nepi_st:\n"
        if pred else ""
    )
    return (
        f"{pguard}  %gr = add nuw i32 %row0, %lr\n  %gc = add nuw i32 %col0, %lc\n"
        f"  %gr64 = zext i32 %gr to i64\n  %gc64 = zext i32 %gc to i64\n"
        f"  %y_rr = mul nuw i64 %gr64, {N}\n  %y_idx = add nuw i64 %y_rr, %gc64\n"
        f"  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* {out_buf}, i64 %y_idx\n"
        f"  %y_epi = bitcast bfloat addrspace(1)* %y_ep to i16 addrspace(1)*\n"
        f"  %bf_i16 = bitcast bfloat {bf_var} to i16\n"
        f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bf_i16, i16 addrspace(1)* noundef align 2 %y_epi) #9\n"
    )


def _emit_pub_tg_stage(bn_sh: int, bf_var: str, sm_base_ptr: str, *, strided_f32: bool = False) -> str:
    if strided_f32:
        return f"  %pub_sp = bitcast float addrspace(3)* %sm_p to bfloat addrspace(3)*\n  store bfloat {bf_var}, bfloat addrspace(3)* %pub_sp, align 2\n"
    return (
        f"  %pub_lr64 = zext i32 %lr to i64\n  %pub_lc64 = zext i32 %lc to i64\n"
        f"  %pub_ro = shl nuw i64 %pub_lr64, {bn_sh}\n  %pub_si = or i64 %pub_ro, %pub_lc64\n"
        f"  %pub_sp = getelementptr inbounds bfloat, bfloat addrspace(3)* {sm_base_ptr}, i64 %pub_si\n"
        f"  store bfloat {bf_var}, bfloat addrspace(3)* %pub_sp, align 2\n"
    )


def _emit_vec_pub_flush_ir(
    BM: int, BN: int, N: int, max_wg: int, ext_m: Any, ext_n: Any, pred: bool, out_buf: str,
    *, sm_base_ptr: str, strided_f32: bool = False, pfx: str = "vp",
    row_base: str = "%row0", col_base: str = "%col0",
) -> str:
    n_v4, bn_sh = (BM * BN) // 4, _log2_exact(BN)
    pguard = (
        f"  %{pfx}_rok = icmp ult i32 %{pfx}_lr, {ext_m}\n  %{pfx}_cok = icmp ult i32 %{pfx}_lc, {ext_n}\n"
        f"  %{pfx}_ok = and i1 %{pfx}_rok, %{pfx}_cok\n  br i1 %{pfx}_ok, label %{pfx}_st, label %{pfx}_latch\n{pfx}_st:\n"
        if pred else ""
    )
    if strided_f32:
        ld_ir = (
            f"  %{pfx}_e64 = zext i32 %{pfx}_e0 to i64\n"
            f"  %{pfx}_fp = getelementptr inbounds float, float addrspace(3)* {sm_base_ptr}, i64 %{pfx}_e64\n"
            f"  %{pfx}_ip4 = bitcast float addrspace(3)* %{pfx}_fp to <4 x i32> addrspace(3)*\n"
            f"  %{pfx}_v32 = load <4 x i32>, <4 x i32> addrspace(3)* %{pfx}_ip4, align 16\n"
            f"  %{pfx}_v16 = trunc <4 x i32> %{pfx}_v32 to <4 x i16>\n"
            f"  %{pfx}_v64 = bitcast <4 x i16> %{pfx}_v16 to i64\n"
        )
    else:
        ld_ir = (
            f"  %{pfx}_e64 = zext i32 %{pfx}_e0 to i64\n"
            f"  %{pfx}_bp = getelementptr inbounds bfloat, bfloat addrspace(3)* {sm_base_ptr}, i64 %{pfx}_e64\n"
            f"  %{pfx}_p64 = bitcast bfloat addrspace(3)* %{pfx}_bp to i64 addrspace(3)*\n"
            f"  %{pfx}_v64 = load i64, i64 addrspace(3)* %{pfx}_p64, align 8\n"
        )
    return (
        f"  call void @air.wg.barrier(i32 2, i32 1) #15\n  br label %{pfx}_hdr\n{pfx}_hdr:\n"
        f"  %{pfx}_vi = phi i32 [ %tid, %do_store ], [ %{pfx}_vn, %{pfx}_latch ]\n"
        f"  %{pfx}_dn = icmp ult i32 %{pfx}_vi, {n_v4}\n  br i1 %{pfx}_dn, label %{pfx}_body, label %{pfx}_done\n{pfx}_body:\n"
        f"  %{pfx}_e0 = shl nuw i32 %{pfx}_vi, 2\n  %{pfx}_lr = lshr i32 %{pfx}_e0, {bn_sh}\n  %{pfx}_lc = and i32 %{pfx}_e0, {BN - 1}\n"
        f"{pguard}{ld_ir}"
        f"  %{pfx}_gr = add nuw i32 {row_base}, %{pfx}_lr\n  %{pfx}_gc = add nuw i32 {col_base}, %{pfx}_lc\n"
        f"  %{pfx}_gr64 = zext i32 %{pfx}_gr to i64\n  %{pfx}_gc64 = zext i32 %{pfx}_gc to i64\n"
        f"  %{pfx}_yrr = mul nuw i64 %{pfx}_gr64, {N}\n  %{pfx}_yidx = add nuw i64 %{pfx}_yrr, %{pfx}_gc64\n"
        f"  %{pfx}_yep = getelementptr inbounds bfloat, bfloat addrspace(1)* {out_buf}, i64 %{pfx}_yidx\n"
        f"  %{pfx}_yp64 = bitcast bfloat addrspace(1)* %{pfx}_yep to i64 addrspace(1)*\n"
        f"  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %{pfx}_v64, i64 addrspace(1)* noundef align 8 %{pfx}_yp64) #9\n"
        f"  br label %{pfx}_latch\n{pfx}_latch:\n  %{pfx}_vn = add nuw i32 %{pfx}_vi, {max_wg}\n  br label %{pfx}_hdr\n{pfx}_done:\n"
    )


def _check_plan_tile(fn: str, plan: Any, BM: int, BN: int, nsg: int, split: Optional[int] = None) -> None:
    if plan is None:
        return
    if int(plan.bm) != BM or int(plan.bn) != BN or int(plan.num_subgroups) != nsg or (split is not None and int(plan.split_factor) != split):
        exp = f"({BM},{BN},nsg={nsg}" + (f",split={split})" if split is not None else ")")
        got = f"({plan.bm},{plan.bn},nsg={plan.num_subgroups}" + (f",split={plan.split_factor})" if split is not None else ")")
        raise ValueError(f"{fn} tile mismatch: explicit={exp} vs plan={got}")


# ---------------------------------------------------------------------------
# 3. AirModuleBuilder: Pure LLVM/AIR64 Writer + NAX/Softmax/Mixed-Stratum Kernels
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
        epilogue_spec: Any = None, plan: Any = None, sync_contract: Any = None,
        trans_a: bool = False, trans_b: bool = True,
    ) -> AirKernelSpec:
        is_bf16, b_is_i4 = (atom_a == "bf16" and atom_b == "bf16"), (atom_a == "i8" and atom_b == "i4")
        if (atom_a, atom_b) not in _NAX_OP_RUN:
            raise ValueError(f"Unsupported NAX Full-K atom pair: ({atom_a!r}, {atom_b!r})")
        if b_is_i4 and self.cap.abi_version < 2:
            raise ValueError(f"NAX Full-K i8@i4 requires TensorOps ABI v2, got abi_version={self.cap.abi_version}")
        if trans_a and M_exact is None:
            raise ValueError("emit_nax_fullk_gemm with trans_a=True requires M_exact (row stride of A[K, M])")
        if b_is_i4 and (not trans_b) and ((N % 2) != 0 or (n_col_offset % 2) != 0):
            raise ValueError(f"NAX Full-K i8@i4 with trans_b=False requires even N={N} and n_col_offset={n_col_offset}")
        _check_plan_tile("emit_nax_fullk_gemm", plan, BM, BN, nsg)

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
        ta, tb = (1 if trans_a else 0), (1 if trans_b else 0)
        ct_c = _CtCfg(BM, BN, _BK_FULL, dt_a, dt_b, dt_acc, ta=ta, tb=tb)
        ct_d = ct_c.with_dtd(dt_bf16)
        sg_sh, bm_sh, bn_sh = _log2_exact(nsg), _log2_exact(BM), _log2_exact(BN)
        sm_sx, sm_sw, sm_pub, desc_g, sz_c, sz_d = f"@{name}_sx", f"@{name}_sw", f"@{name}_pub", f"@{name}_desc", f"@{name}_szc", f"@{name}_szd"
        ext_m, ext_n = ("%s_rows", "%s_cols") if pred else (str(BM), str(BN))
        sc_arg = ', float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %SC' if has_softcap else ""
        sc_load = "  %sc_val = load float, float addrspace(2)* %SC, align 4\n" if has_softcap else ""
        clamp_ext = _emit_clamp_ext(int(M_exact), N, BM, BN) if (pred and M_exact is not None) else ""
        tY_init = _emit_out_tensor_b16("Y", "%Y", N, ext_m, ext_n, tc_bf16)
        sc_epi = _emit_nax_epilogue_f32("%pre_f", has_softcap, epilogue_spec, "nfk", "%fin_f")
        vec_pub = pub_mode and (not accum_out) and ((N % 4) == 0) and ((BN % 4) == 0) and ((n_col_offset % 4) == 0) and (BM * BN * 2 <= 16384)
        sm_pub_decl = f"{sm_pub} = internal addrspace(3) global [{BM * BN} x bfloat] undef, align 16\n" if vec_pub else ""
        sm_pub_init = f"  %sm_pub_base = getelementptr inbounds [{BM * BN} x bfloat], [{BM * BN} x bfloat] addrspace(3)* {sm_pub}, i64 0, i64 0\n" if vec_pub else ""

        if pub_mode and not accum_out:
            accum_load, store_init = "", ""
            st_ir = _emit_pub_tg_stage(bn_sh, "%bf", "%sm_pub_base") if vec_pub else _emit_pub_volatile_store(N, ext_m, ext_n, pred)
            accum_body = f"  %pre_f = fadd fast float %val_f, 0.000000e+00\n{sc_epi}  %bf = fptrunc float %fin_f to bfloat\n{st_ir}"
        elif accum_out:
            accum_load, store_init = f"{tY_init}{ct_d.load_dv_b16('%d_raw', '%tY_raw', '%nt')}\n", ""
            accum_body = f"{ct_d.ptr('%dp', '%d_raw', '%i')}\n  %dp_b = bitcast i8* %dp to bfloat*\n  %old_bf = load bfloat, bfloat* %dp_b, align 2\n  %old_f = fpext bfloat %old_bf to float\n  %pre_f = fadd fast float %old_f, %val_f\n{sc_epi}  %bf = fptrunc float %fin_f to bfloat\n  store bfloat %bf, bfloat* %dp_b, align 2\n"
        else:
            accum_load, store_init = "", tY_init
            accum_body = f"  %pre_f = fadd fast float %val_f, 0.000000e+00\n{sc_epi}  %bf = fptrunc float %fin_f to bfloat\n{ct_d.ptr('%dp', '%d_raw', '%i')}\n  %dp_b = bitcast i8* %dp to bfloat*\n  store bfloat %bf, bfloat* %dp_b, align 2\n"

        pub_sig = ", i64 addrspace(1)* noundef %pub_ring, i32 addrspace(1)* noundef %pub_done, i32 addrspace(1)* noundef readonly %pub_cfg" if pub_mode else ""
        if is_bf16:
            sm_g, scale_ld, epi_pred = sm_pub_decl, "", "%entry"
            sig = f'bfloat addrspace(1)* noundef "air-buffer-no-alias" %X, bfloat addrspace(1)* noundef "air-buffer-no-alias" %W, bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y{sc_arg}{pub_sig}, {"i32 noundef %tid, " if pub_mode else ""}<2 x i32> noundef %group'
            coord_al = "  %coord = alloca [2 x i32], align 4\n" if pub_mode else ""
            post_mm = (_emit_coord_ptrs() + "\n") if pub_mode else ""
            bfc = (f"{ct_c.coord('%c_raw', '%i', '%coord_i8', dt_i32, '%nt')}\n  %lc = load i32, i32* %coord_0, align 4\n  %lr = load i32, i32* %coord_1, align 4\n") if pub_mode else ""
            epi_val = f"{bfc}{ct_c.ptr('%cp', '%c_raw', '%i')}\n  %cp_f = bitcast i8* %cp to float*\n  %val_f = load float, float* %cp_f, align 4\n"
        else:
            if BM > nsg * 32 or BN > nsg * 32:
                raise ValueError(f"emit_nax_fullk_gemm i8/i4 scale load requires BM={BM}, BN={BN} <= max_wg={nsg * 32}")
            sm_g = f"{sm_sx} = internal addrspace(3) global [{BM} x float] undef, align 4\n{sm_sw} = internal addrspace(3) global [{BN} x float] undef, align 4\n{sm_pub_decl}"
            sig = f'i8 addrspace(1)* noundef "air-buffer-no-alias" %X, i8 addrspace(1)* noundef "air-buffer-no-alias" %W, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SX, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SW, bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y{sc_arg}{pub_sig}, i32 noundef %tid, <2 x i32> noundef %group'
            coord_al, epi_pred = "  %coord = alloca [2 x i32], align 4\n", "%do_mm"
            scale_ld = _emit_tg_scale_load_ir(BM, BN, ext_m, ext_n, "%SX", "%SW", sm_sx, sm_sw)
            post_mm = "  call void @air.wg.barrier(i32 2, i32 1) #15\n" + _emit_coord_ptrs() + "\n"
            epi_val = (
                f"{ct_c.coord('%c_raw', '%i', '%coord_i8', dt_i32, '%nt')}\n  %lc = load i32, i32* %coord_0, align 4\n  %lr = load i32, i32* %coord_1, align 4\n"
                f"{ct_c.ptr('%cp', '%c_raw', '%i')}\n  %cp_i = bitcast i8* %cp to i32*\n  %ci = load i32, i32* %cp_i, align 4\n"
                f"  %cf = call fast float @air.convert.f.f32.s.i32(i32 %ci) #11\n"
                f"  %lr64 = zext i32 %lr to i64\n  %sxp = getelementptr inbounds [{BM} x float], [{BM} x float] addrspace(3)* {sm_sx}, i64 0, i64 %lr64\n  %sx = load float, float addrspace(3)* %sxp, align 4\n"
                f"  %lc64 = zext i32 %lc to i64\n  %swp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_sw}, i64 0, i64 %lc64\n  %sw = load float, float addrspace(3)* %swp, align 4\n"
                f"  %m0 = fmul fast float %cf, %sx\n  %val_f = fmul fast float %m0, %sw\n"
            )
        ab_ir = _emit_nax_ab_tensors(
            K=K, N=N, k_len=K, ext_m=ext_m, ext_n=ext_n, is_bf16=is_bf16, b_is_i4=b_is_i4,
            tc_a=tc_a, tc_b=tc_b, trans_a=trans_a, trans_b=trans_b, m_stride=M_exact,
        )
        if pub_mode and not accum_out:
            flush_ir = _emit_vec_pub_flush_ir(BM, BN, N, nsg * 32, ext_m, ext_n, pred, "%Y", sm_base_ptr="%sm_pub_base", pfx="fk_vp") if vec_pub else ""
            eff_sc = sync_contract if sync_contract is not None else getattr(plan, "sync_contract", None)
            do_store = flush_ir + _emit_air_pub_epilogue_ir("%gx", pfx="fkpub", sync_contract=eff_sc)
        else:
            do_store = f"{store_init}{ct_d.store_dv_b16('%d_raw', '%tY_raw', '%nt')}\n"
        epi_loop = ct_c.iter_loop("epi", epi_pred, "do_store", "%c_raw", "%num_el", "%nt", epi_val + accum_body)
        ir = (
            f"\n{ct_c.desc_const(desc_g)}\n{sm_g}{ct_c.sz_fn(sz_c, sg_sh)}\n{ct_d.sz_fn(sz_d, sg_sh)}\n"
            f"define void @{name}({sig}) local_unnamed_addr #0 {{\nentry:\n{coord_al}{_emit_strided_allocas('A', 'B', 'Y')}\n"
            f"  %desc = alloca {_DESC_TY}, align 4\n  %tsz = tail call i64 @mesh_tensor_size() #9\n"
            f"  %tA_raw = alloca i8, i64 %tsz, align 8\n  %tB_raw = alloca i8, i64 %tsz, align 8\n  %tY_raw = alloca i8, i64 %tsz, align 8\n"
            f"  %csz = tail call i64 {sz_c}() #9\n  %c_raw = alloca i8, i64 %csz, align 4\n"
            f"  %dsz = tail call i64 {sz_d}() #9\n  %d_raw = alloca i8, i64 %dsz, align 2\n"
            f"{sm_pub_init}{sc_load}  %gx = extractelement <2 x i32> %group, i64 0\n  %row0 = shl i32 %gx, {bm_sh}\n"
            f"  %gy = extractelement <2 x i32> %group, i64 1\n  %col0_base = shl i32 %gy, {bn_sh}\n  %col0 = add nuw i32 %col0_base, {n_col_offset}\n"
            f"{clamp_ext}{scale_ld}  %row0_64 = zext i32 %row0 to i64\n  %col0_64 = zext i32 %col0 to i64\n{ab_ir}"
            f"  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11\n  %nt = shl i32 %sgsz, {sg_sh}\n"
            f"{ct_c.init('%c_raw', '%nt')}\n{_ct_desc_copy('%desc', desc_g, 'desc')}\n{ct_c.ptr('%c_base', '%c_raw', -1)}\n"
            f"{_ct_run(op_run, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}\n"
            f"{post_mm}{ct_d.init('%d_raw', '%nt')}\n{accum_load}{ct_c.num('%num_el', '%c_raw', '%nt')}\n  br label %epi_hdr\n"
            f"{epi_loop}\ndo_store:\n{do_store}  ret void\n}}\n"
        )
        return self._register(AirKernelSpec(name, kind, nsg * 32, dyn_args=pub_dyn_args), ir)

    def emit_nax_mixed_radix_gemm(
        self, name: str, K: int, N_logical: int, BM: int, BN: int, *,
        pack_mode: str = "1x2", K_win: Optional[int] = None, nsg: int = 4,
        pub_mode: bool = False, sync_contract: Any = None, plan: Any = None,
    ) -> AirKernelSpec:
        """Carry-free homomorphic mixed-radix packed NAX ``i8 x i8 -> i32`` GEMM (``1x2`` Base-64 or ``2x2`` Base-(8,64))."""
        if pack_mode not in ("1x2", "2x2"):
            raise ValueError(f"Unsupported mixed-radix pack_mode={pack_mode!r}; expected '1x2' or '2x2'")
        if BM not in (32, 64, 128) or BN not in (32, 64, 128) or nsg not in (1, 2, 4):
            raise ValueError(f"Unsupported mixed-radix tile BM={BM}, BN={BN}, nsg={nsg}")
        if N_logical % (2 * BN) != 0 or K <= 0:
            raise ValueError(f"Mixed-radix GEMM requires N_logical % (2*BN) == 0 and K > 0, got N={N_logical}, BN={BN}, K={K}")
        is_2x2 = pack_mode == "2x2"
        eff_kwin = int(K) if K_win is None else max(1, int(K_win))
        single_shot = eff_kwin >= K
        n_sx, n_sw, n_thr = (2 * BM if is_2x2 else BM), 2 * BN, nsg * 32
        dyn_args: Tuple[Tuple[str, str, str], ...] = (
            ("buf_r", "i8", "X"), ("buf_r", "i8", "W_pk"), ("buf_r", "float", "SX"), ("buf_r", "float", "SW"), ("buf_rw", "bfloat", "Y"),
        ) + ((("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")) if pub_mode else ()) + (("tid", "", "tid"), ("group_u2", "", "group"))
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", n_thr, dyn_args=dyn_args)

        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_i8, dt_i32, tc_i8 = dc["i8"], dc["i32"], tdc["i8"]
        op_run = _NAX_OP_RUN[("i8", "i8")]
        ct_c = _CtCfg(BM, BN, _BK_FULL, dt_i8, dt_i8, dt_i32, ta=0, tb=1, rel=0, mode=0)
        sg_sh, bm_sh, bn_sh = _log2_exact(nsg), _log2_exact(BM), _log2_exact(BN)
        sm_sx, sm_sw, desc_g, sz_c = f"@{name}_sx", f"@{name}_sw", f"@{name}_desc", f"@{name}_szc"
        lm, ln = n_sx, n_sw
        sram_cap = int(getattr(self.cap, "max_threadgroup_memory_bytes", 32768) or 32768)
        vec_pub = bool(plan.vec_pub) if (plan is not None and hasattr(plan, "vec_pub")) else (pub_mode and (N_logical % 4) == 0 and (ln % 4) == 0 and (lm * ln * 2 + (n_sx + n_sw) * 4) <= sram_cap)
        sm_pub = f"@{name}_pub"
        sm_pub_decl = f"{sm_pub} = internal addrspace(3) global [{lm * ln} x bfloat] undef, align 16\n" if vec_pub else ""
        sm_pub_init = f"  %sm_pub_base = getelementptr inbounds [{lm * ln} x bfloat], [{lm * ln} x bfloat] addrspace(3)* {sm_pub}, i64 0, i64 0\n  %sm_pub_i32 = bitcast bfloat addrspace(3)* %sm_pub_base to i32 addrspace(3)*\n" if vec_pub else ""
        ln_i32_sh = _log2_exact(ln // 2)

        def _scale_ld(n_sc: int, buf: str, sm: str, base: str, tag: str) -> str:
            ls: List[str] = []
            for it in range((n_sc + n_thr - 1) // n_thr):
                off = it * n_thr
                body = (
                    f"  %{tag}i{it} = add nuw i32 %tid, {off}\n  %{tag}g{it} = add nuw i32 {base}, %{tag}i{it}\n"
                    f"  %{tag}g64_{it} = zext i32 %{tag}g{it} to i64\n  %{tag}p{it} = getelementptr inbounds float, float addrspace(1)* {buf}, i64 %{tag}g64_{it}\n"
                    f"  %{tag}v{it} = load float, float addrspace(1)* %{tag}p{it}, align 4\n  %{tag}l64_{it} = zext i32 %{tag}i{it} to i64\n"
                    f"  %{tag}sp{it} = getelementptr inbounds [{n_sc} x float], [{n_sc} x float] addrspace(3)* {sm}, i64 0, i64 %{tag}l64_{it}\n"
                    f"  store float %{tag}v{it}, float addrspace(3)* %{tag}sp{it}, align 4\n"
                )
                if off + n_thr <= n_sc:
                    ls.append(body)
                else:
                    ls.append(f"  %{tag}ok{it} = icmp ult i32 %tid, {n_sc - off}\n  br i1 %{tag}ok{it}, label %l{tag}_{it}, label %c{tag}_{it}\nl{tag}_{it}:\n{body}  br label %c{tag}_{it}\nc{tag}_{it}:\n")
            return "".join(ls)

        def _extract(pfx: str) -> str:
            if not is_2x2:
                return f"  %{pfx}cb = add nsw i32 %ci, 32\n  %{pfx}s1 = ashr i32 %{pfx}cb, 6\n  %{pfx}s1s = shl nsw i32 %{pfx}s1, 6\n  %{pfx}s0 = sub nsw i32 %ci, %{pfx}s1s\n"
            return (
                f"  %{pfx}q1b = add nsw i32 %ci, 4\n  %{pfx}q1 = ashr i32 %{pfx}q1b, 3\n  %{pfx}q1s = shl nsw i32 %{pfx}q1, 3\n  %{pfx}s00 = sub nsw i32 %ci, %{pfx}q1s\n"
                f"  %{pfx}q2b = add nsw i32 %{pfx}q1, 4\n  %{pfx}q2 = ashr i32 %{pfx}q2b, 3\n  %{pfx}q2s = shl nsw i32 %{pfx}q2, 3\n  %{pfx}s10 = sub nsw i32 %{pfx}q1, %{pfx}q2s\n"
                f"  %{pfx}q3b = add nsw i32 %{pfx}q2, 4\n  %{pfx}s11 = ashr i32 %{pfx}q3b, 3\n  %{pfx}q3s = shl nsw i32 %{pfx}s11, 3\n  %{pfx}s01 = sub nsw i32 %{pfx}q2, %{pfx}q3s\n"
            )

        lanes = ("00", "10", "01", "11") if is_2x2 else ("0", "1")
        if single_shot:
            acc_allocas, epi_pred = "", "%do_compute"
            compute_ir = (
                f"  %x_row = mul nuw i64 %row0_64, {K}\n  %x_p = getelementptr inbounds i8, i8 addrspace(1)* %X, i64 %x_row\n"
                f"{_emit_strided_tensor_2d('A', '%x_p', K, BM, 1, K, tc_i8)}\n"
                f"  %w_row = mul nuw i64 %col0_64, {K}\n  %w_p = getelementptr inbounds i8, i8 addrspace(1)* %W_pk, i64 %w_row\n"
                f"{_emit_strided_tensor_2d('B', '%w_p', K, BN, 1, K, tc_i8)}\n"
                f"{ct_c.init('%c_raw', '%nt')}\n{_ct_desc_copy('%desc', desc_g, 'desc')}\n{ct_c.ptr('%c_base', '%c_raw', -1)}\n"
                f"{_ct_run(op_run, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}\n  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                f"{_emit_coord_ptrs()}\n{ct_c.num('%num_el', '%c_raw', '%nt')}\n  br label %epi_hdr\n"
            )
            load_lanes = f"{ct_c.ptr('%cp', '%c_raw', '%i')}\n  %cp_i = bitcast i8* %cp to i32*\n  %ci = load i32, i32* %cp_i, align 4\n{_extract('')}"
        else:
            epi_pred = "%k_done"
            acc_allocas = "".join(f"  %acc{t}_raw = alloca i8, i64 %csz, align 4\n" for t in lanes)
            zero_body = "".join(f"{ct_c.ptr(f'%z{t}p', f'%acc{t}_raw', '%zi')}\n  %z{t}i = bitcast i8* %z{t}p to i32*\n  store i32 0, i32* %z{t}i, align 4\n" for t in lanes)
            acc_add = "".join(f"{ct_c.ptr(f'%a{t}p', f'%acc{t}_raw', '%ei')}\n  %a{t}i = bitcast i8* %a{t}p to i32*\n  %a{t}o = load i32, i32* %a{t}i, align 4\n  %a{t}n = add nsw i32 %a{t}o, %e_s{t}\n  store i32 %a{t}n, i32* %a{t}i, align 4\n" for t in lanes)
            compute_ir = (
                f"  %x_row = mul nuw i64 %row0_64, {K}\n  %w_row = mul nuw i64 %col0_64, {K}\n{ct_c.init('%c_raw', '%nt')}\n"
                + "".join(f"{ct_c.init(f'%acc{t}_raw', '%nt')}\n" for t in lanes)
                + f"{_ct_desc_copy('%desc', desc_g, 'desc')}\n{ct_c.ptr('%c_base', '%c_raw', -1)}\n{ct_c.num('%num_el', '%c_raw', '%nt')}\n"
                f"  br label %z0_hdr\nz0_hdr:\n  %zi = phi i16 [ 0, %do_compute ], [ %zi_n, %z0_body ]\n  %z0_dn = icmp eq i16 %zi, %num_el\n  br i1 %z0_dn, label %k_hdr, label %z0_body\nz0_body:\n{zero_body}  %zi_n = add nuw i16 %zi, 1\n  br label %z0_hdr, !llvm.loop !99\n"
                f"k_hdr:\n  %k0 = phi i32 [ 0, %z0_hdr ], [ %k0_n, %k_latch ]\n  %k_dn = icmp uge i32 %k0, {K}\n  br i1 %k_dn, label %k_done, label %k_body\nk_body:\n"
                f"  %k_rem = sub nuw i32 {K}, %k0\n  %k_lt = icmp ult i32 %k_rem, {eff_kwin}\n  %k_cur = select i1 %k_lt, i32 %k_rem, i32 {eff_kwin}\n  %k0_64 = zext i32 %k0 to i64\n"
                f"  %x_off = add nuw i64 %x_row, %k0_64\n  %x_p = getelementptr inbounds i8, i8 addrspace(1)* %X, i64 %x_off\n{_emit_strided_tensor_2d('A', '%x_p', '%k_cur', BM, 1, K, tc_i8)}\n"
                f"  %w_off = add nuw i64 %w_row, %k0_64\n  %w_p = getelementptr inbounds i8, i8 addrspace(1)* %W_pk, i64 %w_off\n{_emit_strided_tensor_2d('B', '%w_p', '%k_cur', BN, 1, K, tc_i8)}\n"
                f"{_ct_run(op_run, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}\n  br label %ext_hdr\next_hdr:\n"
                f"  %ei = phi i16 [ 0, %k_body ], [ %ei_n, %ext_body ]\n  %ext_dn = icmp eq i16 %ei, %num_el\n  br i1 %ext_dn, label %k_latch, label %ext_body\next_body:\n"
                f"{ct_c.ptr('%cp', '%c_raw', '%ei')}\n  %cp_i = bitcast i8* %cp to i32*\n  %ci = load i32, i32* %cp_i, align 4\n{_extract('e_')}{acc_add}  %ei_n = add nuw i16 %ei, 1\n  br label %ext_hdr, !llvm.loop !99\n"
                f"k_latch:\n  %k0_n = add nuw i32 %k0, {eff_kwin}\n  br label %k_hdr\nk_done:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n{_emit_coord_ptrs()}\n  br label %epi_hdr\n"
            )
            load_lanes = "".join(f"{ct_c.ptr(f'%ep_a{t}p', f'%acc{t}_raw', '%i')}\n  %ep_a{t}i = bitcast i8* %ep_a{t}p to i32*\n  %s{t} = load i32, i32* %ep_a{t}i, align 4\n" for t in lanes)

        def _st32(pk: str, ep: str, tag: str) -> str:
            return (
                f"  %{tag}_p32 = bitcast bfloat addrspace(1)* {ep} to i32 addrspace(1)*\n"
                + (f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 {pk}, i32 addrspace(1)* noundef align 4 %{tag}_p32) #9\n" if pub_mode else f"  store i32 {pk}, i32 addrspace(1)* %{tag}_p32, align 4\n")
            )

        def _stage_i32(pk: str, lr_v: str, lc_v: str, tag: str) -> str:
            return (
                f"  %{tag}_sr = zext i32 {lr_v} to i64\n  %{tag}_sc = zext i32 {lc_v} to i64\n"
                f"  %{tag}_sro = shl nuw i64 %{tag}_sr, {ln_i32_sh}\n  %{tag}_si = or i64 %{tag}_sro, %{tag}_sc\n"
                f"  %{tag}_sp = getelementptr inbounds i32, i32 addrspace(3)* %sm_pub_i32, i64 %{tag}_si\n"
                f"  store i32 {pk}, i32 addrspace(3)* %{tag}_sp, align 4\n"
            )

        if not is_2x2:
            out_store_1x2 = (
                _stage_i32("%pk32", "%lr", "%lc", "y")
                if vec_pub
                else (
                    f"  %gr = add nuw i32 %row0, %lr\n  %gc = add nuw i32 %lcol0, %lc2\n  %gr64 = zext i32 %gr to i64\n  %gc64 = zext i32 %gc to i64\n"
                    f"  %y_rr = mul nuw i64 %gr64, {N_logical}\n  %y_idx = add nuw i64 %y_rr, %gc64\n  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_idx\n{_st32('%pk32', '%y_ep', 'y')}"
                )
            )
            epi_body = (
                f"{ct_c.coord('%c_raw', '%i', '%coord_i8', dt_i32, '%nt')}\n  %lc = load i32, i32* %coord_0, align 4\n  %lr = load i32, i32* %coord_1, align 4\n{load_lanes}"
                f"  %f0 = call fast float @air.convert.f.f32.s.i32(i32 %s0) #11\n  %f1 = call fast float @air.convert.f.f32.s.i32(i32 %s1) #11\n"
                f"  %lr64 = zext i32 %lr to i64\n  %sxp = getelementptr inbounds [{n_sx} x float], [{n_sx} x float] addrspace(3)* {sm_sx}, i64 0, i64 %lr64\n  %sx = load float, float addrspace(3)* %sxp, align 4\n"
                f"  %lc2 = shl nuw i32 %lc, 1\n  %lc2_0 = zext i32 %lc2 to i64\n  %lc2_1 = or i64 %lc2_0, 1\n"
                f"  %swp0 = getelementptr inbounds [{n_sw} x float], [{n_sw} x float] addrspace(3)* {sm_sw}, i64 0, i64 %lc2_0\n  %sw0 = load float, float addrspace(3)* %swp0, align 4\n"
                f"  %swp1 = getelementptr inbounds [{n_sw} x float], [{n_sw} x float] addrspace(3)* {sm_sw}, i64 0, i64 %lc2_1\n  %sw1 = load float, float addrspace(3)* %swp1, align 4\n"
                f"  %m0a = fmul fast float %f0, %sx\n  %v0 = fmul fast float %m0a, %sw0\n  %m1a = fmul fast float %f1, %sx\n  %v1 = fmul fast float %m1a, %sw1\n"
                f"  %bf0 = fptrunc float %v0 to bfloat\n  %bf1 = fptrunc float %v1 to bfloat\n  %u0 = bitcast bfloat %bf0 to i16\n  %u1 = bitcast bfloat %bf1 to i16\n"
                f"  %u0_32 = zext i16 %u0 to i32\n  %u1_32 = zext i16 %u1 to i32\n  %u1_hi = shl nuw i32 %u1_32, 16\n  %pk32 = or i32 %u0_32, %u1_hi\n"
                f"{out_store_1x2}"
            )
            a_base_ir, a_scale_base = "", "%row0"
        else:
            out_store_2x2 = (
                f"  %lr2_p1 = or i32 %lr2, 1\n{_stage_i32('%pk0', '%lr2', '%lc', 'y0')}{_stage_i32('%pk1', '%lr2_p1', '%lc', 'y1')}"
                if vec_pub
                else (
                    f"  %gr0 = add nuw i32 %lrow0, %lr2\n  %gc = add nuw i32 %lcol0, %lc2\n  %gr0_64 = zext i32 %gr0 to i64\n  %gc_64 = zext i32 %gc to i64\n"
                    f"  %y0_rr = mul nuw i64 %gr0_64, {N_logical}\n  %y0_idx = add nuw i64 %y0_rr, %gc_64\n  %y1_idx = add nuw i64 %y0_idx, {N_logical}\n"
                    f"  %y0_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y0_idx\n  %y1_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y1_idx\n"
                    f"{_st32('%pk0', '%y0_ep', 'y0')}{_st32('%pk1', '%y1_ep', 'y1')}"
                )
            )
            epi_body = (
                f"{ct_c.coord('%c_raw', '%i', '%coord_i8', dt_i32, '%nt')}\n  %lc = load i32, i32* %coord_0, align 4\n  %lr = load i32, i32* %coord_1, align 4\n{load_lanes}"
                + "".join(f"  %f{t} = call fast float @air.convert.f.f32.s.i32(i32 %s{t}) #11\n" for t in lanes)
                + f"  %lr2 = shl nuw i32 %lr, 1\n  %lr2_0 = zext i32 %lr2 to i64\n  %lr2_1 = or i64 %lr2_0, 1\n"
                f"  %sxp0 = getelementptr inbounds [{n_sx} x float], [{n_sx} x float] addrspace(3)* {sm_sx}, i64 0, i64 %lr2_0\n  %sx0 = load float, float addrspace(3)* %sxp0, align 4\n"
                f"  %sxp1 = getelementptr inbounds [{n_sx} x float], [{n_sx} x float] addrspace(3)* {sm_sx}, i64 0, i64 %lr2_1\n  %sx1 = load float, float addrspace(3)* %sxp1, align 4\n"
                f"  %lc2 = shl nuw i32 %lc, 1\n  %lc2_0 = zext i32 %lc2 to i64\n  %lc2_1 = or i64 %lc2_0, 1\n"
                f"  %swp0 = getelementptr inbounds [{n_sw} x float], [{n_sw} x float] addrspace(3)* {sm_sw}, i64 0, i64 %lc2_0\n  %sw0 = load float, float addrspace(3)* %swp0, align 4\n"
                f"  %swp1 = getelementptr inbounds [{n_sw} x float], [{n_sw} x float] addrspace(3)* {sm_sw}, i64 0, i64 %lc2_1\n  %sw1 = load float, float addrspace(3)* %swp1, align 4\n"
                f"  %m00 = fmul fast float %f00, %sx0\n  %v00 = fmul fast float %m00, %sw0\n  %m01 = fmul fast float %f01, %sx0\n  %v01 = fmul fast float %m01, %sw1\n"
                f"  %m10 = fmul fast float %f10, %sx1\n  %v10 = fmul fast float %m10, %sw0\n  %m11 = fmul fast float %f11, %sx1\n  %v11 = fmul fast float %m11, %sw1\n"
                f"  %bf00 = fptrunc float %v00 to bfloat\n  %bf01 = fptrunc float %v01 to bfloat\n  %bf10 = fptrunc float %v10 to bfloat\n  %bf11 = fptrunc float %v11 to bfloat\n"
                f"  %u00 = bitcast bfloat %bf00 to i16\n  %u01 = bitcast bfloat %bf01 to i16\n  %u10 = bitcast bfloat %bf10 to i16\n  %u11 = bitcast bfloat %bf11 to i16\n"
                f"  %u00_32 = zext i16 %u00 to i32\n  %u01_32 = zext i16 %u01 to i32\n  %u01_hi = shl nuw i32 %u01_32, 16\n  %pk0 = or i32 %u00_32, %u01_hi\n"
                f"  %u10_32 = zext i16 %u10 to i32\n  %u11_32 = zext i16 %u11 to i32\n  %u11_hi = shl nuw i32 %u11_32, 16\n  %pk1 = or i32 %u10_32, %u11_hi\n"
                f"{out_store_2x2}"
            )
            a_base_ir, a_scale_base = "  %lrow0 = shl i32 %row0, 1\n", "%lrow0"

        pub_sig = ", i64 addrspace(1)* noundef %pub_ring, i32 addrspace(1)* noundef %pub_done, i32 addrspace(1)* noundef readonly %pub_cfg" if pub_mode else ""
        sig = f'i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %X, i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W_pk, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SX, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SW, bfloat addrspace(1)* nocapture noundef "air-buffer-no-alias" %Y{pub_sig}, i32 noundef %tid, <2 x i32> noundef %group'
        eff_sc = sync_contract if sync_contract is not None else getattr(plan, "sync_contract", None)
        flush_ir = _emit_vec_pub_flush_ir(lm, ln, N_logical, n_thr, str(lm), str(ln), False, "%Y", sm_base_ptr="%sm_pub_base", pfx="mr_vp", row_base=a_scale_base, col_base="%lcol0") if vec_pub else ""
        do_store = (flush_ir + _emit_air_pub_epilogue_ir("%gx", pfx="mrpub", sync_contract=eff_sc)) if pub_mode else ""
        epi_loop = ct_c.iter_loop("epi", epi_pred, "do_store", "%c_raw", "%num_el", "%nt", epi_body)
        ir = (
            f"\n{ct_c.desc_const(desc_g)}\n{sm_sx} = internal addrspace(3) global [{n_sx} x float] undef, align 4\n"
            f"{sm_sw} = internal addrspace(3) global [{n_sw} x float] undef, align 4\n{sm_pub_decl}{ct_c.sz_fn(sz_c, sg_sh)}\n"
            f"define void @{name}({sig}) local_unnamed_addr #0 {{\nentry:\n  %coord = alloca [2 x i32], align 4\n{_emit_strided_allocas('A', 'B')}\n"
            f"  %desc = alloca {_DESC_TY}, align 4\n  %tsz = tail call i64 @mesh_tensor_size() #9\n  %tA_raw = alloca i8, i64 %tsz, align 8\n  %tB_raw = alloca i8, i64 %tsz, align 8\n"
            f"  %csz = tail call i64 {sz_c}() #9\n  %c_raw = alloca i8, i64 %csz, align 4\n{acc_allocas}{sm_pub_init}"
            f"  %gx = extractelement <2 x i32> %group, i64 0\n  %row0 = shl i32 %gx, {bm_sh}\n{a_base_ir}"
            f"  %gy = extractelement <2 x i32> %group, i64 1\n  %col0 = shl i32 %gy, {bn_sh}\n  %lcol0 = shl i32 %col0, 1\n"
            f"{_scale_ld(n_sx, '%SX', sm_sx, a_scale_base, 'sa')}{_scale_ld(n_sw, '%SW', sm_sw, '%lcol0', 'sb')}"
            f"  br label %do_compute\ndo_compute:\n  %row0_64 = zext i32 %row0 to i64\n  %col0_64 = zext i32 %col0 to i64\n"
            f"  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11\n  %nt = shl i32 %sgsz, {sg_sh}\n{compute_ir}{epi_loop}\ndo_store:\n{do_store}  ret void\n}}\n"
        )
        return self._register(AirKernelSpec(name, "air_dyn", n_thr, dyn_args=dyn_args), ir)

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
        if BM not in (16, 32, 64, 128) or BN not in (16, 32, 64, 128) or nsg not in (1, 2, 4) or (BN % nsg) != 0:
            raise ValueError(f"Unsupported NAX codec tile BM={BM}, BN={BN}, nsg={nsg}")
        _check_plan_tile("emit_nax_codec_gemm", plan, BM, BN, nsg)
        if not eff_strata or any(kl <= 0 or (kl % 64) != 0 for _, kl, _, _ in eff_strata):
            raise ValueError(f"NAX codec GEMM requires 64-aligned positive K strata, got {[(ks, kl) for ks, kl, _, _ in eff_strata]}")
        eff_bk = int(bk_step) if bk_step is not None else (int(plan.bk) if plan is not None else 64)
        if eff_bk < 64 or (eff_bk & (eff_bk - 1)) != 0 or any((kl % eff_bk) != 0 for _, kl, _, _ in eff_strata):
            raise ValueError(f"NAX codec GEMM infeasible bk_step={eff_bk} for K strata {[(ks, kl) for ks, kl, _, _ in eff_strata]}")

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
            sig_parts.extend(["i64 addrspace(1)* noundef %pub_ring", "i32 addrspace(1)* noundef %pub_done", "i32 addrspace(1)* noundef readonly %pub_cfg"])
        dyn_args_list.extend([("tid", "", "tid"), ("group_u2", "", "group")])
        sig_parts.extend(["i32 noundef %tid", "<2 x i32> noundef %group"])
        dyn_args = tuple(dyn_args_list)
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", nsg * 32, dyn_args=dyn_args)

        pred = M_exact is not None and ((M_exact % BM) != 0 or (N % BN) != 0)
        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_bf16, dt_f32, dt_i32, tc_bf16 = dc["bf16"], dc["f32"], dc["i32"], tdc["bf16"]
        ct_c = _CtCfg(BM, BN, eff_bk, dt_bf16, dt_bf16, dt_f32, 0, 1, 1, 1)
        ct_d = ct_c.with_dtd(dt_bf16)
        sg_sh, bm_sh, bn_sh = _log2_exact(nsg), _log2_exact(BM), _log2_exact(BN)
        bk_sh, sub_blks, rows_per_sg = _log2_exact(eff_bk), eff_bk // 64, BN // nsg
        sb_slot_elems, sb_total_elems = BN * eff_bk, 2 * BN * eff_bk
        if lut_budget_bytes is not None:
            lut_budget = max(0, int(lut_budget_bytes))
        elif plan is not None and int(getattr(plan, "lut_sram_bytes", 0)) > 0:
            lut_budget = int(plan.lut_sram_bytes)
        elif sram_budget_bytes is not None:
            lut_budget = max(0, int(sram_budget_bytes) - sb_total_elems * 2)
        else:
            lut_budget = 0
        if sram_budget_bytes is not None and (sb_total_elems * 2) > int(sram_budget_bytes):
            raise ValueError(f"NAX codec GEMM sB SRAM ({sb_total_elems * 2} B) exceeds sram_budget_bytes={sram_budget_bytes}")

        desc_g, sm_sb, sz_c, sz_d = f"@{name}_desc", f"@{name}_sb", f"@{name}_szc", f"@{name}_szd"
        ext_m, ext_n = ("%s_rows", "%s_cols") if pred else (str(BM), str(BN))
        clamp_ext = _emit_clamp_ext(int(M_exact), N, BM, BN) if (pred and M_exact is not None) else ""
        sc_epi = _emit_nax_epilogue_f32("%pre_f", False, epilogue_spec, "ncd", "%fin_f")
        tY_init = _emit_out_tensor_b16("Y", "%Y", N, ext_m, ext_n, tc_bf16)

        stratum_ir_blocks: List[str] = []
        tg_lut_globals: List[str] = []
        tg_lut_preload_ir: List[str] = []
        lut_seq = used_lut_bytes = 0
        for si, (k_start, k_len, micro, wpfx) in enumerate(eff_strata):
            n_ksteps, nkb, dpfx = k_len // eff_bk, k_len // 64, f"dec_s{si}"
            next_lbl = f"s{si + 1}_pre" if si + 1 < len(eff_strata) else "epi_start"
            gep_lines: List[str] = []
            tg_lut_map: Dict[str, str] = {}
            for sp in micro.inputs:
                if sp.is_scalar:
                    continue
                _mty, ir_ty, eb = _DT_MAP.get(sp.dtype, ("u8", "i8", 1))
                anm = f"{wpfx}{sp.name}"
                if sp.role == "lut" and ir_ty in ("float", "i8") and 0 < int(sp.block_bytes) and (used_lut_bytes + int(sp.block_bytes)) <= lut_budget:
                    n_el, sm_l, tg_p = max(1, int(sp.block_bytes) // eb), f"@{name}_lut_{lut_seq}", f"%tg_lut_p_{lut_seq}"
                    tg_lut_globals.append(f"{sm_l} = internal addrspace(3) global [{n_el} x {ir_ty}] undef, align 16")
                    tg_lut_preload_ir.append(
                        f"  %lut_ok_{lut_seq} = icmp ult i32 %tid, {n_el}\n  br i1 %lut_ok_{lut_seq}, label %lut_ld_{lut_seq}, label %lut_dn_{lut_seq}\nlut_ld_{lut_seq}:\n"
                        f"  %lut_i64_{lut_seq} = zext i32 %tid to i64\n  %lut_gp_{lut_seq} = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %{anm}, i64 %lut_i64_{lut_seq}\n"
                        f"  %lut_v_{lut_seq} = load {ir_ty}, {ir_ty} addrspace(1)* %lut_gp_{lut_seq}, align {eb}\n"
                        f"  %lut_sp_{lut_seq} = getelementptr inbounds [{n_el} x {ir_ty}], [{n_el} x {ir_ty}] addrspace(3)* {sm_l}, i64 0, i64 %lut_i64_{lut_seq}\n"
                        f"  store {ir_ty} %lut_v_{lut_seq}, {ir_ty} addrspace(3)* %lut_sp_{lut_seq}, align {eb}\n  br label %lut_dn_{lut_seq}\nlut_dn_{lut_seq}:\n"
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
                f"{_ct_run(_NAX_TG_RUN_BF16, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%nt')}\n"
                f"  br label %s{si}_k_latch\ns{si}_k_latch:\n  %s{si}_ks_n = add nuw i32 %s{si}_ks, 1\n  br label %s{si}_k_hdr"
            )

        if sram_budget_bytes is not None and (sb_total_elems * 2 + used_lut_bytes) > int(sram_budget_bytes):
            raise ValueError(f"NAX codec GEMM sB+LUT SRAM ({sb_total_elems * 2 + used_lut_bytes} B) exceeds sram_budget_bytes={sram_budget_bytes}")
        coord_al, post_mm = ("  %coord = alloca [2 x i32], align 4\n", _emit_coord_ptrs() + "\n") if pub_mode else ("", "")
        c_load = f"{ct_c.ptr('%cp', '%c_raw', '%i')}\n  %cp_f = bitcast i8* %cp to float*\n  %val_f = load float, float* %cp_f, align 4\n  %pre_f = fadd fast float %val_f, 0.000000e+00\n{sc_epi}  %bf = fptrunc float %fin_f to bfloat\n"
        if pub_mode:
            epi_val = f"{ct_c.coord('%c_raw', '%i', '%coord_i8', dt_i32, '%nt')}\n  %lc = load i32, i32* %coord_0, align 4\n  %lr = load i32, i32* %coord_1, align 4\n{c_load}{_emit_pub_volatile_store(N, ext_m, ext_n, pred)}"
            do_store = _emit_air_pub_epilogue_ir("%gx", pfx="ncpub", sync_contract=getattr(plan, "sync_contract", None))
        else:
            epi_val = f"{c_load}{ct_d.ptr('%dp', '%d_raw', '%i')}\n  %dp_b = bitcast i8* %dp to bfloat*\n  store bfloat %bf, bfloat* %dp_b, align 2\n"
            do_store = f"{tY_init}{ct_d.store_dv_b16('%d_raw', '%tY_raw', '%nt')}\n"

        lut_glob_ir = ("\n".join(tg_lut_globals) + "\n") if tg_lut_globals else ""
        lut_init_ir = ("".join(tg_lut_preload_ir) + "  call void @air.wg.barrier(i32 2, i32 1) #15\n") if tg_lut_preload_ir else ""
        zero_pred = f"%lut_dn_{lut_seq - 1}" if lut_seq > 0 else "%entry"
        epi_loop = ct_c.iter_loop("epi", "%epi_start", "do_store", "%c_raw", "%num_el", "%nt", epi_val)
        ir = (
            f"\n{ct_c.desc_const(desc_g)}\n{sm_sb} = internal addrspace(3) global [{sb_total_elems} x bfloat] undef, align 16\n"
            f"{lut_glob_ir}{ct_c.sz_fn(sz_c, sg_sh)}\n{ct_d.sz_fn(sz_d, sg_sh)}\n"
            f"define void @{name}({', '.join(sig_parts)}) local_unnamed_addr #0 {{\nentry:\n{coord_al}{_emit_strided_allocas('A', 'B', 'Y')}\n"
            f"  %desc = alloca {_DESC_TY}, align 4\n  %tsz = tail call i64 @mesh_tensor_size() #9\n"
            f"  %tA_raw = alloca i8, i64 %tsz, align 8\n  %tB_raw = alloca i8, i64 %tsz, align 8\n  %tY_raw = alloca i8, i64 %tsz, align 8\n"
            f"  %csz = tail call i64 {sz_c}() #9\n  %c_raw = alloca i8, i64 %csz, align 4\n  %dsz = tail call i64 {sz_d}() #9\n  %d_raw = alloca i8, i64 %dsz, align 2\n"
            f"  %gx = extractelement <2 x i32> %group, i64 0\n  %row0 = shl i32 %gx, {bm_sh}\n  %gy = extractelement <2 x i32> %group, i64 1\n  %col0 = shl i32 %gy, {bn_sh}\n"
            f"  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %lane2 = shl nuw i32 %lane, 1\n  %sg_rbase = mul nuw i32 %sg, {rows_per_sg}\n"
            f"{clamp_ext}  %row0_64 = zext i32 %row0 to i64\n  %col0_64 = zext i32 %col0 to i64\n  %x_row_base = mul nuw i64 %row0_64, {K}\n"
            f"{_emit_tensor_meta_setup('A', 1, K, e0=eff_bk, e1=ext_m)}\n{_emit_tensor_meta_setup('B', 1, eff_bk, e0=eff_bk, e1=BN)}\n"
            f"  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11\n  %nt = shl i32 %sgsz, {sg_sh}\n"
            f"{ct_c.init('%c_raw', '%nt')}\n{_ct_desc_copy('%desc', desc_g, 'desc')}\n{ct_c.ptr('%c_base', '%c_raw', -1)}\n{ct_c.num('%num_el', '%c_raw', '%nt')}\n"
            f"{lut_init_ir}  br label %zero_c_hdr\n{ct_c.zero_loop('zero_c_hdr', 'zero_c_body', zero_pred, 's0_pre', '%c_raw', is_f32=True)}\n"
            f"{chr(10).join(stratum_ir_blocks)}\nepi_start:\n{post_mm}{ct_d.init('%d_raw', '%nt')}\n  br label %epi_hdr\n"
            f"{epi_loop}\ndo_store:\n{do_store}  ret void\n}}\n"
        )
        return self._register(AirKernelSpec(name, "air_dyn", nsg * 32, dyn_args=dyn_args), ir)

    def emit_nax_codec_i8_gemm(
        self, name: str, M: int, N: int, K: int, *,
        bulk_kind: str = "int4", k_hi: int = 0, BM: int = 64, BN: int = 64,
        nsg: int = 4, bk_step: Optional[int] = None, sram_budget_bytes: Optional[int] = None,
        plan: Any = None, pub_mode: bool = False, epilogue_spec: Any = None,
    ) -> AirKernelSpec:
        """Unified Apple M5 Max Fast-MMA ``INT8 @ INT8`` NAX codec + ``BlockSplitSum`` GEMM."""
        if bulk_kind not in ("int4", "int6", "lut4_i8", "lut2_i8", "nvfp4", "int8"):
            raise ValueError(f"Unsupported bulk_kind={bulk_kind!r}")
        _check_plan_tile("emit_nax_codec_i8_gemm", plan, BM, BN, nsg)
        k_lo = int(K) - int(k_hi)
        if k_hi < 0 or k_lo <= 0 or (k_lo % 64) != 0 or (k_hi > 0 and (k_hi % 16) != 0):
            raise ValueError(f"Invalid BlockSplit geometry K={K}, k_hi={k_hi}, k_lo={k_lo}")
        max_wg = nsg * 32
        if BM > max_wg or BN > max_wg:
            raise ValueError(f"emit_nax_codec_i8_gemm scale load requires BM={BM}, BN={BN} <= max_wg={max_wg}")
        hw_i4 = (bulk_kind == "int4") and (self.cap.abi_version >= 2) and bool(self.cap.features.get("nax_i8_i4_hw_fullk", False))
        direct_fullk = (bulk_kind == "int8") or hw_i4
        eff_bk = int(bk_step) if bk_step is not None else (int(plan.bk) if plan is not None else 64)
        if eff_bk not in (64, 128) or (k_lo % eff_bk) != 0:
            raise ValueError(f"emit_nax_codec_i8_gemm requires bk_step in (64, 128) dividing k_lo={k_lo}, got bk_step={eff_bk}")
        if k_hi > 0 and (not direct_fullk) and BM * BN * 4 < 2 * BN * eff_bk:
            raise ValueError(f"emit_nax_codec_i8_gemm aliased TG scratch ({BM * BN * 4} B) too small for 2*BN*bk_step={2 * BN * eff_bk} B")
        if (not direct_fullk) and ((BN * (eff_bk // 16)) % max_wg != 0 or (max_wg % BN) != 0):
            raise ValueError(f"emit_nax_codec_i8_gemm infeasible unpack geometry for BN={BN}, bk_step={eff_bk}, max_wg={max_wg}")
        aux_sram = (BM + BN) * 4 + (BN * 4 + 64 if bulk_kind == "nvfp4" else (16 if bulk_kind == "lut4_i8" else (4 if bulk_kind == "lut2_i8" else 0)))
        base_work_sram = BM * BN * 4 if k_hi > 0 else (0 if direct_fullk else 2 * BN * eff_bk)
        vec_pub = pub_mode and ((N % 4) == 0) and ((BN % 4) == 0) and (BM * BN * 2 <= 16384)
        if vec_pub and sram_budget_bytes is not None:
            pub_work_sram = base_work_sram if k_hi > 0 else max(base_work_sram, BM * BN * 2)
            if (aux_sram + pub_work_sram) > int(sram_budget_bytes):
                vec_pub = False
        req_sram = aux_sram + (base_work_sram if (k_hi > 0 or not vec_pub) else max(base_work_sram, BM * BN * 2))
        if sram_budget_bytes is not None and req_sram > int(sram_budget_bytes):
            raise ValueError(f"emit_nax_codec_i8_gemm required TG SRAM ({req_sram} B) exceeds sram_budget_bytes={sram_budget_bytes}")

        bk_sh = _log2_exact(eff_bk)
        bm_sh, bn_sh, sg_sh = _log2_exact(BM), _log2_exact(BN), _log2_exact(nsg)
        cpr = max(1, max_wg // BN)
        cpr_sh, ep_t = _log2_exact(cpr), eff_bk // cpr

        dyn_args_list: List[Tuple[str, str, str]] = []
        sig_parts: List[str] = []
        if k_hi > 0:
            dyn_args_list += [("buf_r", "bfloat", "A_hi"), ("buf_r", "bfloat", "W_hi")]
            sig_parts += ['bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A_hi', 'bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W_hi']
        dyn_args_list += [("buf_r", "i8", "A_lo"), ("buf_r", "u8", "W_data")]
        sig_parts += ['i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A_lo', 'i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W_data']
        if bulk_kind == "nvfp4":
            dyn_args_list += [("buf_r", "u8", "W_scale"), ("buf_r", "float", "W_gscale")]
            sig_parts += ['i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W_scale', 'float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W_gscale']
        elif bulk_kind in ("lut4_i8", "lut2_i8"):
            dyn_args_list.append(("buf_r", "i8", "W_lut"))
            sig_parts.append('i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W_lut')
        dyn_args_list += [("buf_r", "float", "sA"), ("buf_r", "float", "sW"), ("buf_rw", "bfloat", "O")]
        sig_parts += [
            'float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %sA',
            'float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %sW',
            'bfloat addrspace(1)* nocapture noundef "air-buffer-no-alias" %O',
        ]
        if pub_mode:
            dyn_args_list += [("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg")]
            sig_parts += ["i64 addrspace(1)* noundef %pub_ring", "i32 addrspace(1)* noundef %pub_done", "i32 addrspace(1)* noundef readonly %pub_cfg"]
        dyn_args_list += [("tid", "", "tid"), ("group_u2", "", "group")]
        sig_parts += ["i32 noundef %tid", "<2 x i32> noundef %group"]
        dyn_args = tuple(dyn_args_list)
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", max_wg, dyn_args=dyn_args)

        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_bf16, dt_f32, dt_i8, dt_i32 = dc["bf16"], dc["f32"], dc["i8"], dc["i32"]
        dt_b_lo = dc["i4"] if hw_i4 else dt_i8
        tc_bf16, tc_f32, tc_i8 = tdc["bf16"], tdc["f32"], tdc["i8"]
        tc_b_lo = tdc["i4"] if hw_i4 else tc_i8
        desc_hi, desc_lo = f"@{name}_dhi", f"@{name}_dlo"
        sm_c, sm_pub, sm_sa, sm_sw, sm_invsw, sm_lut = f"@{name}_smc", f"@{name}_pub", f"@{name}_sa", f"@{name}_sw", f"@{name}_invsw", f"@{name}_lut"
        sz_hi, sz_lo, sz_d = f"@{name}_szhi", f"@{name}_szlo", f"@{name}_szd"
        sc_epi = _emit_nax_epilogue_f32("%sum_f", False, epilogue_spec, "i8c", "%fin_f")
        lo_bk, lo_rel, lo_mode = (_BK_FULL, 0, 0) if direct_fullk else (eff_bk, 1, 1)
        ct_lo = _CtCfg(BM, BN, lo_bk, dt_i8, dt_b_lo, dt_i32, 0, 1, lo_rel, lo_mode)
        ct_d = ct_lo.with_dtd(dt_bf16)

        sm_c_i8_bytes = max(2 * BN * eff_bk, BM * BN * 2) if (vec_pub and k_hi == 0 and not direct_fullk) else (2 * BN * eff_bk)
        sm_decls = [f"{sm_sa} = internal addrspace(3) global [{BM} x float] undef, align 16", f"{sm_sw} = internal addrspace(3) global [{BN} x float] undef, align 16"]
        if k_hi > 0:
            sm_decls.append(f"{sm_c} = internal addrspace(3) global [{BM * BN} x float] undef, align 16")
        elif not direct_fullk:
            sm_decls.append(f"{sm_c} = internal addrspace(3) global [{sm_c_i8_bytes} x i8] undef, align 16")
        elif vec_pub:
            sm_decls.append(f"{sm_pub} = internal addrspace(3) global [{BM * BN} x bfloat] undef, align 16")

        extra_init: List[str] = []
        if bulk_kind == "nvfp4":
            sm_decls += [f"{sm_invsw} = internal addrspace(3) global [{BN} x float] undef, align 16", f"{sm_lut} = internal addrspace(3) global [16 x i32] undef, align 16"]
            lut_init_stores = "\n".join(
                f"  %e2p_{i} = getelementptr inbounds [16 x i32], [16 x i32] addrspace(3)* {sm_lut}, i64 0, i64 {i}\n  store i32 {v}, i32 addrspace(3)* %e2p_{i}, align 4"
                for i, v in enumerate((0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12))
            )
            extra_init += [
                f"  %gs_v = load float, float addrspace(1)* %W_gscale, align 4\n  %gs_128 = fmul fast float %gs_v, {_f32_llvm_hex(128.0)}",
                "  %inv_ok = icmp ult i32 %tid, %en\n  br i1 %inv_ok, label %ld_inv, label %ld_inv_dn\nld_inv:",
                f"  %inv_tz = zext i32 %tid to i64\n  %inv_swp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_sw}, i64 0, i64 %inv_tz",
                f"  %inv_swv = load float, float addrspace(3)* %inv_swp, align 4\n  %inv_rat = fdiv fast float %gs_128, %inv_swv\n  %inv_dp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_invsw}, i64 0, i64 %inv_tz",
                f"  store float %inv_rat, float addrspace(3)* %inv_dp, align 4\n  br label %ld_inv_dn\nld_inv_dn:\n  %is_t0_lut = icmp eq i32 %tid, 0\n  br i1 %is_t0_lut, label %st_e2m1, label %st_e2m1_dn\nst_e2m1:\n{lut_init_stores}\n  br label %st_e2m1_dn\nst_e2m1_dn:\n  call void @air.wg.barrier(i32 2, i32 1) #15",
            ]
        elif bulk_kind in ("lut4_i8", "lut2_i8"):
            lut_n = 16 if bulk_kind == "lut4_i8" else 4
            sm_decls.append(f"{sm_lut} = internal addrspace(3) global [{lut_n} x i8] undef, align 16")
            extra_init.append(
                f"  %lut_ok = icmp ult i32 %tid, {lut_n}\n  br i1 %lut_ok, label %ld_lut, label %ld_lut_dn\nld_lut:\n"
                f"  %lut_tz = zext i32 %tid to i64\n  %lut_gp = getelementptr inbounds i8, i8 addrspace(1)* %W_lut, i64 %lut_tz\n  %lut_gv = load i8, i8 addrspace(1)* %lut_gp, align 1\n"
                f"  %lut_sp = getelementptr inbounds [{lut_n} x i8], [{lut_n} x i8] addrspace(3)* {sm_lut}, i64 0, i64 %lut_tz\n  store i8 %lut_gv, i8 addrspace(3)* %lut_sp, align 1\n"
                f"  br label %ld_lut_dn\nld_lut_dn:\n  call void @air.wg.barrier(i32 2, i32 1) #15"
            )

        if direct_fullk:
            tb1_al = ""
            blo_row_bytes = (k_lo // 2) if hw_i4 else k_lo
            op_lo_run = _NAX_OP_RUN[("i8", "i4")] if hw_i4 else _NAX_OP_RUN[("i8", "i8")]
            bulk_ir = (
                f"  %alo_r0 = mul nuw i64 %row0_64, {K}\n  %alo_off = add nuw i64 %alo_r0, {k_hi}\n  %alo_p = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %alo_off\n"
                f"  store i32 {k_lo}, i32* %eA0, align 4\n  store i32 %em, i32* %eA1, align 4\n  store i32 1, i32* %sA0, align 4\n  store i32 {K}, i32* %sA1, align 4\n"
                f"{_ct_tensor_init('global', '%tA', '%alo_p', '%eA_p', '%sA_p', tc_i8)}\n"
                f"  %blo_off = mul nuw i64 %col0_64, {blo_row_bytes}\n  %blo_p = getelementptr inbounds i8, i8 addrspace(1)* %W_data, i64 %blo_off\n"
                f"  store i32 {k_lo}, i32* %eB0, align 4\n  store i32 %en, i32* %eB1, align 4\n  store i32 1, i32* %sB0, align 4\n  store i32 {k_lo}, i32* %sB1, align 4\n"
                f"{_ct_tensor_init('global', '%tB', '%blo_p', '%eB_p', '%sB_p', tc_b_lo)}\n"
                f"{ct_lo.init('%clo_raw', '%nt')}\n{_ct_desc_copy('%d_lo', desc_lo, 'dlo')}\n{ct_lo.ptr('%clo_base', '%clo_raw', -1)}\n"
                f"{_ct_run(op_lo_run, '%d_lo', '%tA_raw', '%tB_raw', '%clo_base', '%nt')}\n{ct_lo.num('%num_el', '%clo_raw', '%nt')}\n  br label %bulk_done\nbulk_done:"
            )
        else:
            tb1_al = "  %tB1_raw = alloca i8, i64 %tsz, align 8\n"
            row_bytes_map = {"int4": k_lo // 2, "int6": (k_lo * 3) // 4, "lut4_i8": k_lo // 2, "lut2_i8": k_lo // 4, "nvfp4": k_lo // 2}
            ch_bytes_map = {"int4": ep_t // 2, "int6": (ep_t * 3) // 4, "lut4_i8": ep_t // 2, "lut2_i8": ep_t // 4, "nvfp4": ep_t // 2}
            u_setup = [
                f"  %u_r = lshr i32 %tid, {cpr_sh}", "  %u_rok = icmp ult i32 %u_r, %en",
                "  %u_r64 = zext i32 %u_r to i64", f"  %u_dst_r = shl nuw i64 %u_r64, {bk_sh}",
                f"  %u_ch = and i32 %tid, {cpr - 1}" if cpr > 1 else "  %u_ch = add nuw i32 0, 0",
                "  %u_ch64 = zext i32 %u_ch to i64",
                f"  %u_src_co = mul nuw i64 %u_ch64, {ch_bytes_map[bulk_kind]}",
                f"  %u_dst_co = mul nuw i64 %u_ch64, {ep_t}", "  %u_dst_base = add nuw i64 %u_dst_r, %u_dst_co",
                "  %u_gn = add nuw i64 %col0_64, %u_r64", f"  %u_brow = mul nuw i64 %u_gn, {row_bytes_map[bulk_kind]}", "  %u_bbase = add nuw i64 %u_brow, %u_src_co",
            ]
            if bulk_kind == "nvfp4":
                u_setup += [f"  %u_srow = mul nuw i64 %u_gn, {k_lo // 16}", f"  %u_sco = mul nuw i64 %u_ch64, {ep_t // 16}", "  %u_sbase = add nuw i64 %u_srow, %u_sco"]
            smb_init = (
                f"  %smc_alias_b = getelementptr inbounds [{BM * BN} x float], [{BM * BN} x float] addrspace(3)* {sm_c}, i64 0, i64 0\n  %smb0_base = bitcast float addrspace(3)* %smc_alias_b to i8 addrspace(3)*\n  %smb1_base = getelementptr inbounds i8, i8 addrspace(3)* %smb0_base, i64 {BN * eff_bk}"
                if k_hi > 0 else
                f"  %smb0_base = getelementptr inbounds [{sm_c_i8_bytes} x i8], [{sm_c_i8_bytes} x i8] addrspace(3)* {sm_c}, i64 0, i64 0\n  %smb1_base = getelementptr inbounds i8, i8 addrspace(3)* %smb0_base, i64 {BN * eff_bk}"
            )
            kloop = _emit_i8_dbuf_kloop(
                k_lo, eff_bk, bk_sh, tc_i8, "bulk_done",
                lambda kv, bp, pf: _emit_i8_unpack_stage(bulk_kind, "%W_data", ep_t, kv, bp, pf, BN=BN, sm_lut=sm_lut, sm_invsw=sm_invsw),
            )
            bulk_ir = (
                f"{ct_lo.init('%clo_raw', '%nt')}\n{_ct_desc_copy('%d_lo', desc_lo, 'dlo')}\n{ct_lo.ptr('%clo_base', '%clo_raw', -1)}\n{ct_lo.num('%num_el', '%clo_raw', '%nt')}\n  br label %z_lo_hdr\n"
                f"{ct_lo.zero_loop('z_lo_hdr', 'z_lo_body', '%lo_pre', 'lo_body_start', '%clo_raw')}\n"
                f"lo_body_start:\n  %alo_r0 = mul nuw i64 %row0_64, {K}\n  %alo_row_off = add nuw i64 %alo_r0, {k_hi}\n"
                f"  store i32 {eff_bk}, i32* %eA0, align 4\n  store i32 %em, i32* %eA1, align 4\n  store i32 1, i32* %sA0, align 4\n  store i32 {K}, i32* %sA1, align 4\n"
                f"{smb_init}\n  store i32 {eff_bk}, i32* %eB0, align 4\n  store i32 %en, i32* %eB1, align 4\n  store i32 1, i32* %sB0, align 4\n  store i32 {eff_bk}, i32* %sB1, align 4\n"
                f"{_ct_tensor_init('local', '%tB', '%smb0_base', '%eB_p', '%sB_p', tc_i8)}\n  %tB1 = bitcast i8* %tB1_raw to %struct._tensor_t*\n{_ct_tensor_init('local', '%tB1', '%smb1_base', '%eB_p', '%sB_p', tc_i8)}\n"
                f"{chr(10).join(u_setup)}\n{kloop}\nbulk_done:"
            )

        if k_hi > 0:
            ct_hi = _CtCfg(BM, BN, _BK_FULL, dt_bf16, dt_bf16, dt_f32)
            hi_decls = f"{ct_hi.desc_const(desc_hi)}\n{ct_hi.sz_fn(sz_hi, sg_sh)}\n"
            hi_allocas = f"  %d_hi = alloca {_DESC_TY}, align 4\n  %tC_raw = alloca i8, i64 %tsz, align 8\n  %hsz = tail call i64 {sz_hi}() #9\n  %chi_raw = alloca i8, i64 %hsz, align 4\n{_emit_strided_allocas('C')}\n"
            hi_ir = f"  call void @air.wg.barrier(i32 2, i32 1) #15\n{_emit_bf16_hi_stratum_to_smem(ct_hi, desc_hi, sm_c, K, k_hi, '%W_hi', tc_bf16, tc_f32)}\n  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            hi_add = f"  %sm_row = shl nuw i64 %lr64, {bn_sh}\n  %sm_idx = or i64 %sm_row, %lc64\n  %sm_p = getelementptr inbounds [{BM * BN} x float], [{BM * BN} x float] addrspace(3)* {sm_c}, i64 0, i64 %sm_idx\n  %hi_v = load float, float addrspace(3)* %sm_p, align 4\n  %sum_f = fadd fast float %hi_v, %lo_sc\n"
        else:
            hi_decls, hi_allocas, hi_ir = "", "", "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            hi_add = "  %sum_f = fadd fast float %lo_sc, 0.000000e+00\n"

        pub_base_ir = ""
        if vec_pub:
            if k_hi > 0:
                pub_base_ir = f"  %sm_pub_f32 = getelementptr inbounds [{BM * BN} x float], [{BM * BN} x float] addrspace(3)* {sm_c}, i64 0, i64 0\n"
            elif not direct_fullk:
                pub_base_ir = f"  %sm_pub_i8 = getelementptr inbounds [{sm_c_i8_bytes} x i8], [{sm_c_i8_bytes} x i8] addrspace(3)* {sm_c}, i64 0, i64 0\n  %sm_pub_base = bitcast i8 addrspace(3)* %sm_pub_i8 to bfloat addrspace(3)*\n"
            else:
                pub_base_ir = f"  %sm_pub_base = getelementptr inbounds [{BM * BN} x bfloat], [{BM * BN} x bfloat] addrspace(3)* {sm_pub}, i64 0, i64 0\n"

        epi_core = (
            f"{ct_lo.coord('%clo_raw', '%i', '%coord_i8', dt_i32, '%nt')}\n  %lc = load i32, i32* %coord_0, align 4\n  %lr = load i32, i32* %coord_1, align 4\n"
            f"  %lr64 = zext i32 %lr to i64\n  %lc64 = zext i32 %lc to i64\n"
            f"{ct_lo.ptr('%cp', '%clo_raw', '%i')}\n  %cp_i = bitcast i8* %cp to i32*\n  %ci = load i32, i32* %cp_i, align 4\n"
            f"  %cf_lo = call fast float @air.convert.f.f32.s.i32(i32 %ci) #11\n"
            f"  %sap = getelementptr inbounds [{BM} x float], [{BM} x float] addrspace(3)* {sm_sa}, i64 0, i64 %lr64\n  %swp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_sw}, i64 0, i64 %lc64\n"
            f"  %sav = load float, float addrspace(3)* %sap, align 4\n  %swv = load float, float addrspace(3)* %swp, align 4\n"
            f"  %sab = fmul fast float %sav, %swv\n  %lo_sc = fmul fast float %cf_lo, %sab\n{hi_add}{sc_epi}  %out_bf = fptrunc float %fin_f to bfloat\n"
        )
        if pub_mode:
            if vec_pub:
                epi_body = epi_core + _emit_pub_tg_stage(bn_sh, "%out_bf", "%sm_pub_base", strided_f32=(k_hi > 0))
                flush_ir = _emit_vec_pub_flush_ir(
                    BM, BN, N, max_wg, "%em", "%en", ((M % BM) != 0 or (N % BN) != 0), "%O",
                    sm_base_ptr=("%sm_pub_f32" if k_hi > 0 else "%sm_pub_base"), strided_f32=(k_hi > 0), pfx="i8c_vp",
                )
                do_store_ir = flush_ir + _emit_air_pub_epilogue_ir("%gx", pfx="i8cpub", sync_contract=getattr(plan, "sync_contract", None))
            else:
                epi_body = epi_core + _emit_pub_volatile_store(N, "%em", "%en", True, bf_var="%out_bf", out_buf="%O")
                do_store_ir = _emit_air_pub_epilogue_ir("%gx", pfx="i8cpub", sync_contract=getattr(plan, "sync_contract", None))
        else:
            epi_body = epi_core + f"{ct_d.ptr('%dp', '%d_raw', '%i')}\n  %dp_b = bitcast i8* %dp to bfloat*\n  store bfloat %out_bf, bfloat* %dp_b, align 2\n"
            tO_init = _emit_out_tensor_b16("O", "%O", N, "%em", "%en", tc_bf16)
            do_store_ir = f"{tO_init}{ct_d.store_dv_b16('%d_raw', '%tO_raw', '%nt')}\n"
        ir = (
            f"\n{hi_decls}{ct_lo.desc_const(desc_lo)}\n{chr(10).join(sm_decls)}\n{ct_lo.sz_fn(sz_lo, sg_sh)}\n{ct_d.sz_fn(sz_d, sg_sh)}\n"
            f"define void @{name}({', '.join(sig_parts)}) local_unnamed_addr #0 {{\nentry:\n  %coord = alloca [2 x i32], align 4\n{_emit_strided_allocas('A', 'B', 'O')}\n"
            f"  %d_lo = alloca {_DESC_TY}, align 4\n  %tsz = tail call i64 @mesh_tensor_size() #9\n"
            f"  %tA_raw = alloca i8, i64 %tsz, align 8\n  %tB_raw = alloca i8, i64 %tsz, align 8\n{tb1_al}  %tO_raw = alloca i8, i64 %tsz, align 8\n"
            f"  %lsz = tail call i64 {sz_lo}() #9\n  %clo_raw = alloca i8, i64 %lsz, align 4\n  %dsz = tail call i64 {sz_d}() #9\n  %d_raw = alloca i8, i64 %dsz, align 2\n"
            f"{hi_allocas}  %gx = extractelement <2 x i32> %group, i64 0\n  %gy = extractelement <2 x i32> %group, i64 1\n"
            f"  %row0 = shl nuw i32 %gx, {bm_sh}\n  %col0 = shl nuw i32 %gy, {bn_sh}\n  %row0_64 = zext i32 %row0 to i64\n  %col0_64 = zext i32 %col0 to i64\n"
            f"{_emit_clamp_ext(M, N, BM, BN, m_var='%em', n_var='%en', lt_m='%lt_m', lt_n='%lt_n')}  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11\n  %nt = shl i32 %sgsz, {sg_sh}\n"
            f"{_emit_tensor_meta_setup('A', None, None)}\n{_emit_tensor_meta_setup('B', None, None)}\n"
            f"{_emit_tg_scale_load_ir(BM, BN, '%em', '%en', '%sA', '%sW', sm_sa, sm_sw, pfx_a='sa', pfx_b='sw', next_lbl='sc_bar')}"
            f"  call void @air.wg.barrier(i32 2, i32 1) #15\n{chr(10).join(extra_init)}\n  br label %lo_pre\nlo_pre:\n{bulk_ir}\n"
            f"{hi_ir}{pub_base_ir}{ct_d.init('%d_raw', '%nt')}\n{_emit_coord_ptrs()}\n  br label %epi_hdr\n"
            f"{ct_lo.iter_loop('epi', '%bulk_done', 'do_store', '%clo_raw', '%num_el', '%nt', epi_body, ok_v='%ok')}\n"
            f"do_store:\n{do_store_ir}  ret void\n}}\n"
        )
        return self._register(AirKernelSpec(name, "air_dyn", max_wg, dyn_args=dyn_args), ir)

    def emit_nax_ks4_32x32_gemm(
        self, name: str, K: int, N: int, atom_a: str, atom_b: str, *,
        accum_out: bool = False, M_exact: Optional[int] = None,
        has_softcap: bool = False, pub_mode: bool = False, epilogue_spec: Any = None,
        plan: Any = None, sram_budget_bytes: Optional[int] = None,
        trans_a: bool = False, trans_b: bool = True,
    ) -> AirKernelSpec:
        is_bf16, b_is_i4 = (atom_a == "bf16" and atom_b == "bf16"), (atom_a == "i8" and atom_b == "i4")
        if (atom_a, atom_b) not in _NAX_OP_RUN:
            raise ValueError(f"Unsupported NAX KS4 atom pair: ({atom_a!r}, {atom_b!r})")
        if b_is_i4 and self.cap.abi_version < 2:
            raise ValueError(f"NAX KS4 i8@i4 requires TensorOps ABI v2, got abi_version={self.cap.abi_version}")
        if trans_a and M_exact is None:
            raise ValueError("emit_nax_ks4_32x32_gemm with trans_a=True requires M_exact (row stride of A[K, M])")
        if b_is_i4 and (not trans_b) and (N % 2) != 0:
            raise ValueError(f"NAX KS4 i8@i4 with trans_b=False requires even N={N}")
        _check_plan_tile("emit_nax_ks4_32x32_gemm", plan, 32, 32, 4, split=4)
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
        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_a, dt_b, dt_i32, dt_acc = dc[atom_a], dc[atom_b], dc["i32"], dc["f32" if is_bf16 else "i32"]
        acc_ty, tc_a, tc_b, op_run = ("float" if is_bf16 else "i32"), tdc[atom_a], tdc[atom_b], _NAX_OP_RUN[(atom_a, atom_b)]
        ct_c = _CtCfg(32, 32, _BK_FULL, dt_a, dt_b, dt_acc, ta=(1 if trans_a else 0), tb=(1 if trans_b else 0))
        desc_g, sz_c, sm_red, sm_sx, sm_sw = f"@{name}_desc", f"@{name}_szc", f"@{name}_red", f"@{name}_sx", f"@{name}_sw"
        sc_arg = ', float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %SC' if has_softcap else ""
        sc_load = "  %sc_val = load float, float addrspace(2)* %SC, align 4\n" if has_softcap else ""
        ext_m, ext_n = ("%s_rows", "%s_cols") if pred else ("32", "32")
        clamp_ext = _emit_clamp_ext(int(M_exact), N, 32, 32) if (pred and M_exact is not None) else ""

        if pred:
            epi_ir = _emit_ks4_pred_epi(
                M=int(M_exact or 0), N=N, sm_red=sm_red, acc_ty=acc_ty, is_bf16=is_bf16,
                sm_sw=sm_sw, sx_val="%sx_s", out_buf="%Y", y_rbase_var="%y_rbase",
                accum_out=accum_out, has_softcap=has_softcap, epilogue_spec=epilogue_spec, pub_mode=pub_mode,
            )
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
                        ls += [f"  %{p}_se{k4} = extractelement <4 x float> %{p}_pref, i64 {k4}", _emit_nax_epilogue_f32(f"%{p}_se{k4}", has_softcap, epilogue_spec, f"{p}_k{k4}", f"%{p}_sf{k4}").rstrip()]
                    ls += [f"  %{p}_sv0 = insertelement <4 x float> undef, float %{p}_sf0, i64 0", f"  %{p}_sv1 = insertelement <4 x float> %{p}_sv0, float %{p}_sf1, i64 1", f"  %{p}_sv2 = insertelement <4 x float> %{p}_sv1, float %{p}_sf2, i64 2", f"  %{p}_finf = insertelement <4 x float> %{p}_sv2, float %{p}_sf3, i64 3"]
                else:
                    ls.append(f"  %{p}_finf = fadd fast <4 x float> %{p}_pref, zeroinitializer")
                ls.append(f"  %{p}_outb = fptrunc <4 x float> %{p}_finf to <4 x bfloat>")
                ls += ([f"  %{p}_out64 = bitcast <4 x bfloat> %{p}_outb to i64", f"  %{p}_yp64 = bitcast bfloat addrspace(1)* %{p}_yp to i64 addrspace(1)*", f"  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %{p}_out64, i64 addrspace(1)* noundef align 8 %{p}_yp64) #9"] if pub_mode else [f"  store <4 x bfloat> %{p}_outb, <4 x bfloat> addrspace(1)* %{p}_yvp, align 8"])
                chunks.append("\n".join(ls))
            epi_ir = "\n".join(chunks)

        pub_sig = ", i64 addrspace(1)* noundef %pub_ring, i32 addrspace(1)* noundef %pub_done, i32 addrspace(1)* noundef readonly %pub_cfg" if pub_mode else ""
        if is_bf16:
            sm_sc, ld_sc, mm_lbl, red_sx = "", "", "%entry", ""
            sig = f'bfloat addrspace(1)* noundef "air-buffer-no-alias" %X, bfloat addrspace(1)* noundef "air-buffer-no-alias" %W, bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y{sc_arg}{pub_sig}, i32 noundef %tid, <2 x i32> noundef %group'
        else:
            sm_sc = f"{sm_sx} = internal addrspace(3) global [32 x float] undef, align 16\n{sm_sw} = internal addrspace(3) global [32 x float] undef, align 16\n"
            sig = f'i8 addrspace(1)* noundef "air-buffer-no-alias" %X, i8 addrspace(1)* noundef "air-buffer-no-alias" %W, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SX, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SW, bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y{sc_arg}{pub_sig}, i32 noundef %tid, <2 x i32> noundef %group'
            ld_sc, mm_lbl = _emit_tg_scale_load_ir(32, 32, ext_m, ext_n, "%SX", "%SW", sm_sx, sm_sw, lbl_sfx="_b"), "%do_mm"
            red_sx = f"  %r_loc64 = zext i32 %r_loc to i64\n  %sxp_r = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sx}, i64 0, i64 %r_loc64\n  %sx_s = load float, float addrspace(3)* %sxp_r, align 4\n  %sx_v0 = insertelement <4 x float> undef, float %sx_s, i64 0\n  %sx_vec = shufflevector <4 x float> %sx_v0, <4 x float> undef, <4 x i32> zeroinitializer\n"

        ab_ir = _emit_nax_ab_tensors(
            K=K, N=N, k_len=k_len_val, ext_m=ext_m, ext_n=ext_n, is_bf16=is_bf16, b_is_i4=b_is_i4,
            tc_a=tc_a, tc_b=tc_b, trans_a=trans_a, trans_b=trans_b, m_stride=M_exact, k_off="%k_off",
        )
        ir = (
            f"\n{ct_c.desc_const(desc_g)}\n{sm_red} = internal addrspace(3) global [4096 x {acc_ty}] undef, align 16\n{sm_sc}{ct_c.sz_fn(sz_c)}\n"
            f"define void @{name}({sig}) local_unnamed_addr #0 {{\nentry:\n  %coord = alloca [2 x i32], align 4\n{_emit_strided_allocas('A', 'B')}\n"
            f"  %desc = alloca {_DESC_TY}, align 4\n  %tsz = tail call i64 @mesh_tensor_size() #9\n"
            f"  %tA_raw = alloca i8, i64 %tsz, align 8\n  %tB_raw = alloca i8, i64 %tsz, align 8\n  %csz = tail call i64 {sz_c}() #9\n  %c_raw = alloca i8, i64 %csz, align 4\n"
            f"{sc_load}  %gx = extractelement <2 x i32> %group, i64 0\n  %row0 = shl i32 %gx, 5\n  %gy = extractelement <2 x i32> %group, i64 1\n  %col0 = shl i32 %gy, 5\n  %sg = lshr i32 %tid, 5\n"
            f"{clamp_ext}{ld_sc}  %sg64 = zext i32 %sg to i64\n{k_split_ir}  %row0_64 = zext i32 %row0 to i64\n  %col0_64 = zext i32 %col0 to i64\n{ab_ir}"
            f"  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11\n{ct_c.init('%c_raw', '%sgsz')}\n{_ct_desc_copy('%desc', desc_g, 'desc')}\n"
            f"{ct_c.ptr('%c_base', '%c_raw', -1)}\n{_ct_run(op_run, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%sgsz')}\n"
            f"  %sg_base = shl nuw i32 %sg, 10\n{_emit_coord_ptrs()}\n{ct_c.num('%sc_nel', '%c_raw', '%sgsz')}\n"
            f"{ct_c.scatter_loop(mm_lbl, 'reduce', sm_red, acc_ty, dt_i32)}\nreduce:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            f"  %r_loc = lshr i32 %tid, 2\n  %r_sh5 = shl nuw i32 %r_loc, 5\n  %c_grp = and i32 %tid, 3\n  %col_base = shl nuw i32 %c_grp, 3\n"
            f"{red_sx}  %rg = add nuw i32 %row0, %r_loc\n  %rg64 = zext i32 %rg to i64\n  %y_row = mul nuw i64 %rg64, {N}\n  %y_rbase = add nuw i64 %y_row, %col0_64\n"
            f"{epi_ir}\n{_emit_air_pub_epilogue_ir('%gx', pfx='ks4pub', sync_contract=getattr(plan, 'sync_contract', None)) if pub_mode else ''}  ret void\n}}\n"
        )
        return self._register(AirKernelSpec(name, kind, 128, dyn_args=pub_dyn_args), ir)

    def emit_streaming_softmax(
        self, name: str, sc: Any, *, num_splits: int = 1, bv_tile: Optional[int] = None,
        sram_budget_bytes: Optional[int] = None, plan: Any = None,
    ) -> AirKernelSpec:
        """FA4-scheduled pure-AIR streaming online-softmax (BF16 & INT8, causal/window/softcap/Split-KV)."""
        from .contract_ir import TensorAtom

        sched = sc.schedule
        if sched is None:
            raise ValueError(f"emit_streaming_softmax({name!r}) requires sc.schedule (solved StreamingSoftmaxSchedule)")
        if getattr(sc, "index_gather", None) is not None:
            raise ValueError(f"emit_streaming_softmax({name!r}) does not support index_gather; refusing to silently drop it")
        if bool(getattr(sc, "adjoint_scatter", False)):
            raise ValueError(f"emit_streaming_softmax({name!r}) does not support adjoint_scatter; refusing to silently drop it")

        q_dom, k_dom, v_dom = sc.q_domain or sched.q_domain, sc.k_domain or sched.k_domain, sc.v_domain or sched.v_domain
        if q_dom is not None and (len(q_dom.strata) != 1 or q_dom.primary_atom not in (TensorAtom.BF16, TensorAtom.INT8_SYM)):
            raise ValueError(f"emit_streaming_softmax({name!r}) unsupported q_domain={q_dom!r}; expected single-stratum BF16 or INT8_SYM")
        is_i8, is_skv = (q_dom is not None and q_dom.primary_atom == TensorAtom.INT8_SYM), (int(num_splits) > 1)
        expected_k_atom = TensorAtom.INT8_SYM if is_i8 else TensorAtom.BF16
        if k_dom is not None and (len(k_dom.strata) != 1 or k_dom.primary_atom != expected_k_atom):
            raise ValueError(f"emit_streaming_softmax({name!r}) unsupported k_domain={k_dom!r}; expected single-stratum {expected_k_atom!r}")
        if v_dom is not None and (len(v_dom.strata) != 1 or v_dom.primary_atom != TensorAtom.BF16):
            raise ValueError(f"emit_streaming_softmax({name!r}) unsupported v_domain={v_dom!r}; PV cooperative matmul requires single-stratum BF16")
        if getattr(sched, "p_quant_atom", TensorAtom.BF16) != TensorAtom.BF16:
            raise ValueError(f"emit_streaming_softmax({name!r}) unsupported p_quant_atom={getattr(sched, 'p_quant_atom', None)!r}; PV cooperative matmul requires BF16")

        eff_plan = plan if plan is not None else getattr(getattr(sched, "tile_program", None), "selected_plan", None)
        sched_warps = int(getattr(sched, "num_warps", 4))
        plan_warps = int(getattr(eff_plan, "num_subgroups", 0)) if eff_plan is not None else 0
        if plan_warps > 0 and sched_warps > 0 and plan_warps != sched_warps:
            raise ValueError(f"emit_streaming_softmax({name!r}) subgroup count mismatch: plan.num_subgroups={plan_warps} vs sched.num_warps={sched_warps}")
        num_warps = plan_warps if plan_warps > 0 else sched_warps
        if num_warps != 4:
            raise ValueError(f"emit_streaming_softmax({name!r}) requires num_warps/num_subgroups==4 for 4-SG NAX kernel, got {num_warps}")
        eff_wg = num_warps * 32

        kind = ("air_7b_qattn_skv_tid_u3" if is_skv else "air_6b_qattn_tid_u3") if is_i8 else ("air_5b_skv_tid_u3" if is_skv else ("air_5b_lse_tid_u3" if sc.save_lse else "air_4b_tid_u3"))
        if name in self._seen:
            return AirKernelSpec(name, kind, eff_wg)

        BQ, BKV = int(sched.bq), int(sched.bkv)
        Q_len, KV_len, D_k, D_v = int(sc.Q_len), int(sc.KV_len), int(sc.D_k), int(sc.D_v)
        BV = int(bv_tile) if bv_tile is not None else (int(eff_plan.bn) if (eff_plan is not None and int(getattr(eff_plan, "bn", 0)) in (32, 64, 128)) else (D_v if D_v in (32, 64, 128) else (128 if sched.full_dv_resident else 64)))
        if BV not in (32, 64, 128):
            raise ValueError(f"emit_streaming_softmax requires BV in (32, 64, 128), got BV={BV}")
        bq_sh, bkv_sh, bv_sh = _log2_exact(BQ), _log2_exact(BKV), _log2_exact(BV)
        rows_per_sg, cols_per_lane, tile_elems, grid_q = BQ // num_warps, BKV // 32, BQ * BKV, (Q_len + BQ - 1) // BQ
        if sram_budget_bytes is not None:
            req_sram = tile_elems * 6 + 3 * BQ * 4 + 8 + ((BQ + BKV) * 4 if is_i8 else 0)
            if req_sram > int(sram_budget_bytes):
                raise ValueError(f"emit_streaming_softmax required TG SRAM ({req_sram} B) exceeds sram_budget_bytes={sram_budget_bytes}")
        rescale_thr = max(0.0, float(sched.rescale_threshold)) if bool(sched.conditional_rescale) else 0.0

        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_i32, dt_f32, dt_bf16, dt_i8 = dc["i32"], dc["f32"], dc["bf16"], dc["i8"]
        tc_bf16, tc_i8, tc_f32 = tdc["bf16"], tdc["i8"], 0
        LOG2E, LN2 = 1.4426950408889634, 0.6931471805599453
        scale_l2_hex = _f32_llvm_hex(float(sc.scale) * LOG2E)
        dt_qk, dt_s_acc, tc_qk, qk_ty = (dt_i8, dt_i32, tc_i8, "i8") if is_i8 else (dt_bf16, dt_f32, tc_bf16, "bfloat")
        qk_op = _NAX_OP_RUN[("i8", "i8") if is_i8 else ("bf16", "bf16")]
        ct_qk = _CtCfg(BQ, BKV, _BK_FULL, dt_qk, dt_qk, dt_s_acc, 0, 1, 0, 0)
        ct_pv = _CtCfg(BV, BQ, BKV, dt_bf16, dt_bf16, dt_f32, 1, 1, 1, 1)

        desc_qk, desc_pv, sz_s, sz_o = f"@_fa_dqk_{name}", f"@_fa_dpv_{name}", f"@_fa_szs_{name}", f"@_fa_szo_{name}"
        sm_s, sm_p, sm_m, sm_l, sm_a, sm_rc, sm_sq, sm_sk = (f"@_fa_sm{x}_{name}" for x in ("s", "p", "m", "l", "a", "rc", "sq", "sk"))
        q_blk_ir = f"  %q_blk = sub nuw i32 {grid_q - 1}, %gx_raw" if (sc.causal and sched.reverse_causal_grid and grid_q > 1) else "  %q_blk = add nuw i32 %gx_raw, 0"

        if is_skv or is_i8:
            b_v = "%b_idx64" if is_skv else "%gz64"
            pre = f"  %b_idx = lshr i32 %gz_raw, {_log2_exact(num_splits)}\n  %sp_idx = and i32 %gz_raw, {num_splits - 1}\n  %b_idx64 = zext i32 %b_idx to i64\n" if is_skv else ""
            bdec_ir = f"{pre}  %gz64 = zext i32 %gz_raw to i64\n  %b_q = mul nuw i64 {b_v}, {Q_len * D_k}\n  %b_k = mul nuw i64 {b_v}, {KV_len * D_k}\n  %b_v = mul nuw i64 {b_v}, {KV_len * D_v}\n  %b_o = mul nuw i64 %gz64, {Q_len * D_v}\n  %b_sq = mul nuw i64 {b_v}, {Q_len}\n  %b_sk = mul nuw i64 {b_v}, {KV_len}"
            boffs = {"q": "%b_q", "k": "%b_k", "v": "%b_v", "o": "%b_o"}
        else:
            bdec_ir, boffs = _emit_batch_decode("%gz_raw", tuple(sc.batch_dims), [("q", tuple(sc.batch_strides_q)), ("k", tuple(sc.batch_strides_k)), ("v", tuple(sc.batch_strides_v)), ("o", tuple(sc.batch_strides_o))], pfx="fa")
            bdec_ir += "\n  %gz64 = zext i32 %gz_raw to i64"

        if is_skv:
            kv_chunk = KV_len // num_splits
            k_lim_ir, k_full_ir = f"  %k_start = mul nuw i32 %sp_idx, {kv_chunk}\n  %k_end = add nuw i32 %k_start, {kv_chunk}", "  %k_full_end = add nuw i32 %k_end, 0"
        else:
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
                    return base + f"  %{tag}_cd = fmul fast float %{tag}_sc, {_f32_llvm_hex(1.0 / (float(sc.softcap) * LOG2E))}\n  %{tag}_ct = call fast float @air.fast_tanh.f32(float %{tag}_cd) #11\n  {dst} = fmul fast float %{tag}_ct, {_f32_llvm_hex(float(sc.softcap) * LOG2E)}"
                return base + f"  {dst} = fadd fast float %{tag}_sc, 0.000000e+00"
            if sc.softcap != 0.0:
                return f"  %{tag}_cd = fmul fast float {src}, {_f32_llvm_hex(float(sc.scale) / float(sc.softcap))}\n  %{tag}_ct = call fast float @air.fast_tanh.f32(float %{tag}_cd) #11\n  {dst} = fmul fast float %{tag}_ct, {_f32_llvm_hex(float(sc.softcap) * LOG2E)}"
            return f"  {dst} = fmul fast float {src}, {scale_l2_hex}"

        def _bound_mask(vin: str, vout: str, kg: str, qg: str, tag: str) -> str:
            ls, mv = [f"  %{tag}_oob = icmp uge i32 {kg}, {KV_len}"], f"%{tag}_oob"
            if sc.causal:
                ls += [f"  %{tag}_qlim = add i32 {qg}, {int(sc.causal_diag)}", f"  %{tag}_cau = icmp sge i32 {kg}, %{tag}_qlim", f"  %{tag}_m1 = or i1 {mv}, %{tag}_cau"]
                mv = f"%{tag}_m1"
            if sc.window_size > 0:
                ls += [f"  %{tag}_qdif = sub i32 {qg}, {kg}", f"  %{tag}_win = icmp sge i32 %{tag}_qdif, {int(sc.window_size)}", f"  %{tag}_m2 = or i1 {mv}, %{tag}_win"]
                mv = f"%{tag}_m2"
            return "\n".join(ls + [f"  {vout} = select i1 {mv}, float {_f32_llvm_hex(-1.0e30)}, float {vin}"])

        def _sm_row_body(is_inner: bool) -> str:
            t = "in" if is_inner else "bd"
            loads = [f"  %ri0_{t} = or i64 %rs_{t}, %lane64"] + ([f"  %ri1_{t} = or i64 %ri0_{t}, 32"] if cols_per_lane == 2 else [])
            for sl in range(cols_per_lane):
                loads += [f"  %sp{sl}_{t} = getelementptr inbounds [{tile_elems} x float], [{tile_elems} x float] addrspace(3)* {sm_s}, i64 0, i64 %ri{sl}_{t}", f"  %raw{sl}_{t} = load float, float addrspace(3)* %sp{sl}_{t}, align 4"]
            if is_i8:
                loads += [f"  %sqp_x0_{t} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_sq}, i64 0, i64 %r64_{t}", f"  %sqv_x0_{t} = load float, float addrspace(3)* %sqp_x0_{t}, align 4"] + ([f"  %sqv_x1_{t} = fadd fast float %sqv_x0_{t}, 0.000000e+00"] if cols_per_lane == 2 else [])
            for sl in range(cols_per_lane):
                loads.append(_logit_xform(f"%raw{sl}_{t}", f"%sc{sl}_{t}", f"x{sl}_{t}", sl))
            svs, exps, sts = [], [], []
            if not is_inner:
                svs += [f"  %kg0_{t} = add nuw i32 %k0, %lane"] + ([f"  %kg1_{t} = add nuw i32 %kg0_{t}, 32"] if cols_per_lane == 2 else []) + [f"  %qg_{t} = add nuw i32 %q0, %r_{t}"]
            for sl in range(cols_per_lane):
                if is_inner:
                    svs.append(f"  %sv{sl}_{t} = fadd fast float %sc{sl}_{t}, 0.000000e+00")
                    exps += [f"  %dv{sl}_{t} = fsub fast float %sv{sl}_{t}, %mn_{t}", f"  %pf{sl}_{t} = call fast float @air.fast_exp2.f32(float %dv{sl}_{t}) #11"]
                else:
                    svs.append(_bound_mask(f"%sc{sl}_{t}", f"%sv{sl}_{t}", f"%kg{sl}_{t}", f"%qg_{t}", f"m{sl}_{t}"))
                    exps += [f"  %s{sl}m_{t} = fcmp ole float %sv{sl}_{t}, {_f32_llvm_hex(-1.0e20)}", f"  %dv{sl}_{t} = fsub fast float %sv{sl}_{t}, %mn_{t}", f"  %p{sl}r_{t} = call fast float @air.fast_exp2.f32(float %dv{sl}_{t}) #11", f"  %pf{sl}_{t} = select i1 %s{sl}m_{t}, float 0.000000e+00, float %p{sl}r_{t}"]
                sts += [f"  %pb{sl}_{t} = fptrunc float %pf{sl}_{t} to bfloat", f"  %pp{sl}_{t} = getelementptr inbounds [{tile_elems} x bfloat], [{tile_elems} x bfloat] addrspace(3)* {sm_p}, i64 0, i64 %ri{sl}_{t}", f"  store bfloat %pb{sl}_{t}, bfloat addrspace(3)* %pp{sl}_{t}, align 2"]
            max_ir = (f"  %m01_{t} = call fast float @air.fast_fmax.f32(float %sv0_{t}, float %sv1_{t}) #11\n  %mt_{t} = call fast float @air.simd_max.f32(float %m01_{t}) #15") if cols_per_lane == 2 else f"  %mt_{t} = call fast float @air.simd_max.f32(float %sv0_{t}) #15"
            sum_ir = (f"  %p01_{t} = fadd fast float %pf0_{t}, %pf1_{t}\n  %lt_{t} = call fast float @air.simd_sum.f32(float %p01_{t}) #15") if cols_per_lane == 2 else f"  %lt_{t} = call fast float @air.simd_sum.f32(float %pf0_{t}) #15"
            jmp_cmp = (f"  %mo_thr_{t} = fadd fast float %mo_{t}, {_f32_llvm_hex(rescale_thr)}\n  %do_jmp_{t} = fcmp ogt float %mt_{t}, %mo_thr_{t}") if rescale_thr > 0.0 else f"  %do_jmp_{t} = fcmp ogt float %mt_{t}, %mo_{t}"
            return (
                f"sm_hdr_{t}:\n  %rr_{t} = phi i32 [ 0, %sm_pre_{t} ], [ %rr_n_{t}, %sm_latch_{t} ]\n"
                f"  %rr_sh_{t} = shl nuw i32 %rr_{t}, 2\n  %r_{t} = or i32 %rr_sh_{t}, %sg\n  %r64_{t} = zext i32 %r_{t} to i64\n  %rs_{t} = shl nuw i64 %r64_{t}, {bkv_sh}\n"
                f"{chr(10).join(loads)}\n{chr(10).join(svs)}\n{max_ir}\n"
                f"  %mp_{t} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 %r64_{t}\n  %mo_{t} = load float, float addrspace(3)* %mp_{t}, align 4\n{jmp_cmp}\n"
                f"  %is_k0_{t} = icmp eq i32 %k0, %k_start\n  %use_new_{t} = or i1 %is_k0_{t}, %do_jmp_{t}\n  %mn_{t} = select i1 %use_new_{t}, float %mt_{t}, float %mo_{t}\n"
                f"  %mo_msk_{t} = fcmp ole float %mo_{t}, {_f32_llvm_hex(-1.0e20)}\n  %dm_{t} = fsub fast float %mo_{t}, %mn_{t}\n"
                f"  %al_raw_{t} = call fast float @air.fast_exp2.f32(float %dm_{t}) #11\n  %al_upd_{t} = select i1 %mo_msk_{t}, float 0.000000e+00, float %al_raw_{t}\n"
                f"  %al_{t} = select i1 %use_new_{t}, float %al_upd_{t}, float 1.000000e+00\n{chr(10).join(exps)}\n{sum_ir}\n{chr(10).join(sts)}\n"
                f"  %lp_{t} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %r64_{t}\n  %lo_{t} = load float, float addrspace(3)* %lp_{t}, align 4\n"
                f"  %ls_{t} = fmul fast float %lo_{t}, %al_{t}\n  %ln_{t} = fadd fast float %ls_{t}, %lt_{t}\n  br i1 %is_l0, label %st_ml_{t}, label %sm_latch_{t}\nst_ml_{t}:\n"
                f"  store float %mn_{t}, float addrspace(3)* %mp_{t}, align 4\n  store float %ln_{t}, float addrspace(3)* %lp_{t}, align 4\n"
                f"  %ap_{t} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_a}, i64 0, i64 %r64_{t}\n  store float %al_{t}, float addrspace(3)* %ap_{t}, align 4\n"
                f"  %need_rc_{t} = and i1 %do_jmp_{t}, %not_k0\n  br i1 %need_rc_{t}, label %mark_rc_{t}, label %sm_latch_{t}\nmark_rc_{t}:\n"
                f"  store i32 1, i32 addrspace(3)* %rc_cur_p, align 4\n  br label %sm_latch_{t}\nsm_latch_{t}:\n"
                f"  %rr_n_{t} = add nuw i32 %rr_{t}, 1\n  %rr_more_{t} = icmp ult i32 %rr_n_{t}, {rows_per_sg}\n  br i1 %rr_more_{t}, label %sm_hdr_{t}, label %after_sm"
            )

        extra_smem = f"{sm_sq} = internal addrspace(3) global [{BQ} x float] undef, align 16\n{sm_sk} = internal addrspace(3) global [{BKV} x float] undef, align 16\n" if is_i8 else ""
        scale_sig = 'float addrspace(1)* noundef "air-buffer-no-alias" %sQ, float addrspace(1)* noundef "air-buffer-no-alias" %sK, ' if is_i8 else ""
        has_lse = is_skv or bool(sc.save_lse)
        out_sig = ('float addrspace(1)* noundef "air-buffer-no-alias" %O, float addrspace(1)* noundef "air-buffer-no-alias" %LSE' if is_skv else ('bfloat addrspace(1)* noundef "air-buffer-no-alias" %O, float addrspace(1)* noundef "air-buffer-no-alias" %LSE' if sc.save_lse else 'bfloat addrspace(1)* noundef "air-buffer-no-alias" %O'))
        o_store_ir = "  %o_ptr = getelementptr inbounds float, float addrspace(1)* %O, i64 %o_off\n  store float %no_fin, float addrspace(1)* %o_ptr, align 4" if is_skv else "  %no_bf = fptrunc float %no_fin to bfloat\n  %o_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %o_off\n  store bfloat %no_bf, bfloat addrspace(1)* %o_ptr, align 2"
        lse_done = "do_lse_chk" if has_lse else "exit"
        lse_val_ir = (f"  %llog2 = fmul fast float %llog, {_f32_llvm_hex(LOG2E)}\n  %lse_out = fadd fast float %lmv_l2, %llog2") if is_skv else (f"  %lmv = fmul fast float %lmv_l2, {_f32_llvm_hex(LN2)}\n  %lse_out = fadd fast float %lmv, %llog")
        lse_store_ir = (
            f"do_lse_chk:\n  %gy0 = icmp eq i32 %gy_raw, 0\n  %t_ok = icmp ult i32 %tid, %s_rows\n  %wr_lse = and i1 %gy0, %t_ok\n  br i1 %wr_lse, label %do_lse, label %exit\ndo_lse:\n"
            f"  %tz64 = zext i32 %tid to i64\n  %lmp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 %tz64\n"
            f"  %llp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %tz64\n"
            f"  %lmv_l2 = load float, float addrspace(3)* %lmp, align 4\n  %llv = load float, float addrspace(3)* %llp, align 4\n"
            f"  %llv_s = call fast float @air.fast_fmax.f32(float %llv, float {_f32_llvm_hex(1e-12)}) #11\n  %llog = call fast float @air.fast_log.f32(float %llv_s) #11\n{lse_val_ir}\n"
            f"  %b_lse = mul nuw i64 %gz64, {Q_len}\n  %lse_q = add nuw i64 %b_lse, %q0_64\n  %lse_i = add nuw i64 %lse_q, %tz64\n"
            f"  %lsep = getelementptr inbounds float, float addrspace(1)* %LSE, i64 %lse_i\n  store float %lse_out, float addrspace(1)* %lsep, align 4\n  br label %exit"
        ) if has_lse else ""

        init_sq_ir = f"  %sq_g_i = add nuw i64 %b_sq, %q0_64\n  %sq_g_i2 = add nuw i64 %sq_g_i, %tbq_64\n  %sq_inb = icmp ult i32 %tid, %s_rows\n  %sq_g_c = select i1 %sq_inb, i64 %sq_g_i2, i64 %b_sq\n  %sq_gp = getelementptr inbounds float, float addrspace(1)* %sQ, i64 %sq_g_c\n  %sq_gv = load float, float addrspace(1)* %sq_gp, align 4\n  %sq_l2v = fmul fast float %sq_gv, {scale_l2_hex}\n  %sq_sp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_sq}, i64 0, i64 %tbq_64\n  store float %sq_l2v, float addrspace(3)* %sq_sp, align 4" if is_i8 else ""
        ts_alloc = "" if is_i8 else (_emit_strided_allocas("S") + "\n  %tS_raw = alloca i8, i64 %tsz, align 8")
        ts_init = "" if is_i8 else f"  %s_tg_base = getelementptr inbounds [{tile_elems} x float], [{tile_elems} x float] addrspace(3)* {sm_s}, i64 0, i64 0\n  %s_tg_i8 = bitcast float addrspace(3)* %s_tg_base to i8 addrspace(3)*\n{_emit_strided_tensor_2d('S', '%s_tg_i8', BKV, BQ, 1, BKV, tc_f32, space='local')}"
        num_el_s_ir = ct_qk.num("%num_el_s", "%s_raw", "%nt") if is_i8 else ""
        ld_sk_ir = f"ld_sk_chk:\n  %lt_bkv = icmp ult i32 %tid, {BKV}\n  br i1 %lt_bkv, label %ld_sk, label %do_qk\nld_sk:\n  %tbkv_64 = zext i32 %tid to i64\n  %sk_g_i = add nuw i64 %b_sk, %k0_64\n  %sk_g_i2 = add nuw i64 %sk_g_i, %tbkv_64\n  %sk_inb = icmp ult i32 %tid, %k_len\n  %sk_g_c = select i1 %sk_inb, i64 %sk_g_i2, i64 %b_sk\n  %sk_gp = getelementptr inbounds float, float addrspace(1)* %sK, i64 %sk_g_c\n  %sk_gv = load float, float addrspace(1)* %sk_gp, align 4\n  %sk_sp = getelementptr inbounds [{BKV} x float], [{BKV} x float] addrspace(3)* {sm_sk}, i64 0, i64 %tbkv_64\n  store float %sk_gv, float addrspace(3)* %sk_sp, align 4\n  br label %do_qk" if is_i8 else "ld_sk_chk:\n  br label %do_qk"
        q_cast = "  %q_i8 = getelementptr inbounds i8, i8 addrspace(1)* %Q, i64 %q_off" if is_i8 else "  %q_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %Q, i64 %q_off\n  %q_i8 = bitcast bfloat addrspace(1)* %q_ptr to i8 addrspace(1)*"
        k_cast = "  %k_i8 = getelementptr inbounds i8, i8 addrspace(1)* %K, i64 %k_off" if is_i8 else "  %k_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %K, i64 %k_off\n  %k_i8 = bitcast bfloat addrspace(1)* %k_ptr to i8 addrspace(1)*"
        if is_i8:
            sk_ld = f"  %skp0_t = getelementptr inbounds [{BKV} x float], [{BKV} x float] addrspace(3)* {sm_sk}, i64 0, i64 %lane64\n  %skv0_t = load float, float addrspace(3)* %skp0_t, align 4\n" + (f"  %l32_t = or i64 %lane64, 32\n  %skp1_t = getelementptr inbounds [{BKV} x float], [{BKV} x float] addrspace(3)* {sm_sk}, i64 0, i64 %l32_t\n  %skv1_t = load float, float addrspace(3)* %skp1_t, align 4\n" if cols_per_lane == 2 else "")
            sc_body = (
                f"{ct_qk.coord('%s_raw', '%si', '%coord_i8', dt_i32, '%nt')}\n  %slk = load i32, i32* %coord_0, align 4\n  %slq = load i32, i32* %coord_1, align 4\n"
                f"  %slk64 = zext i32 %slk to i64\n  %slq64 = zext i32 %slq to i64\n{ct_qk.ptr('%sep', '%s_raw', '%si')}\n  %sep_i = bitcast i8* %sep to i32*\n  %sv_i = load i32, i32* %sep_i, align 4\n"
                f"  %sv_f = call fast float @air.convert.f.f32.s.i32(i32 %sv_i) #11\n  %s_tg_row = shl nuw i64 %slq64, {bkv_sh}\n  %s_tg_idx = or i64 %s_tg_row, %slk64\n"
                f"  %s_tg_p = getelementptr inbounds [{tile_elems} x float], [{tile_elems} x float] addrspace(3)* {sm_s}, i64 0, i64 %s_tg_idx\n  store float %sv_f, float addrspace(3)* %s_tg_p, align 4\n"
            )
            store_s_ir = f"  br label %sc_hdr\n{ct_qk.iter_loop('sc', '%do_qk', 'sc_done', '%s_raw', '%num_el_s', '%nt', sc_body, iv='%si', ok_v='%sok')}\nsc_done:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n{sk_ld}"
        else:
            store_s_ir = f"{ct_qk.store_tg_f32('%s_raw', '%tS_raw', '%nt')}\n  call void @air.wg.barrier(i32 2, i32 1) #15"

        resc_body = (
            f"{ct_pv.coord('%o_raw', '%ri', '%coord_i8', dt_i32, '%nt')}\n  %olc = load i32, i32* %coord_0, align 4\n  %olc64 = zext i32 %olc to i64\n"
            f"  %rap = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_a}, i64 0, i64 %olc64\n  %rav = load float, float addrspace(3)* %rap, align 4\n"
            f"{ct_pv.ptr('%op_el', '%o_raw', '%ri')}\n  %op_f = bitcast i8* %op_el to float*\n  %ov_old = load float, float* %op_f, align 4\n"
            f"  %ov_new = fmul fast float %ov_old, %rav\n  store float %ov_new, float* %op_f, align 4\n"
        )
        norm_body = (
            f"{ct_pv.coord('%o_raw', '%ni', '%coord_i8', dt_i32, '%nt')}\n  %nlc = load i32, i32* %coord_0, align 4\n  %nlr = load i32, i32* %coord_1, align 4\n"
            f"  %n_qok = icmp ult i32 %nlc, %s_rows\n  %n_vok = icmp ult i32 %nlr, %s_cols\n  %n_inb = and i1 %n_qok, %n_vok\n  br i1 %n_inb, label %norm_st, label %norm_latch\nnorm_st:\n"
            f"  %nlc64 = zext i32 %nlc to i64\n  %nlr64 = zext i32 %nlr to i64\n"
            f"  %nlp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %nlc64\n  %nlv = load float, float addrspace(3)* %nlp, align 4\n"
            f"  %nl_safe = call fast float @air.fast_fmax.f32(float %nlv, float {_f32_llvm_hex(1e-12)}) #11\n"
            f"{ct_pv.ptr('%nop', '%o_raw', '%ni')}\n  %nop_f = bitcast i8* %nop to float*\n  %nov = load float, float* %nop_f, align 4\n  %no_fin = fdiv fast float %nov, %nl_safe\n"
            f"  %qg_64 = add nuw i64 %q0_64, %nlc64\n  %vg_64 = add nuw i64 %v0_64, %nlr64\n"
            f"  %o_m = mul nuw i64 %qg_64, {so_m}\n  %o_d = mul nuw i64 %vg_64, {so_d}\n  %o_md = add nuw i64 %o_m, %o_d\n  %o_off = add nuw i64 {boffs['o']}, %o_md\n{o_store_ir}\n"
        )

        ir = (
            f"\n{ct_qk.desc_const(desc_qk)}\n{ct_pv.desc_const(desc_pv)}\n"
            f"{sm_s} = internal addrspace(3) global [{tile_elems} x float] undef, align 16\n{sm_p} = internal addrspace(3) global [{tile_elems} x bfloat] undef, align 16\n"
            f"{sm_m} = internal addrspace(3) global [{BQ} x float] undef, align 16\n{sm_l} = internal addrspace(3) global [{BQ} x float] undef, align 16\n"
            f"{sm_a} = internal addrspace(3) global [{BQ} x float] undef, align 16\n{sm_rc} = internal addrspace(3) global [2 x i32] undef, align 4\n"
            f"{extra_smem}{ct_qk.sz_fn(sz_s, 2)}\n{ct_pv.sz_fn(sz_o, 2)}\n"
            f'define void @{name}({qk_ty} addrspace(1)* noundef "air-buffer-no-alias" %Q, {qk_ty} addrspace(1)* noundef "air-buffer-no-alias" %K, bfloat addrspace(1)* noundef "air-buffer-no-alias" %V, {scale_sig}{out_sig}, i32 noundef %tid, <3 x i32> noundef %group) local_unnamed_addr #0 {{\nentry:\n'
            f"  %coord = alloca [2 x i32], align 4\n{_emit_strided_allocas('Q', 'K', 'V', 'P')}\n"
            f"  %dqk = alloca {_DESC_TY}, align 4\n  %dpv = alloca {_DESC_TY}, align 4\n  %tsz = tail call i64 @mesh_tensor_size() #9\n"
            f"  %tQ_raw = alloca i8, i64 %tsz, align 8\n  %tK_raw = alloca i8, i64 %tsz, align 8\n  %tV_raw = alloca i8, i64 %tsz, align 8\n  %tP_raw = alloca i8, i64 %tsz, align 8\n{ts_alloc}\n"
            f"  %ssz = tail call i64 {sz_s}() #9\n  %s_raw = alloca i8, i64 %ssz, align 4\n  %osz = tail call i64 {sz_o}() #9\n  %o_raw = alloca i8, i64 %osz, align 4\n"
            f"  %gx_raw = extractelement <3 x i32> %group, i64 0\n  %gy_raw = extractelement <3 x i32> %group, i64 1\n  %gz_raw = extractelement <3 x i32> %group, i64 2\n"
            f"{bdec_ir}\n{q_blk_ir}\n  %q0 = shl nuw i32 %q_blk, {bq_sh}\n  %v0 = shl nuw i32 %gy_raw, {bv_sh}\n  %q0_64 = zext i32 %q0 to i64\n  %v0_64 = zext i32 %v0 to i64\n"
            f"  %rem_q = sub i32 {Q_len}, %q0\n  %lt_q = icmp ult i32 %rem_q, {BQ}\n  %s_rows = select i1 %lt_q, i32 %rem_q, i32 {BQ}\n"
            f"  %rem_v = sub i32 {D_v}, %v0\n  %lt_v = icmp ult i32 %rem_v, {BV}\n  %s_cols = select i1 %lt_v, i32 %rem_v, i32 {BV}\n{k_lim_ir}\n{k_full_ir}\n"
            f"  %sg = lshr i32 %tid, 5\n  %lane = and i32 %tid, 31\n  %lane64 = zext i32 %lane to i64\n  %is_l0 = icmp eq i32 %lane, 0\n  %is_t0 = icmp eq i32 %tid, 0\n"
            f"  %lt_bq = icmp ult i32 %tid, {BQ}\n  br i1 %lt_bq, label %init_ml, label %init_tensors\ninit_ml:\n"
            f"  %tbq_64 = zext i32 %tid to i64\n  %im_p = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 %tbq_64\n"
            f"  %il_p = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %tbq_64\n"
            f"  store float {_f32_llvm_hex(-1.0e30)}, float addrspace(3)* %im_p, align 4\n  store float 0.000000e+00, float addrspace(3)* %il_p, align 4\n{init_sq_ir}\n"
            f"  br i1 %is_t0, label %init_rc, label %init_tensors\ninit_rc:\n"
            f"  %rc0_i = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* {sm_rc}, i64 0, i64 0\n  %rc1_i = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* {sm_rc}, i64 0, i64 1\n"
            f"  store i32 0, i32 addrspace(3)* %rc0_i, align 4\n  store i32 0, i32 addrspace(3)* %rc1_i, align 4\n  br label %init_tensors\ninit_tensors:\n"
            f"  %q_m = mul nuw i64 %q0_64, {sq_m}\n  %q_off = add nuw i64 {boffs['q']}, %q_m\n{q_cast}\n{_emit_strided_tensor_2d('Q', '%q_i8', D_k, '%s_rows', sq_d, sq_m, tc_qk)}\n"
            f"{ts_init}\n{_emit_tensor_meta_setup('K', sk_d, sk_l, e0=D_k)}\n{_emit_tensor_meta_setup('V', sv_d, sv_l, e0='%s_cols')}\n"
            f"  %p_base = getelementptr inbounds [{tile_elems} x bfloat], [{tile_elems} x bfloat] addrspace(3)* {sm_p}, i64 0, i64 0\n  %p_i8 = bitcast bfloat addrspace(3)* %p_base to i8 addrspace(3)*\n"
            f"{_emit_tensor_meta_setup('P', 1, BKV, e1='%s_rows' if is_i8 else BQ)}\n  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11\n  %nt = shl i32 %sgsz, 2\n"
            f"{_ct_desc_copy('%dqk', desc_qk, 'dqk')}\n{_ct_desc_copy('%dpv', desc_pv, 'dpv')}\n"
            f"{ct_qk.init('%s_raw', '%nt')}\n{ct_qk.ptr('%s_base', '%s_raw', -1)}\n{num_el_s_ir}\n"
            f"{ct_pv.init('%o_raw', '%nt')}\n{ct_pv.ptr('%o_base', '%o_raw', -1)}\n{ct_pv.num('%num_el_o', '%o_raw', '%nt')}\n{_emit_coord_ptrs()}\n  br label %zero_o_hdr\n"
            f"{ct_pv.zero_loop('zero_o_hdr', 'zero_o_body', '%init_tensors', 'kv_pre', '%o_raw', is_f32=True, num_var='%num_el_o')}\n"
            f"kv_pre:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  %v_col_off = mul nuw i64 %v0_64, {sv_d}\n  %v_base_b = add nuw i64 {boffs['v']}, %v_col_off\n"
            f"  %has_kv = icmp ult i32 %k_start, %k_end\n  br i1 %has_kv, label %kv_loop, label %finalize\nkv_loop:\n"
            f"  %k0 = phi i32 [ %k_start, %kv_pre ], [ %k0_next, %kv_latch ]\n  %k0_64 = zext i32 %k0 to i64\n  %rem_k = sub i32 {KV_len}, %k0\n  %lt_k = icmp ult i32 %rem_k, {BKV}\n  %k_len = select i1 %lt_k, i32 %rem_k, i32 {BKV}\n"
            f"  %not_k0 = icmp ne i32 %k0, %k_start\n  %k_idx = lshr i32 %k0, {bkv_sh}\n  %par = and i32 %k_idx, 1\n  %par_nx = xor i32 %par, 1\n  %par64 = zext i32 %par to i64\n  %par_nx64 = zext i32 %par_nx to i64\n"
            f"  %rc_cur_p = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* {sm_rc}, i64 0, i64 %par64\n  %rc_nx_p = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* {sm_rc}, i64 0, i64 %par_nx64\n"
            f"  br i1 %is_t0, label %clr_rc_nx, label %ld_sk_chk\nclr_rc_nx:\n  store i32 0, i32 addrspace(3)* %rc_nx_p, align 4\n  br label %ld_sk_chk\n{ld_sk_ir}\n"
            f"do_qk:\n  %k_l_off = mul nuw i64 %k0_64, {sk_l}\n  %k_off = add nuw i64 {boffs['k']}, %k_l_off\n{k_cast}\n  store i32 %k_len, i32* %eK1, align 4\n"
            f"{_ct_tensor_init('global', '%tK', '%k_i8', '%eK_p', '%sK_p', tc_qk)}\n{_ct_run(qk_op, '%dqk', '%tQ_raw', '%tK_raw', '%s_base', '%nt')}\n{store_s_ir}\n"
            f"  %is_inner = icmp ult i32 %k0, %k_full_end\n  br i1 %is_inner, label %sm_pre_in, label %sm_pre_bd\nsm_pre_in:\n  br label %sm_hdr_in\n{_sm_row_body(True)}\nsm_pre_bd:\n  br label %sm_hdr_bd\n{_sm_row_body(False)}\n"
            f"after_sm:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n  %rc_flag = load i32, i32 addrspace(3)* %rc_cur_p, align 4\n  %do_rc = icmp ne i32 %rc_flag, 0\n  br i1 %do_rc, label %resc_pre, label %do_pv\n"
            f"resc_pre:\n  br label %resc_hdr\n{ct_pv.iter_loop('resc', '%resc_pre', 'do_pv', '%o_raw', '%num_el_o', '%nt', resc_body, iv='%ri', ok_v='%rok')}\n"
            f"do_pv:\n  %v_l_off = mul nuw i64 %k0_64, {sv_l}\n  %v_off = add nuw i64 %v_base_b, %v_l_off\n"
            f"  %v_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %V, i64 %v_off\n  %v_i8 = bitcast bfloat addrspace(1)* %v_ptr to i8 addrspace(1)*\n"
            f"  store i32 %k_len, i32* %eV1, align 4\n{_ct_tensor_init('global', '%tV', '%v_i8', '%eV_p', '%sV_p', tc_bf16)}\n"
            f"  store i32 %k_len, i32* %eP0, align 4\n{_ct_tensor_init('local', '%tP', '%p_i8', '%eP_p', '%sP_p', tc_bf16)}\n"
            f"{_ct_run(_NAX_TG_RUN_BF16, '%dpv', '%tV_raw', '%tP_raw', '%o_base', '%nt')}\n  br label %kv_latch\n"
            f"kv_latch:\n  %k0_next = add nuw i32 %k0, {BKV}\n  %more_kv = icmp ult i32 %k0_next, %k_end\n  br i1 %more_kv, label %kv_loop, label %finalize\n"
            f"finalize:\n  br label %norm_hdr\n{ct_pv.iter_loop('norm', '%finalize', lse_done, '%o_raw', '%num_el_o', '%nt', norm_body, iv='%ni', ok_v='%nok')}\n"
            f"{lse_store_ir}\nexit:\n  ret void\n}}\n"
        )
        return self._register(AirKernelSpec(name, kind, eff_wg), ir)

    def emit_monoid_split_combine(self, name: str, total_batch: int, Q_len: int, D_v: int, num_splits: int) -> AirKernelSpec:
        """L1 MonoidFold combine for ALG_C1_LIFTED (OnlineSoftmax) Split-KV partials."""
        b_tot, q_len, d_v, splits = int(total_batch), int(Q_len), int(D_v), int(num_splits)
        if b_tot < 1 or q_len < 1 or d_v < 1 or splits < 2:
            raise ValueError(f"emit_monoid_split_combine({name!r}) invalid dims: total_batch={b_tot}, Q_len={q_len}, D_v={d_v}, num_splits={splits}")
        kind = "air_3b_skv_red_tid_u2"
        if name in self._seen:
            return AirKernelSpec(name, kind, d_v)
        lines: List[str] = []
        for s in range(splits):
            lines += [f"  %ls_b{s} = add nuw i64 %b_sp, {s}", f"  %ls_bq{s} = mul nuw i64 %ls_b{s}, {q_len}", f"  %ls_i{s} = add nuw i64 %ls_bq{s}, %q64", f"  %ls_p{s} = getelementptr inbounds float, float addrspace(1)* %LSE, i64 %ls_i{s}", f"  %lse{s} = load float, float addrspace(1)* %ls_p{s}, align 4"]
        cur_m = "%lse0"
        for s in range(1, splits):
            lines.append(f"  %mmax_{s} = call fast float @air.fast_fmax.f32(float {cur_m}, float %lse{s}) #11")
            cur_m = f"%mmax_{s}"
        for s in range(splits):
            lines += [f"  %dl{s} = fsub fast float %lse{s}, {cur_m}", f"  %w{s} = call fast float @air.fast_exp2.f32(float %dl{s}) #11", f"  %op_b{s} = mul nuw i64 %ls_i{s}, {d_v}", f"  %op_i{s} = add nuw i64 %op_b{s}, %d64", f"  %op_p{s} = getelementptr inbounds float, float addrspace(1)* %O_part, i64 %op_i{s}", f"  %ov{s} = load float, float addrspace(1)* %op_p{s}, align 4", f"  %wo{s} = fmul fast float %w{s}, %ov{s}"]
        cur_w, cur_o = "%w0", "%wo0"
        for s in range(1, splits):
            lines += [f"  %ws_{s} = fadd fast float {cur_w}, %w{s}", f"  %os_{s} = fadd fast float {cur_o}, %wo{s}"]
            cur_w, cur_o = f"%ws_{s}", f"%os_{s}"
        lines += [
            f"  %w_safe = call fast float @air.fast_fmax.f32(float {cur_w}, float {_f32_llvm_hex(1e-12)}) #11",
            f"  %o_fin = fdiv fast float {cur_o}, %w_safe", "  %o_bf = fptrunc float %o_fin to bfloat",
            f"  %ob_q = mul nuw i64 %b64, {q_len}", "  %ob_qi = add nuw i64 %ob_q, %q64",
            f"  %ob_d = mul nuw i64 %ob_qi, {d_v}", "  %ob_idx = add nuw i64 %ob_d, %d64",
            "  %out_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %ob_idx",
            "  store bfloat %o_bf, bfloat addrspace(1)* %out_p, align 2",
        ]
        ir = (
            f'\ndefine void @{name}(float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %O_part, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %LSE, bfloat addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %O, i32 noundef %tid, <2 x i32> noundef %group) local_unnamed_addr #0 {{\nentry:\n'
            f"  %q = extractelement <2 x i32> %group, i64 0\n  %b = extractelement <2 x i32> %group, i64 1\n"
            f"  %q_ok = icmp ult i32 %q, {q_len}\n  %b_ok = icmp ult i32 %b, {b_tot}\n  %d_ok = icmp ult i32 %tid, {d_v}\n"
            f"  %qb_ok = and i1 %q_ok, %b_ok\n  %inb = and i1 %qb_ok, %d_ok\n  br i1 %inb, label %body, label %exit\nbody:\n"
            f"  %q64 = zext i32 %q to i64\n  %b64 = zext i32 %b to i64\n  %d64 = zext i32 %tid to i64\n  %b_sp = mul nuw i64 %b64, {splits}\n"
            f"{chr(10).join(lines)}\n  br label %exit\nexit:\n  ret void\n}}\n"
        )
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
        _check_plan_tile("add_mixed_stratum_contraction_air", plan, BM, BN, nsg)
        unpack_i4_tg = (q_bits == 4) and (self.cap.abi_version < 2)
        eff_lo_bk = int(bk_step) if bk_step is not None else (int(plan.bk) if plan is not None else 64)
        if unpack_i4_tg and eff_lo_bk != 64:
            raise ValueError(f"add_mixed_stratum_contraction_air ABI-v1 i4 unpack requires bk_step=64, got bk_step={eff_lo_bk}")
        kind, max_wg = ("air_7b_mixed_tid_u3" if unpack_i4_tg else "air_7b_mixed_u3"), nsg * 32
        if name in self._seen:
            return AirKernelSpec(name, kind, max_wg)

        bm_sh, bn_sh, sg_sh = _log2_exact(BM), _log2_exact(BN), _log2_exact(nsg)
        b_is_i4 = (q_bits == 4) and (self.cap.abi_version >= 2)
        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_bf16, dt_f32, dt_i8, dt_i32 = dc["bf16"], dc["f32"], dc["i8"], dc["i32"]
        dt_b, tc_bf16, tc_f32, tc_i8 = (dc["i4"] if b_is_i4 else dt_i8), tdc["bf16"], tdc["f32"], tdc["i8"]
        tc_b, op_q = (tdc["i4"] if b_is_i4 else tc_i8), _NAX_OP_RUN[("i8", "i4") if b_is_i4 else ("i8", "i8")]
        bq_row_bytes, scale_hex = ((K_q // 2) if (q_bits == 4) else K_q), _f32_llvm_hex(float(scale))
        desc_hi, desc_lo, sm_c, sz_hi, sz_lo = f"@_mx_dhi_{name}", f"@_mx_dlo_{name}", f"@_mx_smc_{name}", f"@_mx_szhi_{name}", f"@_mx_szlo_{name}"
        eff_sram = int(sram_budget_bytes) if sram_budget_bytes is not None else (int(getattr(plan, "sram_bytes", 0)) if (plan is not None and int(getattr(plan, "sram_bytes", 0)) > 0) else None)
        req_unaliased = BM * BN * 4 + 2 * BN * eff_lo_bk + (BM + BN) * 4
        if alias_sm is not None:
            if bool(alias_sm) and not unpack_i4_tg:
                raise ValueError("add_mixed_stratum_contraction_air alias_sm=True requires ABI-v1 i4 TG unpack")
            eff_alias = bool(alias_sm)
            if unpack_i4_tg and not eff_alias and sram_budget_bytes is not None and req_unaliased > int(sram_budget_bytes):
                raise ValueError(f"add_mixed_stratum_contraction_air unaliased SRAM ({req_unaliased} B) exceeds sram_budget_bytes={sram_budget_bytes}")
        else:
            eff_alias = unpack_i4_tg and eff_sram is not None and (req_unaliased > eff_sram)

        ct_hi = _CtCfg(BM, BN, _BK_FULL, dt_bf16, dt_bf16, dt_f32)
        if unpack_i4_tg:
            sm_b0, sm_b1, sm_sa, sm_sb = f"@_mx_smb0_{name}", f"@_mx_smb1_{name}", f"@_mx_smsa_{name}", f"@_mx_smsb_{name}"
            ct_lo = _CtCfg(BM, BN, 64, dt_i8, dt_i8, dt_i32, 0, 1, 1, 1)
            tid_arg, tb1_al, epi_pred = "i32 noundef %tid, ", "  %tB1_raw = alloca i8, i64 %tsz, align 8\n", "%epi_pre"
            if eff_alias and 2 * BN * 64 > BM * BN * 4:
                raise ValueError(f"Aliased TG scratch too small for BM={BM}, BN={BN}")
            sm_b_decl = "" if eff_alias else f"{sm_b0} = internal addrspace(3) global [{BN * 64} x i8] undef, align 16\n{sm_b1} = internal addrspace(3) global [{BN * 64} x i8] undef, align 16\n{sm_sa} = internal addrspace(3) global [{BM} x float] undef, align 16\n{sm_sb} = internal addrspace(3) global [{BN} x float] undef, align 16\n"
            if (BN * 8) % max_wg != 0:
                raise ValueError(f"BN*8={BN * 8} not divisible by wg={max_wg}")
            wpt = (BN * 8) // max_wg
            cpr = 8 // wpt
            u_setup = [f"  %u_r = lshr i32 %tid, {_log2_exact(cpr)}", "  %u_rok = icmp ult i32 %u_r, %en", "  %u_r64 = zext i32 %u_r to i64", "  %u_dst_r = shl nuw i64 %u_r64, 6"]
            u_setup += ([f"  %u_ch = and i32 %tid, {cpr - 1}", "  %u_ch64 = zext i32 %u_ch to i64", f"  %u_src_co = mul nuw i64 %u_ch64, {wpt * 4}", f"  %u_dst_co = mul nuw i64 %u_ch64, {wpt * 8}", "  %u_dst_base = add nuw i64 %u_dst_r, %u_dst_co"] if cpr > 1 else ["  %u_src_co = add nuw i64 0, 0", "  %u_dst_base = add nuw i64 %u_dst_r, 0"])
            u_setup += ["  %u_gn = add nuw i64 %col0_64, %u_r64", f"  %u_brow = mul nuw i64 %u_gn, {bq_row_bytes}", "  %u_bbase = add nuw i64 %u_brow, %u_src_co"]
            if eff_alias or BM > max_wg or BN > max_wg:
                sc_ld, epi_sc = "  br label %lo_pre\nlo_pre:\n", "  %sap = getelementptr inbounds float, float addrspace(1)* %sA, i64 %gm\n  %sbp = getelementptr inbounds float, float addrspace(1)* %sB, i64 %gn\n  %sav = load float, float addrspace(1)* %sap, align 4\n  %sbv = load float, float addrspace(1)* %sbp, align 4"
            else:
                sc_ld = _emit_tg_scale_load_ir(BM, BN, "%em", "%en", "%sA", "%sB", sm_sa, sm_sb, pfx_a="sa", pfx_b="sb", next_lbl="lo_pre")
                epi_sc = f"  %sap = getelementptr inbounds [{BM} x float], [{BM} x float] addrspace(3)* {sm_sa}, i64 0, i64 %lr64\n  %sbp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_sb}, i64 0, i64 %lc64\n  %sav = load float, float addrspace(3)* %sap, align 4\n  %sbv = load float, float addrspace(3)* %sbp, align 4"
            smb_init = (f"  %smc_alias_b = getelementptr inbounds [{BM * BN} x float], [{BM * BN} x float] addrspace(3)* {sm_c}, i64 0, i64 0\n  %smb0_base = bitcast float addrspace(3)* %smc_alias_b to i8 addrspace(3)*\n  %smb1_base = getelementptr inbounds i8, i8 addrspace(3)* %smb0_base, i64 {BN * 64}") if eff_alias else f"  %smb0_base = getelementptr inbounds [{BN * 64} x i8], [{BN * 64} x i8] addrspace(3)* {sm_b0}, i64 0, i64 0\n  %smb1_base = getelementptr inbounds [{BN * 64} x i8], [{BN * 64} x i8] addrspace(3)* {sm_b1}, i64 0, i64 0"
            kloop = _emit_i8_dbuf_kloop(K_q, 64, 6, tc_i8, "epi_pre", lambda kv, bp, pf: _emit_i8_unpack_stage("int4", "%B_lo", wpt * 8, kv, bp, pf))
            stratum1_ir = (
                f"{ct_lo.init('%clo_raw', '%nt')}\n{_ct_desc_copy('%d_lo', desc_lo, 'dlo')}\n{ct_lo.ptr('%clo_base', '%clo_raw', -1)}\n{ct_lo.num('%num_el', '%clo_raw', '%nt')}\n  br label %z_lo_hdr\n"
                f"{ct_lo.zero_loop('z_lo_hdr', 'z_lo_body', '%entry', 'sc_ld_entry', '%clo_raw')}\n"
                f"sc_ld_entry:\n{sc_ld}  %alo_row_off = mul nuw i64 %row0_64, {K_q}\n"
                f"  store i32 64, i32* %eA0, align 4\n  store i32 %em, i32* %eA1, align 4\n  store i32 1, i32* %sA0, align 4\n  store i32 {K_q}, i32* %sA1, align 4\n"
                f"{smb_init}\n  store i32 64, i32* %eB0, align 4\n  store i32 %en, i32* %eB1, align 4\n  store i32 1, i32* %sB0, align 4\n  store i32 64, i32* %sB1, align 4\n"
                f"{_ct_tensor_init('local', '%tB', '%smb0_base', '%eB_p', '%sB_p', tc_i8)}\n  %tB1 = bitcast i8* %tB1_raw to %struct._tensor_t*\n{_ct_tensor_init('local', '%tB1', '%smb1_base', '%eB_p', '%sB_p', tc_i8)}\n"
                f"{chr(10).join(u_setup)}\n{kloop}\nepi_pre:"
            )
        else:
            ct_lo = _CtCfg(BM, BN, _BK_FULL, dt_i8, dt_b, dt_i32, 0, 1, 0, 0)
            sm_b_decl, tid_arg, tb1_al, epi_pred = "", "", "", "%entry"
            epi_sc = "  %sap = getelementptr inbounds float, float addrspace(1)* %sA, i64 %gm\n  %sbp = getelementptr inbounds float, float addrspace(1)* %sB, i64 %gn\n  %sav = load float, float addrspace(1)* %sap, align 4\n  %sbv = load float, float addrspace(1)* %sbp, align 4"
            stratum1_ir = (
                f"  %alo_off = mul nuw i64 %row0_64, {K_q}\n  %alo_p = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %alo_off\n"
                f"  store i32 {K_q}, i32* %eA0, align 4\n  store i32 %em, i32* %eA1, align 4\n  store i32 1, i32* %sA0, align 4\n  store i32 {K_q}, i32* %sA1, align 4\n"
                f"{_ct_tensor_init('global', '%tA', '%alo_p', '%eA_p', '%sA_p', tc_i8)}\n"
                f"  %blo_off = mul nuw i64 %col0_64, {bq_row_bytes}\n  %blo_p = getelementptr inbounds i8, i8 addrspace(1)* %B_lo, i64 %blo_off\n"
                f"  store i32 {K_q}, i32* %eB0, align 4\n  store i32 %en, i32* %eB1, align 4\n  store i32 1, i32* %sB0, align 4\n  store i32 {K_q}, i32* %sB1, align 4\n"
                f"{_ct_tensor_init('global', '%tB', '%blo_p', '%eB_p', '%sB_p', tc_b)}\n"
                f"{ct_lo.init('%clo_raw', '%nt')}\n{_ct_desc_copy('%d_lo', desc_lo, 'dlo')}\n{ct_lo.ptr('%clo_base', '%clo_raw', -1)}\n"
                f"{_ct_run(op_q, '%d_lo', '%tA_raw', '%tB_raw', '%clo_base', '%nt')}\n  call void @air.wg.barrier(i32 2, i32 1) #15\n{ct_lo.num('%num_el', '%clo_raw', '%nt')}"
            )

        stratum0_ir = _emit_bf16_hi_stratum_to_smem(ct_hi, desc_hi, sm_c, K_bf16, K_bf16, "%B_hi", tc_bf16, tc_f32)
        body_strata = f"{stratum1_ir}\n  call void @air.wg.barrier(i32 2, i32 1) #15\n{stratum0_ir}\n  call void @air.wg.barrier(i32 2, i32 1) #15" if eff_alias else f"{stratum0_ir}\n{stratum1_ir}"
        epi_body = (
            f"{ct_lo.coord('%clo_raw', '%i', '%coord_i8', dt_i32, '%nt')}\n  %lc = load i32, i32* %coord_0, align 4\n  %lr = load i32, i32* %coord_1, align 4\n"
            f"  %mok = icmp ult i32 %lr, %em\n  %nok = icmp ult i32 %lc, %en\n  %inb = and i1 %mok, %nok\n  br i1 %inb, label %epi_st, label %epi_latch\nepi_st:\n"
            f"  %lr64 = zext i32 %lr to i64\n  %lc64 = zext i32 %lc to i64\n{ct_lo.ptr('%cp', '%clo_raw', '%i')}\n  %cp_i = bitcast i8* %cp to i32*\n  %ci = load i32, i32* %cp_i, align 4\n"
            f"  %cf_lo = call fast float @air.convert.f.f32.s.i32(i32 %ci) #11\n  %gm = add nuw i64 %row0_64, %lr64\n  %gn = add nuw i64 %col0_64, %lc64\n{epi_sc}\n"
            f"  %sab = fmul fast float %sav, %sbv\n  %lo_sc = fmul fast float %cf_lo, %sab\n  %sm_row = shl nuw i64 %lr64, {bn_sh}\n  %sm_idx = or i64 %sm_row, %lc64\n"
            f"  %sm_p = getelementptr inbounds [{BM * BN} x float], [{BM * BN} x float] addrspace(3)* {sm_c}, i64 0, i64 %sm_idx\n  %hi_v = load float, float addrspace(3)* %sm_p, align 4\n"
            f"  %sum_v = fadd fast float %hi_v, %lo_sc\n  %fin_v = fmul fast float %sum_v, {scale_hex}\n  %out_bf = fptrunc float %fin_v to bfloat\n"
            f"  %om = mul nuw i64 %gm, {N}\n  %oi = add nuw i64 %om, %gn\n  %op = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %oi\n  store bfloat %out_bf, bfloat addrspace(1)* %op, align 2\n"
        )
        ir = (
            f"\n{ct_hi.desc_const(desc_hi)}\n{ct_lo.desc_const(desc_lo)}\n{sm_c} = internal addrspace(3) global [{BM * BN} x float] undef, align 16\n"
            f"{sm_b_decl}{ct_hi.sz_fn(sz_hi, sg_sh)}\n{ct_lo.sz_fn(sz_lo, sg_sh)}\n"
            f'define void @{name}(bfloat addrspace(1)* noundef "air-buffer-no-alias" %A_hi, bfloat addrspace(1)* noundef "air-buffer-no-alias" %B_hi, i8 addrspace(1)* noundef "air-buffer-no-alias" %A_lo, i8 addrspace(1)* noundef "air-buffer-no-alias" %B_lo, float addrspace(1)* noundef "air-buffer-no-alias" %sA, float addrspace(1)* noundef "air-buffer-no-alias" %sB, bfloat addrspace(1)* noundef "air-buffer-no-alias" %O, {tid_arg}<3 x i32> noundef %group) local_unnamed_addr #0 {{\nentry:\n'
            f"  %coord = alloca [2 x i32], align 4\n{_emit_strided_allocas('A', 'B', 'C')}\n"
            f"  %d_hi = alloca {_DESC_TY}, align 4\n  %d_lo = alloca {_DESC_TY}, align 4\n  %tsz = tail call i64 @mesh_tensor_size() #9\n"
            f"  %tA_raw = alloca i8, i64 %tsz, align 8\n  %tB_raw = alloca i8, i64 %tsz, align 8\n{tb1_al}  %tC_raw = alloca i8, i64 %tsz, align 8\n"
            f"  %hsz = tail call i64 {sz_hi}() #9\n  %chi_raw = alloca i8, i64 %hsz, align 4\n  %lsz = tail call i64 {sz_lo}() #9\n  %clo_raw = alloca i8, i64 %lsz, align 4\n"
            f"  %gx = extractelement <3 x i32> %group, i64 0\n  %gy = extractelement <3 x i32> %group, i64 1\n"
            f"  %row0 = shl nuw i32 %gx, {bm_sh}\n  %col0 = shl nuw i32 %gy, {bn_sh}\n  %row0_64 = zext i32 %row0 to i64\n  %col0_64 = zext i32 %col0 to i64\n"
            f"{_emit_clamp_ext(M, N, BM, BN, m_var='%em', n_var='%en', lt_m='%lt_m', lt_n='%lt_n')}  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11\n  %nt = shl i32 %sgsz, {sg_sh}\n"
            f"{_emit_tensor_meta_setup('A', None, None)}\n{_emit_tensor_meta_setup('B', None, None)}\n{body_strata}\n{_emit_coord_ptrs()}\n  br label %epi_hdr\n"
            f"{ct_lo.iter_loop('epi', epi_pred, 'exit', '%clo_raw', '%num_el', '%nt', epi_body, ok_v='%ok')}\nexit:\n  ret void\n}}\n"
        )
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
            raise ValueError(f"add_mixed_stratum_ks4_air with q_bits=4 requires TensorOps ABI v2 (cap={self.cap.key!r} has abi_version={self.cap.abi_version})")
        _check_plan_tile("add_mixed_stratum_ks4_air", plan, 32, 32, 4, split=4)
        if K_q < 256 or (K_q % 64) != 0:
            raise ValueError(f"add_mixed_stratum_ks4_air requires K_q>=256, K_q%64==0, got K_q={K_q}")
        if sram_budget_bytes is not None:
            req_sram = 4096 * 4 + 64 * 4 + (1024 * 4 if K_bf16 > 0 else 0)
            if req_sram > int(sram_budget_bytes):
                raise ValueError(f"add_mixed_stratum_ks4_air required TG SRAM ({req_sram} B) exceeds sram_budget_bytes={sram_budget_bytes}")

        b_is_i4 = q_bits == 4
        k_len_val, k_split_ir = _emit_k_split4_ir(K_q)
        dc, tdc = self.cap.dtype_codes, self.cap.tensor_dtype_codes
        dt_bf16, dt_f32, dt_i8, dt_i32 = dc["bf16"], dc["f32"], dc["i8"], dc["i32"]
        dt_b, tc_bf16, tc_i8 = (dc["i4"] if b_is_i4 else dt_i8), tdc["bf16"], tdc["i8"]
        tc_b, op_q = (tdc["i4"] if b_is_i4 else tc_i8), _NAX_OP_RUN[("i8", "i4") if b_is_i4 else ("i8", "i8")]
        ct_lo = _CtCfg(32, 32, _BK_FULL, dt_i8, dt_b, dt_i32)
        ct_hi = _CtCfg(32, 32, _BK_FULL, dt_bf16, dt_bf16, dt_f32)
        scale_hex = _f32_llvm_hex(float(scale)) if abs(float(scale) - 1.0) > 1e-12 else None
        desc_g, sz_lo, sz_hi, sm_red, sm_hi, sm_sa, sm_sb = (f"@_mxk4_{x}_{name}" for x in ("d", "szl", "szh", "red", "hi", "sa", "sb"))
        hi_sz_def = f"{ct_hi.sz_fn(sz_hi)}\n{sm_hi} = internal addrspace(3) global [1024 x float] undef, align 16\n" if K_bf16 > 0 else ""
        hi_run_ir = (
            f"  %is_sg0 = icmp eq i32 %sg, 0\n  br i1 %is_sg0, label %hi_run, label %reduce\nhi_run:\n"
            f"  %hsz = tail call i64 {sz_hi}() #9\n  %h_raw = alloca i8, i64 %hsz, align 4\n"
            f"  %ahi_row = mul nuw i64 %row0_64, {K_bf16}\n  %ahi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %A_hi, i64 %ahi_row\n  %ahi_i8 = bitcast bfloat addrspace(1)* %ahi_p to i8 addrspace(1)*\n"
            f"  store i32 {K_bf16}, i32* %eA0, align 4\n  store i32 %s_rows, i32* %eA1, align 4\n  store i32 1, i32* %sA0, align 4\n  store i32 {K_bf16}, i32* %sA1, align 4\n"
            f"{_ct_tensor_init('global', '%tA', '%ahi_i8', '%eA_p', '%sA_p', tc_bf16)}\n"
            f"  %bhi_row = mul nuw i64 %col0_64, {K_bf16}\n  %bhi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %B_hi, i64 %bhi_row\n  %bhi_i8 = bitcast bfloat addrspace(1)* %bhi_p to i8 addrspace(1)*\n"
            f"  store i32 {K_bf16}, i32* %eB0, align 4\n  store i32 %s_cols, i32* %eB1, align 4\n  store i32 1, i32* %sB0, align 4\n  store i32 {K_bf16}, i32* %sB1, align 4\n"
            f"{_ct_tensor_init('global', '%tB', '%bhi_i8', '%eB_p', '%sB_p', tc_bf16)}\n"
            f"{ct_hi.init('%h_raw', '%sgsz')}\n{ct_hi.ptr('%h_base', '%h_raw', -1)}\n"
            f"{_ct_run(_NAX_OP_RUN[('bf16', 'bf16')], '%desc', '%tA_raw', '%tB_raw', '%h_base', '%sgsz')}\n"
            f"{ct_hi.num('%hi_nel', '%h_raw', '%sgsz')}\n"
            f"{ct_hi.scatter_loop('%hi_run', 'reduce', sm_hi, 'float', dt_i32, raw='%h_raw', pfx='hi', sm_len=1024, use_sg_base=False)}\n"
        ) if K_bf16 > 0 else "  br label %reduce\n"

        ab_ir = _emit_nax_ab_tensors(
            K=K_q, N=N, k_len=k_len_val, ext_m="%s_rows", ext_n="%s_cols", is_bf16=False, b_is_i4=b_is_i4,
            tc_a=tc_i8, tc_b=tc_b, trans_a=False, trans_b=True, m_stride=M, k_off="%k_off", buf_a="%A_lo", buf_b="%B_lo",
        )
        epi_ir = _emit_ks4_pred_epi(
            M=M, N=N, sm_red=sm_red, acc_ty="i32", is_bf16=False, sm_sw=sm_sb, sx_val="%sa_v",
            out_buf="%O", y_rbase_var="%y_row_base", sm_hi=(sm_hi if K_bf16 > 0 else ""),
            scale_hex=scale_hex, use_cg_offset=True,
        )
        ir = (
            f"\n{ct_lo.desc_const(desc_g)}\n{sm_red} = internal addrspace(3) global [4096 x i32] undef, align 16\n"
            f"{sm_sa} = internal addrspace(3) global [32 x float] undef, align 16\n{sm_sb} = internal addrspace(3) global [32 x float] undef, align 16\n"
            f"{hi_sz_def}{ct_lo.sz_fn(sz_lo)}\n"
            f'define void @{name}(bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A_hi, bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B_hi, i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A_lo, i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B_lo, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %sA, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %sB, bfloat addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %O, i32 noundef %tid, <3 x i32> noundef %group) local_unnamed_addr #0 {{\nentry:\n'
            f"  %coord = alloca [2 x i32], align 4\n{_emit_strided_allocas('A', 'B')}\n"
            f"  %desc = alloca {_DESC_TY}, align 4\n  %tsz = tail call i64 @mesh_tensor_size() #9\n"
            f"  %tA_raw = alloca i8, i64 %tsz, align 8\n  %tB_raw = alloca i8, i64 %tsz, align 8\n  %csz = tail call i64 {sz_lo}() #9\n  %c_raw = alloca i8, i64 %csz, align 4\n"
            f"  %gx = extractelement <3 x i32> %group, i64 0\n  %row0 = shl i32 %gx, 5\n  %gy = extractelement <3 x i32> %group, i64 1\n  %col0 = shl i32 %gy, 5\n  %sg = lshr i32 %tid, 5\n"
            f"{_emit_clamp_ext(M, N, 32, 32)}{_emit_tg_scale_load_ir(32, 32, '%s_rows', '%s_cols', '%sA', '%sB', sm_sa, sm_sb, pfx_a='sa', pfx_b='sb')}  %sg64 = zext i32 %sg to i64\n"
            f"{k_split_ir}  %row0_64 = zext i32 %row0 to i64\n  %col0_64 = zext i32 %col0 to i64\n{ab_ir}"
            f"  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11\n{ct_lo.init('%c_raw', '%sgsz')}\n{_ct_desc_copy('%desc', desc_g, 'desc')}\n"
            f"{ct_lo.ptr('%c_base', '%c_raw', -1)}\n{_ct_run(op_q, '%desc', '%tA_raw', '%tB_raw', '%c_base', '%sgsz')}\n"
            f"  %sg_base = shl nuw i32 %sg, 10\n{_emit_coord_ptrs()}\n{ct_lo.num('%sc_nel', '%c_raw', '%sgsz')}\n"
            f"{ct_lo.scatter_loop('%do_mm', 'after_lo', sm_red, 'i32', dt_i32)}\nafter_lo:\n{hi_run_ir}reduce:\n  call void @air.wg.barrier(i32 2, i32 1) #15\n"
            f"  %r_loc = lshr i32 %tid, 2\n  %c_grp = and i32 %tid, 3\n  %col_base = shl nuw i32 %c_grp, 3\n  %r_sh5 = shl nuw i32 %r_loc, 5\n"
            f"  %rg = add nuw i32 %row0, %r_loc\n  %rg64 = zext i32 %rg to i64\n  %y_row_base = mul nuw i64 %rg64, {N}\n"
            f"  %r_loc64 = zext i32 %r_loc to i64\n  %sap = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sa}, i64 0, i64 %r_loc64\n  %sa_v = load float, float addrspace(3)* %sap, align 4\n"
            f"{epi_ir}\n  ret void\n}}\n"
        )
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
        pfx, p0 = ("cooperative_destination_tensor_", "") if v1 else ("cooperative_tensor_", "i32 noundef, ")
        d7, sfx = f"{p0}i32, i32, i32, i8, i8, i8, i32", ' local_unnamed_addr #7 section "air.externally_defined"'
        run_sig = f"({_DESC_TY}* noundef nonnull align 4 dereferenceable(20), i8* noundef, i32 noundef, " + (
            "i8* noundef, i32 noundef, i8* noundef, i32 noundef)" if v1 else ", ".join(["i32 noundef"] * 5) + ", i8* noundef, " + ", ".join(["i32 noundef"] * 6) + ", i8* noundef, i32 noundef)"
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

        std_decls = "\n".join([
            "declare void @llvm.memcpy.p0i8.p0i8.i64(i8* noalias nocapture writeonly, i8* noalias nocapture readonly, i64, i1 immarg) #8",
            "declare i16 @air.get_descriptor_size_tensor(i16, i16) local_unnamed_addr #4",
            "declare i32 @air.get_simdgroup_size.i32() local_unnamed_addr #4",
            "declare float @air.convert.f.f32.s.i32(i32) local_unnamed_addr #4",
            "declare <4 x float> @air.convert.f.v4f32.s.v4i8(<4 x i8>) local_unnamed_addr #4",
            "declare <4 x float> @air.convert.f.v4f32.s.v4i32(<4 x i32>) local_unnamed_addr #4",
            "declare float @air.fma.f32(float, float, float) local_unnamed_addr #4",
            "declare <4 x float> @air.fma.v4f32(<4 x float>, <4 x float>, <4 x float>) local_unnamed_addr #4",
            "declare i8 @air.convert.s.i8.f.f32(float) local_unnamed_addr #4",
            *(f"declare float @air.{fn}.f32(float) local_unnamed_addr #4" for fn in ("fast_rsqrt", "fast_exp", "fast_exp2", "fast_log", "fast_tanh", "fast_fabs", "fast_rint")),
            "declare float @air.fast_fmax.f32(float, float) local_unnamed_addr #4",
            "declare float @air.fast_clamp.f32(float, float, float) local_unnamed_addr #4",
            "declare float @air.simd_sum.f32(float) local_unnamed_addr #15",
            "declare float @air.simd_max.f32(float) local_unnamed_addr #15",
            "declare float @air.simd_shuffle_xor.f32(float, i16) local_unnamed_addr #15",
            "declare void @air.wg.barrier(i32, i32) local_unnamed_addr #15",
            *(f"declare i{w} @air.load.system_coherent.volatile.i{w}.p1i{w}(i{w} addrspace(1)* noundef) local_unnamed_addr #9" for w in (16, 32, 64)),
            *(f"declare void @air.store.system_coherent.volatile.i{w}.p1i{w}(i{w}, i{w} addrspace(1)* noundef) local_unnamed_addr #9" for w in (16, 32, 64)),
            "declare void @air.atomic.fence(i32, i32, i32) local_unnamed_addr #9",
            "declare i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture, i32, i32, i32, i1) local_unnamed_addr #9",
            "declare void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture, i32, i32, i32, i1) local_unnamed_addr #9",
            "declare <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float) local_unnamed_addr #15",
            "declare <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p1bf16(bfloat addrspace(1)* nocapture readonly, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #17",
            "declare <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p3bf16(bfloat addrspace(3)* nocapture readonly, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #17",
            "declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64f32(<64 x bfloat>, <64 x bfloat>, <64 x float>) local_unnamed_addr #15",
            "declare void @air.simdgroup_matrix_8x8_store.v64bf16.p1bf16(<64 x bfloat>, bfloat addrspace(1)* nocapture writeonly, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #18",
            "declare void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float>, float addrspace(3)* nocapture writeonly, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #18",
            "declare void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture writeonly, i16, i8 addrspace(1)* readnone, i8* nocapture readonly, i8* nocapture readonly, i8) local_unnamed_addr #6",
            "declare void @air.init_strided_private_tensor.i32.local(%struct._tensor_t* nocapture writeonly, i16, i8 addrspace(3)* readnone, i8* nocapture readonly, i8* nocapture readonly, i8) local_unnamed_addr #6",
            "declare void @air.slice_private_tensor_private_tensor.s.i32(%struct._tensor_t* nocapture writeonly, %struct._tensor_t* nocapture readonly, i16, i8* nocapture readonly, i8* nocapture readonly) local_unnamed_addr #6",
        ])
        header = (
            f'source_filename = "{self.module_name}"\ntarget datalayout = "{c.datalayout}"\ntarget triple = "{c.target_triple}"\n\n'
            f"{_DESC_TY} = type {{ i32, i32, i32, i8, i8, i8, i32 }}\n%struct._tensor_t = type opaque\n\n"
            f"{std_decls}\n{tensorops_decls}\n\n"
            "define linkonce_odr hidden i64 @mesh_tensor_size() local_unnamed_addr #2 {\n"
            "  %s = tail call i16 @air.get_descriptor_size_tensor(i16 2, i16 4) #11\n  %z = zext i16 %s to i64\n  ret i64 %z\n}\n"
        )
        _TY_META = {"bfloat": (2, "bfloat"), "half": (2, "half"), "float": (4, "float"), "i32": (4, "int"), "i64": (8, "ulong"), "i8": (1, "char"), "u8": (1, "uchar"), "i16": (2, "short")}
        _SYS_META = {
            "lane": ("i32", "air.thread_index_in_simdgroup", "uint"), "sg": ("i32", "air.simdgroup_index_in_threadgroup", "uint"),
            "tid": ("i32", "air.thread_index_in_threadgroup", "uint"), "group_u1": ("i32", "air.threadgroup_position_in_grid", "uint"),
            "group_u2": ("<2 x i32>", "air.threadgroup_position_in_grid", "uint2"), "group_u3": ("<3 x i32>", "air.threadgroup_position_in_grid", "uint3"),
            "gid_u1": ("i32", "air.thread_position_in_grid", "uint"), "gid_u2": ("<2 x i32>", "air.thread_position_in_grid", "uint2"),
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
                    aid = mid
                    mid += 1
                    arg_ids.append(f"!{aid}")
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
                al_id = mid
                mid += 1
                k_meta_defs.append(f'!{al_id} = !{{{", ".join(arg_ids)}}}')
                cached = (f"void ({', '.join(sig_parts)})*", f"!{al_id}")
                schema_cache[args_schema] = cached
            sig, arg_md = cached
            k_meta_ids.append(f"!{mid}")
            k_meta_defs += [f"!{mid} = !{{{sig} @{sp.name}, !10, {arg_md}, !{mid + 1}}}", f'!{mid + 1} = !{{!"air.max_work_group_size", i32 {sp.max_wg_size}}}']
            mid += 2

        fp_attrs = '"approx-func-fp-math"="true" "frame-pointer"="all" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true"'
        footer = (
            f'\nattributes #0 = {{ convergent nounwind "min-legal-vector-width"="0" {fp_attrs} }}\n'
            'attributes #2 = { mustprogress nofree nosync readnone speculatable willreturn "deferred-static-alloca-size" }\n'
            "attributes #4 = { mustprogress nofree nosync nounwind readnone willreturn }\n"
            "attributes #6 = { argmemonly mustprogress nounwind willreturn }\n"
            f"attributes #7 = {{ convergent {fp_attrs} }}\n"
            "attributes #8 = { argmemonly mustprogress nofree nounwind willreturn }\n"
            "attributes #9 = { nounwind }\nattributes #10 = { argmemonly nounwind willreturn }\n"
            'attributes #11 = { nounwind readnone willreturn }\nattributes #12 = { convergent nobuiltin nounwind "no-builtins" }\n'
            f'attributes #15 = {{ convergent nounwind willreturn }}\nattributes #16 = {{ convergent nounwind "min-legal-vector-width"="2048" {fp_attrs} }}\n'
            "attributes #17 = { convergent nounwind readonly willreturn }\nattributes #18 = { convergent nounwind willreturn writeonly }\n\n"
            f"!llvm.module.flags = !{{!0, !1, !2, !3, !4, !5, !6, !7, !8}}\n!air.kernel = !{{{', '.join(k_meta_ids)}}}\n"
            "!air.compile_options = !{!18, !19, !20}\n!llvm.ident = !{!21}\n!air.version = !{!22}\n!air.language_version = !{!23}\n\n"
            f'!0 = !{{i32 2, !"SDK Version", [2 x i32] [i32 {sdk_maj}, i32 {sdk_min}]}}\n!1 = !{{i32 1, !"wchar_size", i32 4}}\n'
            '!2 = !{i32 7, !"frame-pointer", i32 2}\n!3 = !{i32 7, !"air.max_device_buffers", i32 31}\n!4 = !{i32 7, !"air.max_constant_buffers", i32 31}\n'
            '!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}\n!6 = !{i32 7, !"air.max_textures", i32 128}\n'
            '!7 = !{i32 7, !"air.max_read_write_textures", i32 8}\n!8 = !{i32 7, !"air.max_samplers", i32 16}\n!10 = !{}\n'
            '!18 = !{!"air.compile.denorms_disable"}\n!19 = !{!"air.compile.fast_math_enable"}\n!20 = !{!"air.compile.framebuffer_fetch_enable"}\n'
            f'!21 = !{{!"mesh-direct-air-emitter 2.0 ({c.key})"}}\n!22 = !{{i32 {air_maj}, i32 {air_min}, i32 {air_pat}}}\n'
            f'!23 = !{{!"Metal", i32 {mtl_maj}, i32 {mtl_min}, i32 {mtl_pat}}}\n'
            '!99 = distinct !{!99, !100, !101}\n!100 = !{!"llvm.loop.mustprogress"}\n!101 = !{!"llvm.loop.unroll.full"}\n'
            + "\n".join(k_meta_defs) + "\n"
        )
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
