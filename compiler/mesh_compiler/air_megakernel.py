# SPDX-License-Identifier: Apache-2.0
"""Single-Dispatch Compositional Persistent Apple AIR Mega-Kernel Compiler.

Zero op- or codec-specific IR duplication: lifts the exact AIR functions emitted by
``emit_nax_composed_gemm`` and ``tile_air_lowering`` into ``internal alwaysinline``
helpers with hoisted dynamic allocas and aliased TG-SRAM, composed inside one
cooperative persistent grid loop with grid barriers and SLC input/output rings.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any

from .air_emitter import (
    AirKernelSpec,
    AirModuleBuilder,
    _format_air_sig,
    compile_air_metallib,
)
from .algebra import ContractOp, PointwiseOp, RowFoldOp
from .fabric_flow_ir import PersistentKernelPlan
from .hardware_model import AirCapability, NodeArch, air_capability_for_node
from .tile_monoid_ir import LoweringISA, TileMonoidProgram, resolve_canonical_epilogue

MEGA_CTRL_BYTES = 16384
MEGA_RING_SLOTS = 64
MEGA_IDLE_SPINS = 200_000
MEGA_BARRIER_MAX_SPINS = 12_000_000
MEGA_CTRL_HB_IDX = 384
MEGA_CTRL_ABORT_IDX = 416
PTR_TAB_SLOT_BASE = 1000
_MAX_METAL_DEVICE_BUFS = 28

_ELEM_BYTES: dict[str, int] = {
    "i8": 1, "i16": 2, "half": 2, "bfloat": 2, "i32": 4, "float": 4, "i64": 8, "double": 8,
}
_TG_GLOBAL_RE = re.compile(
    r"^@([A-Za-z0-9_.$]+)\s*=\s*internal\s+(?:unnamed_addr\s+)?addrspace\(3\)\s+global\s+\[(\d+)\s+x\s+([a-z0-9]+)\]\s+undef,\s*align\s+(\d+)\s*$",
    re.MULTILINE,
)
_INTERNAL_GLOBAL_RE = re.compile(r"^@([A-Za-z0-9_.$]+)\s*=\s*internal\b", re.MULTILINE)
_INTERNAL_FN_RE = re.compile(r"^define\s+internal\s+[^@\n]*@([A-Za-z0-9_.$]+)\(", re.MULTILINE)
_DEF_RE = re.compile(
    r"^define\s+void\s+@([A-Za-z0-9_.$]+)\((.+)\)\s*local_unnamed_addr\s*#0\s*\{",
    re.MULTILINE,
)
_SZ_CALL_RE = re.compile(r"^\s*(%[A-Za-z0-9_.]+)\s*=\s*tail\s+call\s+i64\s+(@[A-Za-z0-9_.$]+)\(\)\s*#9\s*$", re.MULTILINE)
_DYN_ALLOCA_RE = re.compile(r"^\s*(%[A-Za-z0-9_.]+)\s*=\s*alloca\s+i8,\s*i64\s+(%[A-Za-z0-9_.]+),\s*align\s+(\d+)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class MegakernelArtifact:
    kernel_name: str
    metallib_bytes: bytes
    grid_tgs: int
    threads_per_tg: int
    num_ops: int
    arg_kind_names: tuple[tuple[str, str], ...]
    l2_mirror_edges: tuple[tuple[str, int], ...]
    in_slot_offsets: tuple[tuple[str, int, int], ...]
    in_slot_stride: int
    out_slot_offsets: tuple[tuple[str, int, int], ...]
    out_slot_stride: int
    bound_bufs: tuple[tuple[int, Any, int], ...] = ()
    const_slab_bytes: bytes = b""
    const_slab_slot: int = -1
    has_gen_slot_bufs: bool = False


def _align16(n: int) -> int:
    return (int(n) + 15) & ~15


def _op_is_megakernel_lowerable(op: Any, edges: Mapping[str, Any]) -> bool:
    del edges
    isa = getattr(op, "lowering_isa", None)
    if isa not in (LoweringISA.APPLE_NAX, LoweringISA.APPLE_SIMT):
        return False
    prog: TileMonoidProgram | None = getattr(op, "tile_program", None)
    if prog is not None:
        return True
    return bool(str(getattr(op, "op_kind", "")).strip())


def is_megakernel_eligible(
    live_ops: Sequence[Any],
    edges: Mapping[str, Any],
    node: NodeArch,
    *,
    input_names: Sequence[str] = (),
    output_names: Sequence[str] = (),
    writeback_pairs: Sequence[tuple[str, str, int]] = (),
) -> bool:
    del input_names, output_names, writeback_pairs
    if not live_ops or not (node.supports_isa("apple_nax") and node.supports_isa("apple_simt")):
        return False
    for op in live_ops:
        if not _op_is_megakernel_lowerable(op, edges):
            return False
    return True


def _emit_grid_barrier(
    tag: str,
    sense_in: str,
    sense_out: str,
    n_tgs: int,
    *,
    sys_flush: bool = False,
    cross_die: bool = False,
    reset_ptrs: Sequence[str] = (),
    abort_lbl: str = "exit_abort",
) -> str:
    """Cooperative grid barrier with bounded spin limit, heartbeat, cross-die SLC coherence, and TG-uniform abort escape."""
    sc = 3 if (cross_die or sys_flush) else 2
    pre_sys = "  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n" if (sys_flush or cross_die) else ""
    post_sys = "  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n" if cross_die else ""
    rst_ir = "".join(
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture {rp}, i32 0, i32 0, i32 {sc}, i1 true) #9\n"
        for rp in reset_ptrs
    )
    if n_tgs == 1:
        return f"{pre_sys}  call void @air.wg.barrier(i32 3, i32 1) #15\n{rst_ir}{post_sys}  {sense_out} = add i32 {sense_in}, 0\n"
    abort_chk = (
        f"  %{tag}_abj = load i32, i32 addrspace(3)* %p_smabort, align 4\n"
        f"  %{tag}_ab_ex = icmp ne i32 %{tag}_abj, 0\n"
        f"  br i1 %{tag}_ab_ex, label %{abort_lbl}, label %{tag}_cont\n"
        f"{tag}_cont:\n"
        if abort_lbl else ""
    )
    return (
        f"{pre_sys}"
        f"  call void @air.wg.barrier(i32 1, i32 1) #15\n"
        f"  %{tag}_ns = xor i32 {sense_in}, 1\n"
        f"  %{tag}_t0 = icmp eq i32 %tid, 0\n"
        f"  br i1 %{tag}_t0, label %{tag}_lead, label %{tag}_join\n"
        f"{tag}_lead:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 {sc}) #9\n"
        f"  %{tag}_ab0 = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_abort, i32 0, i32 {sc}, i1 true) #9\n"
        f"  %{tag}_has_ab0 = icmp ne i32 %{tag}_ab0, 0\n"
        f"  br i1 %{tag}_has_ab0, label %{tag}_t0_ab, label %{tag}_arr\n"
        f"{tag}_arr:\n"
        f"  %{tag}_old = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture %p_bcnt, i32 1, i32 0, i32 {sc}, i1 true) #9\n"
        f"  %{tag}_last = icmp eq i32 %{tag}_old, {n_tgs - 1}\n"
        f"  br i1 %{tag}_last, label %{tag}_rel, label %{tag}_wait\n"
        f"{tag}_rel:\n"
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_bcnt, i32 0, i32 0, i32 {sc}, i1 true) #9\n"
        f"{rst_ir}"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 {sc}) #9\n"
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_bsense, i32 %{tag}_ns, i32 0, i32 {sc}, i1 true) #9\n"
        f"  store i32 0, i32 addrspace(3)* %p_smabort, align 4\n"
        f"  br label %{tag}_join\n"
        f"{tag}_wait:\n"
        f"  %{tag}_sp = phi i32 [ 0, %{tag}_arr ], [ %{tag}_spn, %{tag}_wlim ]\n"
        f"  %{tag}_sv = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_bsense, i32 0, i32 {sc}, i1 true) #9\n"
        f"  %{tag}_ok = icmp eq i32 %{tag}_sv, %{tag}_ns\n"
        f"  br i1 %{tag}_ok, label %{tag}_waited, label %{tag}_wchk\n"
        f"{tag}_wchk:\n"
        f"  %{tag}_ab = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_abort, i32 0, i32 {sc}, i1 true) #9\n"
        f"  %{tag}_has_ab = icmp ne i32 %{tag}_ab, 0\n"
        f"  br i1 %{tag}_has_ab, label %{tag}_t0_ab, label %{tag}_wnxt\n"
        f"{tag}_wnxt:\n"
        f"  %{tag}_spn = add nuw i32 %{tag}_sp, 1\n"
        f"  %{tag}_hbm = and i32 %{tag}_spn, 4095\n"
        f"  %{tag}_dohb = icmp eq i32 %{tag}_hbm, 0\n"
        f"  br i1 %{tag}_dohb, label %{tag}_hb, label %{tag}_wlim\n"
        f"{tag}_hb:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %{tag}_spn, i32 addrspace(1)* noundef align 4 %p_hb) #9\n"
        f"  %{tag}_abs = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %p_abort) #9\n"
        f"  %{tag}_gv = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %p_go) #9\n"
        f"  %{tag}_stop_g = icmp eq i32 %{tag}_gv, -1\n"
        f"  %{tag}_stop_a = icmp ne i32 %{tag}_abs, 0\n"
        f"  %{tag}_stop = or i1 %{tag}_stop_g, %{tag}_stop_a\n"
        f"  br i1 %{tag}_stop, label %{tag}_setab, label %{tag}_wlim\n"
        f"{tag}_wlim:\n"
        f"  %{tag}_to = icmp uge i32 %{tag}_spn, {MEGA_BARRIER_MAX_SPINS}\n"
        f"  br i1 %{tag}_to, label %{tag}_setab, label %{tag}_wait\n"
        f"{tag}_setab:\n"
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_abort, i32 1, i32 0, i32 {sc}, i1 true) #9\n"
        f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 1, i32 addrspace(1)* noundef align 4 %p_abort) #9\n"
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_bsense, i32 %{tag}_ns, i32 0, i32 {sc}, i1 true) #9\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  br label %{tag}_t0_ab\n"
        f"{tag}_t0_ab:\n"
        f"  store i32 1, i32 addrspace(3)* %p_smabort, align 4\n"
        f"  br label %{tag}_join\n"
        f"{tag}_waited:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 {sc}) #9\n"
        f"  %{tag}_abw = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_abort, i32 0, i32 {sc}, i1 true) #9\n"
        f"  store i32 %{tag}_abw, i32 addrspace(3)* %p_smabort, align 4\n"
        f"  br label %{tag}_join\n"
        f"{tag}_join:\n"
        f"  call void @air.wg.barrier(i32 3, i32 1) #15\n"
        f"{post_sys}"
        f"  {sense_out} = add i32 %{tag}_ns, 0\n"
        f"{abort_chk}"
    )


def _emit_bulk_copy_ir(
    tag: str, src_i8: str, dst_i8: str, nbytes: int, total_threads: int,
    *, src_slc: bool, dst_slc: bool, prev_lbl: str,
) -> tuple[str, str]:
    n64, rem_b = nbytes // 8, nbytes % 8
    n16 = rem_b // 2
    lines: list[str] = [f"  br label %{tag}_pre\n{tag}_pre:\n"]
    cur_prev = f"{tag}_pre"
    if n64 > 0:
        lines.append(
            f"  %{tag}_s64 = bitcast i8 addrspace(1)* {src_i8} to i64 addrspace(1)*\n"
            f"  %{tag}_d64 = bitcast i8 addrspace(1)* {dst_i8} to i64 addrspace(1)*\n"
            f"  br label %{tag}_h64\n{tag}_h64:\n"
            f"  %{tag}_i = phi i32 [ %gid, %{cur_prev} ], [ %{tag}_in, %{tag}_b64 ]\n"
            f"  %{tag}_ok = icmp ult i32 %{tag}_i, {n64}\n"
            f"  br i1 %{tag}_ok, label %{tag}_b64, label %{tag}_e64\n{tag}_b64:\n"
            f"  %{tag}_i64 = zext i32 %{tag}_i to i64\n"
            f"  %{tag}_sp = getelementptr inbounds i64, i64 addrspace(1)* %{tag}_s64, i64 %{tag}_i64\n"
            + (
                f"  %{tag}_v = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %{tag}_sp) #9\n"
                if src_slc else
                f"  %{tag}_v = load i64, i64 addrspace(1)* %{tag}_sp, align 8\n"
            )
            + f"  %{tag}_dp = getelementptr inbounds i64, i64 addrspace(1)* %{tag}_d64, i64 %{tag}_i64\n"
            + (
                f"  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %{tag}_v, i64 addrspace(1)* noundef align 8 %{tag}_dp) #9\n"
                if dst_slc else
                f"  store i64 %{tag}_v, i64 addrspace(1)* %{tag}_dp, align 8\n"
            )
            + f"  %{tag}_in = add nuw i32 %{tag}_i, {total_threads}\n  br label %{tag}_h64\n{tag}_e64:\n"
        )
        cur_prev = f"{tag}_e64"
    if n16 > 0:
        b_off = n64 * 8
        lines.append(
            f"  %{tag}_st = getelementptr inbounds i8, i8 addrspace(1)* {src_i8}, i64 {b_off}\n"
            f"  %{tag}_dt = getelementptr inbounds i8, i8 addrspace(1)* {dst_i8}, i64 {b_off}\n"
            f"  %{tag}_s16 = bitcast i8 addrspace(1)* %{tag}_st to i16 addrspace(1)*\n"
            f"  %{tag}_d16 = bitcast i8 addrspace(1)* %{tag}_dt to i16 addrspace(1)*\n"
            f"  br label %{tag}_h16\n{tag}_h16:\n"
            f"  %{tag}_j = phi i32 [ %gid, %{cur_prev} ], [ %{tag}_jn, %{tag}_b16 ]\n"
            f"  %{tag}_jok = icmp ult i32 %{tag}_j, {n16}\n"
            f"  br i1 %{tag}_jok, label %{tag}_b16, label %{tag}_e16\n{tag}_b16:\n"
            f"  %{tag}_j64 = zext i32 %{tag}_j to i64\n"
            f"  %{tag}_sp16 = getelementptr inbounds i16, i16 addrspace(1)* %{tag}_s16, i64 %{tag}_j64\n"
            + (
                f"  %{tag}_v16 = call i16 @air.load.system_coherent.volatile.i16.p1i16(i16 addrspace(1)* noundef align 2 %{tag}_sp16) #9\n"
                if src_slc else
                f"  %{tag}_v16 = load i16, i16 addrspace(1)* %{tag}_sp16, align 2\n"
            )
            + f"  %{tag}_dp16 = getelementptr inbounds i16, i16 addrspace(1)* %{tag}_d16, i64 %{tag}_j64\n"
            + (
                f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %{tag}_v16, i16 addrspace(1)* noundef align 2 %{tag}_dp16) #9\n"
                if dst_slc else
                f"  store i16 %{tag}_v16, i16 addrspace(1)* %{tag}_dp16, align 2\n"
            )
            + f"  %{tag}_jn = add nuw i32 %{tag}_j, {total_threads}\n  br label %{tag}_h16\n{tag}_e16:\n"
        )
        cur_prev = f"{tag}_e16"
    _ = prev_lbl
    return "".join(lines), cur_prev


@dataclass(frozen=True)
class _LiftedKernel:
    helper_name: str
    module_prefix: str
    body_ir: str
    buf_llvm_tys: tuple[str, ...]
    sys_kinds: tuple[tuple[str, str], ...]
    hoisted_allocas: tuple[tuple[str, int], ...]
    tg_arrays: tuple[tuple[str, int, str, int], ...]
    tg_frame_bytes: int
    has_barrier: bool


def _parse_llvm_param(p_str: str) -> tuple[str, str, bool]:
    s = p_str.strip()
    m_name = re.search(r"(%[A-Za-z0-9_.]+)\s*$", s)
    if not m_name:
        raise ValueError(f"Cannot parse LLVM parameter name from {s!r}")
    pname = m_name.group(1)
    if "addrspace(1)*" in s:
        m_ty = re.match(r"^(.+?addrspace\(1\)\*)", s)
        if not m_ty:
            raise ValueError(f"Cannot parse addrspace(1)* type from {s!r}")
        return m_ty.group(1).strip(), pname, True
    if "addrspace(2)*" in s:
        m_ty = re.match(r"^(.+?addrspace\(2\)\*)", s)
        if not m_ty:
            raise ValueError(f"Cannot parse addrspace(2)* type from {s!r}")
        return m_ty.group(1).strip().replace("addrspace(2)*", "addrspace(1)*"), pname, True
    m_st = re.match(r"^(<\d+\s+x\s+[a-z0-9]+>|[a-z0-9]+)(?=\s)", s)
    if not m_st:
        raise ValueError(f"Cannot parse scalar/vector LLVM type from {s!r}")
    return m_st.group(1).strip(), pname, False


def _infer_sys_kind(llvm_ty: str, pname: str, schema_sys: Sequence[str], sys_idx: int) -> str:
    if sys_idx < len(schema_sys):
        return schema_sys[sys_idx]
    nm = pname.lstrip("%")
    if llvm_ty == "<2 x i32>":
        return "group_u2"
    if llvm_ty == "<3 x i32>":
        return "group_u3"
    if nm == "lane":
        return "lane"
    if nm == "sg":
        return "sg"
    if nm == "gid":
        return "gid_u1"
    return "tid"


def _lift_kernel_ir(air_ir: str, arg_schema: Sequence[tuple[str, str, str]], helper_name: str) -> _LiftedKernel:
    m_def = _DEF_RE.search(air_ir)
    if not m_def:
        raise ValueError(f"Cannot locate AIR kernel definition in IR for {helper_name!r}")
    prefix = air_ir[: m_def.start()]
    params_raw = m_def.group(2)
    body_start = m_def.end()
    fn_tail = air_ir[body_start:]
    close_idx = fn_tail.rfind("}")
    if close_idx < 0:
        raise ValueError(f"Unterminated AIR kernel body for {helper_name!r}")
    fn_body = fn_tail[:close_idx]

    tg_arrays: list[tuple[str, int, str, int]] = []
    tg_off = 0

    def _strip_tg(m: re.Match[str]) -> str:
        nonlocal tg_off
        sym, cnt_s, ety, al_s = m.group(1), m.group(2), m.group(3), m.group(4)
        cnt, al = int(cnt_s), max(16, int(al_s))
        eb = _ELEM_BYTES.get(ety, 4)
        tg_off = (tg_off + al - 1) & ~(al - 1)
        tg_arrays.append((sym, cnt, ety, tg_off))
        tg_off += cnt * eb
        return ""

    clean_prefix = _TG_GLOBAL_RE.sub(_strip_tg, prefix)

    # Alpha-rename module-level internal globals/helpers per lifted kernel so
    # distinct kernels sharing a symbol prefix (e.g. different codecs with identical
    # tile/shape) never collide on @<kname>_dlo / @<kname>_szlo in the merged module.
    scoped_syms: list[tuple[str, str]] = []
    seen_scoped: set[str] = set()
    for pat, tag in ((_INTERNAL_GLOBAL_RE, "g"), (_INTERNAL_FN_RE, "f")):
        for m_sym in pat.finditer(clean_prefix):
            old_sym = m_sym.group(1)
            if old_sym not in seen_scoped:
                seen_scoped.add(old_sym)
                scoped_syms.append((old_sym, f"{helper_name}_{tag}{len(scoped_syms)}"))
    for old_sym, new_sym in scoped_syms:
        sym_pat = rf"(?<![A-Za-z0-9_.])@{re.escape(old_sym)}(?![A-Za-z0-9_.])"
        clean_prefix = re.sub(sym_pat, f"@{new_sym}", clean_prefix)
        fn_body = re.sub(sym_pat, f"@{new_sym}", fn_body)

    sz_var_to_fn: dict[str, str] = {}
    for m_sz in _SZ_CALL_RE.finditer(fn_body):
        sz_var_to_fn[m_sz.group(1)] = m_sz.group(2)

    hoisted_vars: list[tuple[str, str, int]] = []
    kept_lines: list[str] = []
    for line in fn_body.splitlines():
        m_da = _DYN_ALLOCA_RE.match(line)
        if m_da and m_da.group(2) in sz_var_to_fn:
            hoisted_vars.append((m_da.group(1), sz_var_to_fn[m_da.group(2)], int(m_da.group(3))))
            continue
        kept_lines.append(line)
    body_no_da = "\n".join(kept_lines) + "\n"
    final_lines: list[str] = []
    for line in body_no_da.splitlines():
        m_sz2 = _SZ_CALL_RE.match(line)
        if m_sz2:
            sv = m_sz2.group(1)
            if len(re.findall(rf"(?<![A-Za-z0-9_.]){re.escape(sv)}(?![A-Za-z0-9_.])", body_no_da)) <= 1:
                continue
        final_lines.append(line)
    body_clean = "\n".join(final_lines) + "\n"
    if "addrspace(2)*" in params_raw:
        body_clean = body_clean.replace("addrspace(2)*", "addrspace(1)*")

    schema_sys = [ak for ak, _, _ in arg_schema if ak not in ("buf_r", "buf_w", "buf_rw", "const_f32")]
    buf_tys: list[str] = []
    sys_kinds: list[tuple[str, str]] = []
    clean_params: list[str] = []
    sys_i = 0
    for p_str in params_raw.split(","):
        if not p_str.strip():
            continue
        lty, pname, is_buf = _parse_llvm_param(p_str)
        if is_buf:
            buf_tys.append(lty)
            clean_params.append(f"{lty} {pname}")
        else:
            sk = _infer_sys_kind(lty, pname, schema_sys, sys_i)
            sys_i += 1
            sys_kinds.append((sk, lty))
            clean_params.append(f"{lty} {pname}")
    for av, _sfn, _al in hoisted_vars:
        clean_params.append(f"i8* {av}")

    hdr = f"define internal void @{helper_name}({', '.join(clean_params)}) alwaysinline {{\n"
    return _LiftedKernel(
        helper_name=helper_name,
        module_prefix=clean_prefix,
        body_ir=hdr + body_clean + "}\n",
        buf_llvm_tys=tuple(buf_tys),
        sys_kinds=tuple(sys_kinds),
        hoisted_allocas=tuple((sfn, al) for _, sfn, al in hoisted_vars),
        tg_arrays=tuple(tg_arrays),
        tg_frame_bytes=_align16(tg_off),
        has_barrier=("@air.wg.barrier" in body_clean),
    )


_STORE_F32_G_RE = re.compile(
    r"^(\s*)store\s+float\s+(%[A-Za-z0-9_.]+|[-0-9.eE+]+|0x[0-9a-fA-F]+),\s*float\s+addrspace\(1\)\*\s+(%[A-Za-z0-9_.]+),\s*align\s+\d+\s*$",
    re.MULTILINE,
)
_STORE_I32_G_RE = re.compile(
    r"^(\s*)store\s+i32\s+(%[A-Za-z0-9_.]+|-?\d+),\s*i32\s+addrspace\(1\)\*\s+(%[A-Za-z0-9_.]+),\s*align\s+\d+\s*$",
    re.MULTILINE,
)


def _rewrite_cross_die_scalar_stores(body_ir: str, tag_pfx: str) -> str:
    """Rewrite 32-bit global scalar stores to masked SLC system-coherent stores to prevent cross-die L2 line false sharing."""
    ctr = [0]

    def _sub_f32(m: re.Match[str]) -> str:
        i = ctr[0]
        ctr[0] = i + 1
        ind, val, ptr = m.group(1), m.group(2), m.group(3)
        return (
            f"{ind}%__xd_v_{tag_pfx}_{i} = bitcast float {val} to i32\n"
            f"{ind}%__xd_p_{tag_pfx}_{i} = bitcast float addrspace(1)* {ptr} to i32 addrspace(1)*\n"
            f"{ind}call void @air.store.system_coherent.volatile.i32.p1i32(i32 %__xd_v_{tag_pfx}_{i}, i32 addrspace(1)* noundef align 4 %__xd_p_{tag_pfx}_{i}) #9"
        )

    def _sub_i32(m: re.Match[str]) -> str:
        ind, val, ptr = m.group(1), m.group(2), m.group(3)
        return f"{ind}call void @air.store.system_coherent.volatile.i32.p1i32(i32 {val}, i32 addrspace(1)* noundef align 4 {ptr}) #9"

    out = _STORE_F32_G_RE.sub(_sub_f32, body_ir)
    out = _STORE_I32_G_RE.sub(_sub_i32, out)
    return out


def _rewrite_tg_refs(body_ir: str, tg_arrays: Sequence[tuple[str, int, str, int]], tg_sym: str, max_sram: int) -> str:
    if not tg_arrays:
        return body_ir
    setup_lines: list[str] = []
    out = body_ir
    for ti, (sym, cnt, ety, off) in enumerate(tg_arrays):
        p_i8 = f"%__m_tgp_{ti}"
        p_arr = f"%__m_tga_{ti}"
        setup_lines.append(
            f"  {p_i8} = getelementptr inbounds [{max_sram} x i8], [{max_sram} x i8] addrspace(3)* {tg_sym}, i64 0, i64 {off}\n"
            f"  {p_arr} = bitcast i8 addrspace(3)* {p_i8} to [{cnt} x {ety}] addrspace(3)*\n"
        )
        out = re.sub(rf"(?<![A-Za-z0-9_.])@{re.escape(sym)}(?![A-Za-z0-9_.])", p_arr, out)
    entry_m = re.search(r"(^entry:\s*\n)", out, re.MULTILINE)
    if not entry_m:
        raise ValueError("Lifted AIR kernel missing entry: block")
    return out[: entry_m.end()] + "".join(setup_lines) + out[entry_m.end() :]


def compile_persistent_megakernel(
    dispatches: Sequence[Any],
    node: NodeArch,
    *,
    kernel_plan: PersistentKernelPlan,
    input_names: Sequence[str],
    output_names: Sequence[str],
    writeback_pairs: Sequence[tuple[str, str, int]],
    edge_bindings: Mapping[str, tuple[Any, int, int]],
    gen_slots: int = 1,
    kernel_name: str = "air_mesh_persistent_megakernel",
) -> MegakernelArtifact | None:
    """Compose already-lowered Apple AIR dispatches into ONE cooperative persistent megakernel.

    Supports single-die and multi-die (UltraFusion ``coherence_domains > 1``) GPUs, unbounded
    buffer counts via GPU device-pointer table (``%PTR_TAB``), inline ``const_f32`` slabs,
    indirect dispatch grids, sub-WG non-barrier helpers, and per-gen-slot collective dispatches.
    """
    if not dispatches:
        return None
    cap: AirCapability = air_capability_for_node(node)
    cross_die = int(node.die_fabric.coherence_domains) > 1
    bar_sc = 3 if cross_die else 2
    n_tgs = int(kernel_plan.grid_tgs)
    nsg = int(kernel_plan.num_subgroups)
    wg_size = int(kernel_plan.threads_per_tg)
    if n_tgs < 1 or nsg < 1 or (nsg & (nsg - 1)) != 0 or wg_size != nsg * 32:
        return None
    total_threads = n_tgs * wg_size
    cu = node.primary_cu
    eff_gen_slots = max(1, int(gen_slots))

    # 1. Lift each unique kernel AIR body via the single unified emitter's output
    lifted_by_key: dict[tuple[str, str], _LiftedKernel] = {}
    disp_lifted: list[_LiftedKernel] = []
    disp_is_sub_wg: list[bool] = []
    max_sram = 0
    for d in dispatches:
        air_ir = str(getattr(d, "air_ir", "") or "")
        kname = str(getattr(d, "kernel_name", "") or "")
        if not air_ir or not kname or getattr(d, "host_fn", None) is not None or getattr(d, "blit_step", None) is not None:
            return None
        lkey = (kname, air_ir)
        if lkey not in lifted_by_key:
            try:
                lk = _lift_kernel_ir(air_ir, getattr(d, "arg_schema", ()), f"__mfn_{len(lifted_by_key)}_{kname}")
            except ValueError:
                return None
            lifted_by_key[lkey] = lk
            max_sram = max(max_sram, lk.tg_frame_bytes)
        lk = lifted_by_key[lkey]
        op_wg = int(d.threadgroup[0]) * int(d.threadgroup[1]) * int(d.threadgroup[2])
        is_gid_elem = any(sk in ("gid_u1", "gid_u2") for sk, _ in lk.sys_kinds)
        sub_wg = False
        if (not is_gid_elem) and op_wg != wg_size:
            if op_wg < wg_size and not lk.has_barrier:
                sub_wg = True
            else:
                return None
        n_total_b = len(d.buffer_bindings) + len(getattr(d, "const_bindings", ()) or ())
        if n_total_b != len(lk.buf_llvm_tys):
            return None
        if any(sk not in ("tid", "lane", "sg", "group_u1", "group_u2", "group_u3", "gid_u1", "gid_u2") for sk, _ in lk.sys_kinds):
            return None
        disp_lifted.append(lk)
        disp_is_sub_wg.append(sub_wg)

    any_worksteal = any(
        n_tgs > 1
        and getattr(d, "indirect_buffer", None) is None
        and ("gid_u1" not in [sk for sk, _ in lk.sys_kinds])
        and ("gid_u2" not in [sk for sk, _ in lk.sys_kinds])
        and (max(1, int(d.grid[0])) * max(1, int(d.grid[1])) * max(1, int(d.grid[2])) > n_tgs)
        and (512 + 32 * di < 4096)
        for di, (d, lk) in enumerate(zip(dispatches, disp_lifted))
    )
    if max_sram + (8 if n_tgs == 1 else 0) + (16 if any_worksteal else 0) + 4 > int(cu.usable_sram_bytes):
        return None

    # 2. Deduplicate all bound MetalBuffers & const slabs into the unbounded GPU Device-Pointer Table (%PTR_TAB)
    buf_key_to_sym: dict[tuple[int, int], str] = {}
    buf_key_is_write: dict[tuple[int, int], bool] = {}
    buf_key_order: list[tuple[int, int]] = []
    buf_key_obj: dict[tuple[int, int], tuple[Any, int]] = {}

    def _reg_buf(buf: Any, off: int, is_write: bool) -> tuple[int, int]:
        key = (int(buf.handle), int(buf.base_offset) + int(off))
        if key not in buf_key_to_sym:
            buf_key_to_sym[key] = f"%B{len(buf_key_order)}"
            buf_key_order.append(key)
            buf_key_obj[key] = (buf, int(off))
            buf_key_is_write[key] = bool(is_write)
        elif is_write:
            buf_key_is_write[key] = True
        return key

    in_keys: dict[str, tuple[int, int]] = {}
    out_keys: dict[str, tuple[int, int]] = {}
    for nm in input_names:
        eb, eo, _nb = edge_bindings[nm]
        in_keys[nm] = _reg_buf(eb, eo, False)
    for nm in output_names:
        eb, eo, _nb = edge_bindings[nm]
        out_keys[nm] = _reg_buf(eb, eo, True)
    for s_nm, d_nm, sz in writeback_pairs:
        if sz > 0:
            sb, so, _ = edge_bindings[s_nm]
            db, do, _ = edge_bindings[d_nm]
            _reg_buf(sb, so, False)
            _reg_buf(db, do, True)

    const_chunks = bytearray()
    disp_arg_specs: list[list[tuple[str, Any]]] = []
    disp_read_keys: list[set[tuple[int, int]]] = []
    disp_write_keys: list[set[tuple[int, int]]] = []
    disp_ind_keys: list[tuple[int, int] | None] = []
    disp_needs_sys: list[bool] = []
    gen_slot_tables: list[tuple[tuple[Any, int], ...]] = []
    read_keys: set[tuple[int, int]] = {
        (int(edge_bindings[s][0].handle), int(edge_bindings[s][0].base_offset) + int(edge_bindings[s][1]))
        for s, _d, sz in writeback_pairs if sz > 0
    }
    for d, lk in zip(dispatches, disp_lifted):
        schema_bufs = [ak for ak, _, _ in getattr(d, "arg_schema", ()) if ak in ("buf_r", "buf_w", "buf_rw", "const_f32")]
        gen_b = getattr(d, "gen_buffer_bindings", ()) or ()
        has_gb = bool(gen_b) and len(gen_b) >= eff_gen_slots
        d_specs: list[tuple[str, Any]] = []
        dr_keys: set[tuple[int, int]] = set()
        dw_keys: set[tuple[int, int]] = set()

        # Merge buffer_bindings and const_bindings sorted by Metal buffer slot index
        merged: list[tuple[int, str, Any]] = []
        for idx_b, (sl, mbuf, moff) in enumerate(d.buffer_bindings):
            merged.append((int(sl), "buf", (idx_b, mbuf, moff)))
        for sl_c, raw_c in (getattr(d, "const_bindings", ()) or ()):
            merged.append((int(sl_c), "const", bytes(raw_c)))
        merged.sort(key=lambda item: item[0])

        is_coll = has_gb or bool(getattr(d, "self_sync_prev", False)) or any(
            tok in str(getattr(d, "kernel_name", "")).lower() for tok in ("mesh0", "direct_ring", "await", "publish", "trailer")
        )
        for bi, (sl, kind_m, payload) in enumerate(merged):
            ak_b = schema_bufs[bi] if bi < len(schema_bufs) else ("buf_w" if bi == len(merged) - 1 else "buf_r")
            if kind_m == "const":
                pad = (_align16(len(const_chunks)) - len(const_chunks))
                if pad:
                    const_chunks.extend(b"\x00" * pad)
                c_off = len(const_chunks)
                const_chunks.extend(payload if payload else b"\x00" * 16)
                d_specs.append(("const", c_off))
            else:
                idx_b, mbuf, moff = payload
                is_w = ak_b != "buf_r"
                # Check if this slot varies across gen_slots (e.g. per-gen-slot collective ring/cfg buffers)
                gen_entries: list[tuple[Any, int]] | None = None
                if has_gb:
                    g_list: list[tuple[Any, int]] = []
                    g_keys: set[tuple[int, int]] = set()
                    for g in range(eff_gen_slots):
                        match_g = next(((gb, go) for gsl, gb, go in gen_b[g] if int(gsl) == sl), (mbuf, moff))
                        g_list.append((match_g[0], int(match_g[1])))
                        gk = (int(match_g[0].handle), int(match_g[0].base_offset) + int(match_g[1]))
                        g_keys.add(gk)
                        if ak_b != "buf_w":
                            dr_keys.add(gk)
                        if is_w:
                            dw_keys.add(gk)
                        else:
                            read_keys.add(gk)
                    if len(g_keys) > 1:
                        gen_entries = g_list
                if gen_entries is not None:
                    gt_id = len(gen_slot_tables)
                    gen_slot_tables.append(tuple(gen_entries))
                    d_specs.append(("gen_buf", gt_id))
                else:
                    k = _reg_buf(mbuf, moff, is_w)
                    d_specs.append(("buf", k))
                    if ak_b != "buf_w":
                        dr_keys.add(k)
                    if is_w:
                        dw_keys.add(k)
                    else:
                        read_keys.add(k)
        ind_b = getattr(d, "indirect_buffer", None)
        if ind_b is not None:
            ik = _reg_buf(ind_b, int(getattr(d, "indirect_offset_bytes", 0) or 0), False)
            dr_keys.add(ik)
            read_keys.add(ik)
            disp_ind_keys.append(ik)
        else:
            disp_ind_keys.append(None)
        disp_arg_specs.append(d_specs)
        disp_read_keys.append(dr_keys)
        disp_write_keys.append(dw_keys)
        disp_needs_sys.append(is_coll)

    in_mirrors: list[tuple[str, int]] = []
    key_to_mirror: dict[tuple[int, int], str] = {}
    for nm in input_names:
        k = in_keys[nm]
        nb = int(edge_bindings[nm][2])
        if (k in read_keys or nm in out_keys) and nb > 0:
            sym = f"%L2IN{len(in_mirrors)}"
            in_mirrors.append((nm, max(16, nb)))
            key_to_mirror[k] = sym

    # Top-level Metal slots: ALWAYS <= 4 (0=CTRL, 1=PTR_TAB, 2=RING_IN?, 3=RING_OUT?)
    arg_kind_names: list[tuple[str, str]] = [("ctrl", "CTRL"), ("ptr_tab", "PTR_TAB")]
    dyn_args: list[tuple[str, str, str]] = [("buf_rw", "i32", "CTRL"), ("buf_r", "i64", "PTR_TAB")]
    if input_names:
        arg_kind_names.append(("ring_in", "RING_IN"))
        dyn_args.append(("buf_r", "u8", "RING_IN"))
    if output_names:
        arg_kind_names.append(("ring_out", "RING_OUT"))
        dyn_args.append(("buf_rw", "u8", "RING_OUT"))
    dyn_args.extend([("tid", "", "tid"), ("group_u2", "", "group")])

    # Assign unbounded GPU pointer-table indices (encoded as slot = PTR_TAB_SLOT_BASE + tidx)
    bound_bufs: list[tuple[int, Any, int]] = []
    pt_loads: list[tuple[str, int]] = []
    pt_next = 0
    for ki, key in enumerate(buf_key_order):
        tidx = pt_next
        pt_next += 1
        mbuf, moff = buf_key_obj[key]
        bound_bufs.append((PTR_TAB_SLOT_BASE + tidx, mbuf, moff))
        pt_loads.append((f"%B{ki}", tidx))
    l2_mirror_slots: list[tuple[int, str]] = []
    for mi, (nm, _nb) in enumerate(in_mirrors):
        tidx = pt_next
        pt_next += 1
        arg_kind_names.append((f"l2_mirror:{PTR_TAB_SLOT_BASE + tidx}", nm))
        l2_mirror_slots.append((PTR_TAB_SLOT_BASE + tidx, nm))
        pt_loads.append((f"%L2IN{mi}", tidx))
    const_slab_slot = -1
    if const_chunks:
        tidx = pt_next
        pt_next += 1
        const_slab_slot = PTR_TAB_SLOT_BASE + tidx
        pt_loads.append(("%CONST_SLAB", tidx))
    gen_slot_base_tidx: list[int] = []
    for g_entries in gen_slot_tables:
        base_t = pt_next
        gen_slot_base_tidx.append(base_t)
        for g_i, (gb, go) in enumerate(g_entries):
            bound_bufs.append((PTR_TAB_SLOT_BASE + base_t + g_i, gb, go))
        pt_next += len(g_entries)

    # 3. Ring slot layouts
    in_slot_offsets: list[tuple[str, int, int]] = []
    cur_off = 0
    for nm in input_names:
        nb = int(edge_bindings[nm][2])
        in_slot_offsets.append((nm, cur_off, nb))
        cur_off += _align16(max(16, nb))
    in_slot_stride = max(16, cur_off)

    out_slot_offsets: list[tuple[str, int, int]] = []
    out_off_map: dict[str, tuple[int, int]] = {}
    cur_off = 0
    for nm in output_names:
        nb = int(edge_bindings[nm][2])
        out_slot_offsets.append((nm, cur_off, nb))
        out_off_map[nm] = (cur_off, nb)
        cur_off += _align16(max(16, nb))
    out_slot_stride = max(16, cur_off)

    # 4. Module-level decls: aliased TG-SRAM + deduplicated lifted helpers
    tg_sym = f"@{kernel_name}_tg"
    top_decls: list[str] = [
        f"@{kernel_name}_abort_sm = internal addrspace(3) global [1 x i32] undef, align 4",
    ]
    if n_tgs == 1:
        top_decls.append(f"@{kernel_name}_sm_cmd = internal addrspace(3) global [2 x i32] undef, align 4")
    if any_worksteal:
        top_decls.append(f"@{kernel_name}_wtile = internal addrspace(3) global [1 x i32] undef, align 4")
    if max_sram > 0:
        top_decls.append(f"{tg_sym} = internal addrspace(3) global [{max_sram} x i8] undef, align 16")
    for lidx, lk in enumerate(lifted_by_key.values()):
        mpfx = lk.module_prefix
        bir = _rewrite_tg_refs(lk.body_ir, lk.tg_arrays, tg_sym, max_sram)
        if cross_die:
            bir = _rewrite_cross_die_scalar_stores(bir, f"k{lidx}")
        if mpfx.strip():
            for gm in re.finditer(r"(?m)^(@[A-Za-z0-9_.$]+)\s*=", mpfx):
                gsym = gm.group(1)
                if not gsym.startswith("@llvm."):
                    new_g = f"{gsym}_lk{lidx}"
                    pat = re.compile(re.escape(gsym) + r"(?![A-Za-z0-9_.$])")
                    mpfx = pat.sub(new_g, mpfx)
                    bir = pat.sub(new_g, bir)
            top_decls.append(mpfx)
        top_decls.append(bir)

    # 5. Hoist dynamic allocas ONCE into megakernel entry: (reused across all ops & steps)
    max_ha_counts: dict[tuple[str, int], int] = {}
    for lk in lifted_by_key.values():
        cnts: dict[tuple[str, int], int] = {}
        for sfn, al in lk.hoisted_allocas:
            cnts[(sfn, al)] = cnts.get((sfn, al), 0) + 1
        for k_ha, c_ha in cnts.items():
            max_ha_counts[k_ha] = max(max_ha_counts.get(k_ha, 0), c_ha)

    entry_ir: list[str] = [
        f"  %p_smabort = getelementptr inbounds [1 x i32], [1 x i32] addrspace(3)* @{kernel_name}_abort_sm, i64 0, i64 0\n",
    ]
    if n_tgs == 1:
        entry_ir.append(
            f"  %p_smcmd = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* @{kernel_name}_sm_cmd, i64 0, i64 0\n"
            f"  %p_smslot = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* @{kernel_name}_sm_cmd, i64 0, i64 1\n"
        )
    if any_worksteal:
        entry_ir.append(
            f"  %p_wtile = getelementptr inbounds [1 x i32], [1 x i32] addrspace(3)* @{kernel_name}_wtile, i64 0, i64 0\n"
        )
    sz_fn_var: dict[str, str] = {}
    ha_pool: dict[tuple[str, int], list[str]] = {}
    for sfn_i, (sfn, al) in enumerate(sorted(max_ha_counts)):
        if sfn not in sz_fn_var:
            sv = f"%__msz_{len(sz_fn_var)}"
            sz_fn_var[sfn] = sv
            entry_ir.append(f"  {sv} = tail call i64 {sfn}() #9\n")
        sv = sz_fn_var[sfn]
        ha_pool[(sfn, al)] = []
        for idx_a in range(max_ha_counts[(sfn, al)]):
            av = f"%__mha_{sfn_i}_{idx_a}"
            ha_pool[(sfn, al)].append(av)
            entry_ir.append(f"  {av} = alloca i8, i64 {sv}, align {al}\n")

    for psym, tidx in pt_loads:
        entry_ir.append(
            f"  %ptp_{tidx} = getelementptr inbounds i64, i64 addrspace(1)* %PTR_TAB, i64 {tidx}\n"
            f"  %ptv_{tidx} = load i64, i64 addrspace(1)* %ptp_{tidx}, align 8\n"
            f"  {psym} = inttoptr i64 %ptv_{tidx} to i8 addrspace(1)*\n"
        )

    entry_ir.append(
        f"  %tg_id = extractelement <2 x i32> %group, i64 0\n"
        f"  %gid_b = mul nuw i32 %tg_id, {wg_size}\n"
        f"  %gid = add nuw i32 %gid_b, %tid\n"
        f"  %lane = and i32 %tid, 31\n"
        f"  %sg = lshr i32 %tid, 5\n"
        f"  %p_go = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 0\n"
        f"  %p_done = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 32\n"
        f"  %p_bcnt = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 64\n"
        f"  %p_bsense = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 96\n"
        f"  %p_cmd = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 128\n"
        f"  %p_aslot = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 160\n"
        f"  %p_cbdone = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 192\n"
        f"  %p_cbep = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 224\n"
        f"  %p_hb = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 {MEGA_CTRL_HB_IDX}\n"
        f"  %p_abort = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 {MEGA_CTRL_ABORT_IDX}\n"
        f"  %is_ltg = icmp eq i32 %tg_id, 0\n  %is_t0 = icmp eq i32 %tid, 0\n  %is_g0 = and i1 %is_ltg, %is_t0\n"
        f"  br i1 %is_t0, label %entry_achk, label %entry_ajoin\n"
        f"entry_achk:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  %entry_av = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %p_abort) #9\n"
        f"  store i32 %entry_av, i32 addrspace(3)* %p_smabort, align 4\n"
        f"  br label %entry_ajoin\n"
        f"entry_ajoin:\n"
        f"  call void @air.wg.barrier(i32 3, i32 1) #15\n"
        f"  %entry_sma = load i32, i32 addrspace(3)* %p_smabort, align 4\n"
        f"  %entry_bad = icmp ne i32 %entry_sma, 0\n"
        f"  br i1 %entry_bad, label %exit_abort, label %step_hdr\n"
    )

    # 6. Phase 1: SLC input ingest -> L2 mirror
    ingest_parts: list[str] = []
    cur_sense = "%sense_w"
    cur_prev = "step_work"
    if in_mirrors:
        for ii, (nm, roff, nb) in enumerate(in_slot_offsets):
            k_in = in_keys[nm]
            if k_in not in key_to_mirror or nb <= 0:
                continue
            dsym = buf_key_to_sym[k_in]
            msym = key_to_mirror[k_in]
            ingest_parts.append(
                f"  %in_rbase_{ii} = mul i64 %slot64, {in_slot_stride}\n"
                f"  %in_roff_{ii} = add i64 %in_rbase_{ii}, {roff}\n"
                f"  %in_r_{ii} = getelementptr inbounds i8, i8 addrspace(1)* %RING_IN, i64 %in_roff_{ii}\n"
                f"  %in_src_{ii} = select i1 %is_direct, i8 addrspace(1)* {dsym}, i8 addrspace(1)* %in_r_{ii}\n"
            )
            cpy_ir, cur_prev = _emit_bulk_copy_ir(f"ing_{ii}", f"%in_src_{ii}", msym, nb, total_threads, src_slc=True, dst_slc=cross_die, prev_lbl=cur_prev)
            ingest_parts.append(cpy_ir)
        ingest_parts.append(_emit_grid_barrier("bar_ing", cur_sense, "%sense_ing", n_tgs, cross_die=cross_die))
        cur_sense = "%sense_ing"

    # 7. Phase 2: Call each lifted dispatch helper inside a persistent grid/thread loop
    op_irs: list[str] = []
    written_since_bar: set[tuple[int, int]] = set()
    pending_wctrs: list[str] = []
    for di, (d, lk, d_specs, dr_keys, dw_keys, ind_k, is_sub_wg, need_sys) in enumerate(
        zip(dispatches, disp_lifted, disp_arg_specs, disp_read_keys, disp_write_keys, disp_ind_keys, disp_is_sub_wg, disp_needs_sys)
    ):
        pre_bar_ir = ""
        if (written_since_bar and (written_since_bar & (dr_keys | dw_keys))) or (need_sys and (written_since_bar or pending_wctrs)):
            pre_sense = f"%sense_pre_{di}"
            pre_bar_ir = _emit_grid_barrier(f"bar_pre_{di}", cur_sense, pre_sense, n_tgs, sys_flush=need_sys, cross_die=cross_die, reset_ptrs=pending_wctrs)
            cur_sense = pre_sense
            written_since_bar.clear()
            pending_wctrs.clear()
        cast_lines: list[str] = []
        buf_call_args: list[str] = []
        for bi, ((kind_a, val_a), lty) in enumerate(zip(d_specs, lk.buf_llvm_tys)):
            if kind_a == "const":
                raw_sym = f"%d{di}_cb{bi}"
                cast_lines.append(f"  {raw_sym} = getelementptr inbounds i8, i8 addrspace(1)* %CONST_SLAB, i64 {int(val_a)}\n")
            elif kind_a == "gen_buf":
                base_t = gen_slot_base_tidx[int(val_a)]
                raw_sym = f"%d{di}_gb{bi}"
                cast_lines.append(
                    f"  %d{di}_gi{bi} = add nuw i64 {base_t}, %slot64\n"
                    f"  %d{di}_gp{bi} = getelementptr inbounds i64, i64 addrspace(1)* %PTR_TAB, i64 %d{di}_gi{bi}\n"
                    f"  %d{di}_gv{bi} = load i64, i64 addrspace(1)* %d{di}_gp{bi}, align 8\n"
                    f"  {raw_sym} = inttoptr i64 %d{di}_gv{bi} to i8 addrspace(1)*\n"
                )
            else:
                raw_sym = key_to_mirror.get(val_a, buf_key_to_sym[val_a])
            if lty == "i8 addrspace(1)*":
                buf_call_args.append(f"i8 addrspace(1)* {raw_sym}")
            else:
                csym = f"%d{di}_b{bi}"
                cast_lines.append(f"  {csym} = bitcast i8 addrspace(1)* {raw_sym} to {lty}\n")
                buf_call_args.append(f"{lty} {csym}")

        ha_used: dict[tuple[str, int], int] = {}
        ha_call_args: list[str] = []
        for sfn, al in lk.hoisted_allocas:
            idx_u = ha_used.get((sfn, al), 0)
            ha_used[(sfn, al)] = idx_u + 1
            ha_call_args.append(f"i8* {ha_pool[(sfn, al)][idx_u]}")

        gx, gy, gz = max(1, int(d.grid[0])), max(1, int(d.grid[1])), max(1, int(d.grid[2]))
        op_wg = max(1, int(d.threadgroup[0]) * int(d.threadgroup[1]) * int(d.threadgroup[2]))
        sys_names = [sk for sk, _ in lk.sys_kinds]

        if "gid_u1" in sys_names:
            tot_g = gx * op_wg
            call_args = list(buf_call_args)
            for sk, lty in lk.sys_kinds:
                call_args.append(f"{lty} %d{di}_i" if sk == "gid_u1" else f"{lty} %{sk}")
            call_args.extend(ha_call_args)
            loop_ir = (
                f"  br label %d{di}_hdr\nd{di}_hdr:\n"
                f"  %d{di}_i = phi i32 [ %gid, %op_{di}_go ], [ %d{di}_in, %d{di}_body ]\n"
                f"  %d{di}_ok = icmp ult i32 %d{di}_i, {tot_g}\n"
                f"  br i1 %d{di}_ok, label %d{di}_body, label %d{di}_done\nd{di}_body:\n"
                f"  call void @{lk.helper_name}({', '.join(call_args)})\n"
                f"  %d{di}_in = add nuw i32 %d{di}_i, {total_threads}\n  br label %d{di}_hdr\n"
            )
        elif "gid_u2" in sys_names:
            tot_x = gx * max(1, int(d.threadgroup[0]))
            tot_y = gy * max(1, int(d.threadgroup[1]))
            tot_g = tot_x * tot_y
            call_args = list(buf_call_args)
            for sk, lty in lk.sys_kinds:
                call_args.append(f"{lty} %d{di}_g2" if sk == "gid_u2" else f"{lty} %{sk}")
            call_args.extend(ha_call_args)
            loop_ir = (
                f"  br label %d{di}_hdr\nd{di}_hdr:\n"
                f"  %d{di}_i = phi i32 [ %gid, %op_{di}_go ], [ %d{di}_in, %d{di}_body ]\n"
                f"  %d{di}_ok = icmp ult i32 %d{di}_i, {tot_g}\n"
                f"  br i1 %d{di}_ok, label %d{di}_body, label %d{di}_done\nd{di}_body:\n"
                f"  %d{di}_gx = urem i32 %d{di}_i, {tot_x}\n  %d{di}_gy = udiv i32 %d{di}_i, {tot_x}\n"
                f"  %d{di}_g2a = insertelement <2 x i32> undef, i32 %d{di}_gx, i64 0\n"
                f"  %d{di}_g2 = insertelement <2 x i32> %d{di}_g2a, i32 %d{di}_gy, i64 1\n"
                f"  call void @{lk.helper_name}({', '.join(call_args)})\n"
                f"  %d{di}_in = add nuw i32 %d{di}_i, {total_threads}\n  br label %d{di}_hdr\n"
            )
        else:
            if ind_k is not None:
                isym = buf_key_to_sym[ind_k]
                cast_lines.append(
                    f"  %d{di}_ip = bitcast i8 addrspace(1)* {isym} to i32 addrspace(1)*\n"
                    f"  %d{di}_igx_p = getelementptr inbounds i32, i32 addrspace(1)* %d{di}_ip, i64 0\n"
                    f"  %d{di}_igy_p = getelementptr inbounds i32, i32 addrspace(1)* %d{di}_ip, i64 1\n"
                    f"  %d{di}_igz_p = getelementptr inbounds i32, i32 addrspace(1)* %d{di}_ip, i64 2\n"
                    f"  %d{di}_igx_r = load i32, i32 addrspace(1)* %d{di}_igx_p, align 4\n"
                    f"  %d{di}_igy_r = load i32, i32 addrspace(1)* %d{di}_igy_p, align 4\n"
                    f"  %d{di}_igz_r = load i32, i32 addrspace(1)* %d{di}_igz_p, align 4\n"
                    f"  %d{di}_igx_ok = icmp ugt i32 %d{di}_igx_r, 0\n"
                    f"  %d{di}_igx = select i1 %d{di}_igx_ok, i32 %d{di}_igx_r, i32 1\n"
                    f"  %d{di}_igxy = mul nuw i32 %d{di}_igx_r, %d{di}_igy_r\n"
                    f"  %d{di}_igxy_ok = icmp ugt i32 %d{di}_igxy, 0\n"
                    f"  %d{di}_igxy_s = select i1 %d{di}_igxy_ok, i32 %d{di}_igxy, i32 1\n"
                    f"  %d{di}_nt = mul nuw i32 %d{di}_igxy, %d{di}_igz_r\n"
                )
                n_tiles_val = f"%d{di}_nt"
            else:
                n_tiles = gx * gy * gz
                n_tiles_val = str(n_tiles)
            decomp_lines: list[str] = []
            call_args = list(buf_call_args)
            for sk, lty in lk.sys_kinds:
                if sk == "group_u1":
                    call_args.append(f"i32 %d{di}_t")
                elif sk == "group_u2":
                    if ind_k is not None:
                        decomp_lines.append(
                            f"  %d{di}_gx = urem i32 %d{di}_t, %d{di}_igx\n  %d{di}_gy = udiv i32 %d{di}_t, %d{di}_igx\n"
                            f"  %d{di}_g2a = insertelement <2 x i32> undef, i32 %d{di}_gx, i64 0\n"
                            f"  %d{di}_g2 = insertelement <2 x i32> %d{di}_g2a, i32 %d{di}_gy, i64 1\n"
                        )
                    elif gy == 1:
                        decomp_lines.append(
                            f"  %d{di}_g2a = insertelement <2 x i32> undef, i32 %d{di}_t, i64 0\n"
                            f"  %d{di}_g2 = insertelement <2 x i32> %d{di}_g2a, i32 0, i64 1\n"
                        )
                    elif gx == 1:
                        decomp_lines.append(
                            f"  %d{di}_g2a = insertelement <2 x i32> undef, i32 0, i64 0\n"
                            f"  %d{di}_g2 = insertelement <2 x i32> %d{di}_g2a, i32 %d{di}_t, i64 1\n"
                        )
                    else:
                        decomp_lines.append(
                            f"  %d{di}_gx = urem i32 %d{di}_t, {gx}\n  %d{di}_gy = udiv i32 %d{di}_t, {gx}\n"
                            f"  %d{di}_g2a = insertelement <2 x i32> undef, i32 %d{di}_gx, i64 0\n"
                            f"  %d{di}_g2 = insertelement <2 x i32> %d{di}_g2a, i32 %d{di}_gy, i64 1\n"
                        )
                    call_args.append(f"<2 x i32> %d{di}_g2")
                elif sk == "group_u3":
                    if ind_k is not None:
                        decomp_lines.append(
                            f"  %d{di}_gz = udiv i32 %d{di}_t, %d{di}_igxy_s\n  %d{di}_rem = urem i32 %d{di}_t, %d{di}_igxy_s\n"
                            f"  %d{di}_gx = urem i32 %d{di}_rem, %d{di}_igx\n  %d{di}_gy = udiv i32 %d{di}_rem, %d{di}_igx\n"
                            f"  %d{di}_g3a = insertelement <3 x i32> undef, i32 %d{di}_gx, i64 0\n"
                            f"  %d{di}_g3b = insertelement <3 x i32> %d{di}_g3a, i32 %d{di}_gy, i64 1\n"
                            f"  %d{di}_g3 = insertelement <3 x i32> %d{di}_g3b, i32 %d{di}_gz, i64 2\n"
                        )
                    else:
                        gxy = gx * gy
                        decomp_lines.append(
                            f"  %d{di}_gz = udiv i32 %d{di}_t, {gxy}\n  %d{di}_rem = urem i32 %d{di}_t, {gxy}\n"
                            f"  %d{di}_gx = urem i32 %d{di}_rem, {gx}\n  %d{di}_gy = udiv i32 %d{di}_rem, {gx}\n"
                            f"  %d{di}_g3a = insertelement <3 x i32> undef, i32 %d{di}_gx, i64 0\n"
                            f"  %d{di}_g3b = insertelement <3 x i32> %d{di}_g3a, i32 %d{di}_gy, i64 1\n"
                            f"  %d{di}_g3 = insertelement <3 x i32> %d{di}_g3b, i32 %d{di}_gz, i64 2\n"
                        )
                    call_args.append(f"<3 x i32> %d{di}_g3")
                else:
                    call_args.append(f"{lty} %{sk}")
            call_args.extend(ha_call_args)
            call_stmt = f"  call void @{lk.helper_name}({', '.join(call_args)})\n"
            if is_sub_wg:
                call_block = (
                    f"{''.join(decomp_lines)}"
                    f"  %d{di}_swg = icmp ult i32 %tid, {op_wg}\n"
                    f"  br i1 %d{di}_swg, label %d{di}_swg_go, label %d{di}_latch\n"
                    f"d{di}_swg_go:\n"
                    f"{call_stmt}"
                    f"  br label %d{di}_latch\nd{di}_latch:\n"
                )
            else:
                call_block = f"{''.join(decomp_lines)}{call_stmt}  br label %d{di}_latch\nd{di}_latch:\n"
            use_ws = (ind_k is None) and (n_tgs > 1) and ((gx * gy * gz) > n_tgs) and (512 + 32 * di < 4096)
            if use_ws:
                wptr = f"%p_wctr_{di}"
                entry_ir.insert(-1, f"  {wptr} = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 {512 + 32 * di}\n")
                pending_wctrs.append(wptr)
                loop_ir = (
                    f"  br label %d{di}_hdr\nd{di}_hdr:\n"
                    f"  br i1 %is_t0, label %d{di}_steal, label %d{di}_bcast\nd{di}_steal:\n"
                    f"  %d{di}_st = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture {wptr}, i32 1, i32 0, i32 {bar_sc}, i1 true) #9\n"
                    f"  store i32 %d{di}_st, i32 addrspace(3)* %p_wtile, align 4\n"
                    f"  br label %d{di}_bcast\nd{di}_bcast:\n"
                    f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                    f"  %d{di}_t = load i32, i32 addrspace(3)* %p_wtile, align 4\n"
                    f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                    f"  %d{di}_ok = icmp ult i32 %d{di}_t, {n_tiles_val}\n"
                    f"  br i1 %d{di}_ok, label %d{di}_body, label %d{di}_done\nd{di}_body:\n"
                    f"{call_block}"
                    f"  br label %d{di}_hdr\n"
                )
            else:
                loop_ir = (
                    f"  br label %d{di}_hdr\nd{di}_hdr:\n"
                    f"  %d{di}_t = phi i32 [ %tg_id, %op_{di}_go ], [ %d{di}_tn, %d{di}_latch ]\n"
                    f"  %d{di}_ok = icmp ult i32 %d{di}_t, {n_tiles_val}\n"
                    f"  br i1 %d{di}_ok, label %d{di}_body, label %d{di}_done\nd{di}_body:\n"
                    f"{call_block}"
                    f"  %d{di}_tn = add nuw i32 %d{di}_t, {n_tgs}\n  br label %d{di}_hdr\n"
                )
        written_since_bar.update(dw_keys)
        post_bar_ir = ""
        if (di == len(dispatches) - 1 and (written_since_bar or pending_wctrs)) or need_sys:
            nxt_sense = f"%sense_op_{di}"
            post_bar_ir = _emit_grid_barrier(f"bar_op_{di}", cur_sense, nxt_sense, n_tgs, sys_flush=need_sys, cross_die=cross_die, reset_ptrs=pending_wctrs)
            cur_sense = nxt_sense
            written_since_bar.clear()
            pending_wctrs.clear()
        op_irs.append(f"op_{di}:\n{pre_bar_ir}  br label %op_{di}_go\nop_{di}_go:\n{''.join(cast_lines)}{loop_ir}d{di}_done:\n{post_bar_ir}  br label %op_{di + 1}\n")

    # 8. Phase 3: State writebacks & SLC output publish
    phase3_parts: list[str] = []
    p3_prev = f"op_{len(dispatches)}"
    for wi, (s_nm, d_nm, sz) in enumerate(writeback_pairs):
        if sz <= 0 or s_nm == d_nm:
            continue
        sk = (int(edge_bindings[s_nm][0].handle), int(edge_bindings[s_nm][0].base_offset) + int(edge_bindings[s_nm][1]))
        dk = (int(edge_bindings[d_nm][0].handle), int(edge_bindings[d_nm][0].base_offset) + int(edge_bindings[d_nm][1]))
        cpy_ir, p3_prev = _emit_bulk_copy_ir(
            f"wb_{wi}", key_to_mirror.get(sk, buf_key_to_sym[sk]), key_to_mirror.get(dk, buf_key_to_sym[dk]),
            sz, total_threads, src_slc=False, dst_slc=False, prev_lbl=p3_prev,
        )
        phase3_parts.append(cpy_ir)
    for oi, o_nm in enumerate(output_names):
        o_roff, nb = out_off_map[o_nm]
        if nb <= 0:
            continue
        ok = out_keys[o_nm]
        ssym = key_to_mirror.get(ok, buf_key_to_sym[ok])
        dsym = buf_key_to_sym[ok]
        phase3_parts.append(
            f"  %pub_rb_{oi} = mul i64 %slot64, {out_slot_stride}\n"
            f"  %pub_ro_{oi} = add i64 %pub_rb_{oi}, {o_roff}\n"
            f"  %pub_dr_{oi} = getelementptr inbounds i8, i8 addrspace(1)* %RING_OUT, i64 %pub_ro_{oi}\n"
            f"  %pub_dst_{oi} = select i1 %is_direct, i8 addrspace(1)* {dsym}, i8 addrspace(1)* %pub_dr_{oi}\n"
        )
        cpy_ir, p3_prev = _emit_bulk_copy_ir(f"pub_{oi}", ssym, f"%pub_dst_{oi}", nb, total_threads, src_slc=False, dst_slc=True, prev_lbl=p3_prev)
        phase3_parts.append(cpy_ir)
    if phase3_parts:
        phase3_parts.append(_emit_grid_barrier("bar_post", cur_sense, "%sense_post", n_tgs, sys_flush=True, cross_die=cross_die))
        cur_sense = "%sense_post"

    cmd_st_1 = (
        "  store i32 1, i32 addrspace(3)* %p_smcmd, align 4\n  store i32 %r_slot, i32 addrspace(3)* %p_smslot, align 4\n"
        if n_tgs == 1 else
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_aslot, i32 %r_slot, i32 0, i32 {bar_sc}, i1 true) #9\n"
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_cmd, i32 1, i32 0, i32 {bar_sc}, i1 true) #9\n"
    )
    cmd_st_0 = (
        "  store i32 0, i32 addrspace(3)* %p_smcmd, align 4\n"
        if n_tgs == 1 else
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_cmd, i32 0, i32 0, i32 {bar_sc}, i1 true) #9\n"
    )
    cmd_ld = (
        "  %cmd_v = load i32, i32 addrspace(3)* %p_smcmd, align 4\n  %slot_v = load i32, i32 addrspace(3)* %p_smslot, align 4\n"
        if n_tgs == 1 else
        f"  %cmd_v = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_cmd, i32 0, i32 {bar_sc}, i1 true) #9\n"
        f"  %slot_v = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_aslot, i32 0, i32 {bar_sc}, i1 true) #9\n"
    )

    ir_body = (
        "\n" + "\n".join(top_decls) + "\n"
        f"define void @{kernel_name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\nentry:\n"
        + "".join(entry_ir)
        + f"step_hdr:\n"
        f"  %seq = phi i32 [ 1, %entry_ajoin ], [ %seq_n, %step_latch ]\n"
        f"  %sense = phi i32 [ 0, %entry_ajoin ], [ {cur_sense}, %step_latch ]\n"
        f"  br i1 %is_g0, label %poll_hdr, label %wake_bar\n"
        f"poll_hdr:\n"
        f"  %spin = phi i32 [ 0, %step_hdr ], [ %spin_n, %poll_lim ]\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  %gv = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %p_go) #9\n"
        f"  %is_stop = icmp eq i32 %gv, -1\n"
        f"  br i1 %is_stop, label %poll_exit, label %poll_chk\n"
        f"poll_chk:\n"
        f"  %go_ok = icmp uge i32 %gv, %seq\n"
        f"  br i1 %go_ok, label %poll_go, label %poll_cont\n"
        f"poll_cont:\n"
        f"  %spin_n = add nuw i32 %spin, 1\n"
        f"  %phbm = and i32 %spin_n, 4095\n"
        f"  %pdohb = icmp eq i32 %phbm, 0\n"
        f"  br i1 %pdohb, label %poll_hb, label %poll_lim\n"
        f"poll_hb:\n"
        f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %spin_n, i32 addrspace(1)* noundef align 4 %p_hb) #9\n"
        f"  br label %poll_lim\n"
        f"poll_lim:\n"
        f"  %to = icmp uge i32 %spin_n, {MEGA_IDLE_SPINS}\n"
        f"  br i1 %to, label %poll_exit, label %poll_hdr\n"
        f"poll_go:\n"
        f"  %seq_m = and i32 %seq, {MEGA_RING_SLOTS - 1}\n"
        f"  %seq_m64 = zext i32 %seq_m to i64\n"
        f"  %r_idx = add nuw i64 %seq_m64, 256\n"
        f"  %p_rslot = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 %r_idx\n"
        f"  %r_slot = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %p_rslot) #9\n"
        f"{cmd_st_1}  br label %wake_bar\n"
        f"poll_exit:\n"
        f"{cmd_st_0}  br label %wake_bar\n"
        f"wake_bar:\n"
        f"{_emit_grid_barrier('bar_wake', '%sense', '%sense_w', n_tgs, cross_die=cross_die)}"
        f"{cmd_ld}"
        f"  %run_step = icmp ne i32 %cmd_v, 0\n"
        f"  br i1 %run_step, label %step_work, label %exit_pre\n"
        f"step_work:\n"
        f"  %is_direct = icmp slt i32 %slot_v, 0\n"
        f"  %slot_cl = select i1 %is_direct, i32 0, i32 %slot_v\n"
        f"  %slot64 = zext i32 %slot_cl to i64\n"
        + "".join(ingest_parts)
        + "  br label %op_0\n"
        + "".join(op_irs)
        + f"op_{len(dispatches)}:\n"
        + "".join(phase3_parts)
        + "  br i1 %is_g0, label %sig_done, label %step_latch\n"
        f"sig_done:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %seq, i32 addrspace(1)* noundef align 4 %p_done) #9\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  br label %step_latch\n"
        f"step_latch:\n"
        f"  %seq_n = add nuw i32 %seq, 1\n"
        f"  br label %step_hdr\n"
        f"exit_pre:\n"
        f"{_emit_grid_barrier('bar_exit', '%sense_w', '%sense_ex', n_tgs, cross_die=cross_die, abort_lbl='')}"
        f"  br i1 %is_g0, label %exit_sig, label %exit_ret\n"
        f"exit_sig:\n"
        f"  br i1 %is_g0, label %exit_sig_do, label %exit_ret\n"
        f"exit_abort:\n"
        f"  br i1 %is_t0, label %exit_abort_do, label %exit_ret\n"
        f"exit_abort_do:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 1, i32 addrspace(1)* noundef align 4 %p_abort) #9\n"
        f"  br label %exit_sig_do\n"
        f"exit_sig_do:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  %ep_v = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %p_cbep) #9\n"
        f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %ep_v, i32 addrspace(1)* noundef align 4 %p_cbdone) #9\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  br label %exit_ret\n"
        f"exit_ret:\n"
        f"  ret void\n}}\n"
    )

    mb = AirModuleBuilder(cap, module_name=f"mesh_mega_{kernel_name}")
    mb._register(AirKernelSpec(kernel_name, "air_dyn", wg_size, dyn_args=tuple(dyn_args)), ir_body)
    mlib = compile_air_metallib(mb.build_ir(), cap)
    return MegakernelArtifact(
        kernel_name=kernel_name,
        metallib_bytes=mlib,
        grid_tgs=n_tgs,
        threads_per_tg=wg_size,
        num_ops=len(dispatches),
        arg_kind_names=tuple(arg_kind_names),
        l2_mirror_edges=tuple(in_mirrors),
        in_slot_offsets=tuple(in_slot_offsets),
        in_slot_stride=in_slot_stride,
        out_slot_offsets=tuple(out_slot_offsets),
        out_slot_stride=out_slot_stride,
        bound_bufs=tuple(bound_bufs),
        const_slab_bytes=bytes(const_chunks),
        const_slab_slot=const_slab_slot,
        has_gen_slot_bufs=bool(gen_slot_tables),
    )


__all__ = [
    "MEGA_CTRL_BYTES",
    "MEGA_IDLE_SPINS",
    "MEGA_RING_SLOTS",
    "MegakernelArtifact",
    "compile_persistent_megakernel",
    "is_megakernel_eligible",
]
