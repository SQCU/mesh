"""AIR lowering of a packed per-stratum bilinear contraction."""

from __future__ import annotations

from functools import cache
from math import prod
from typing import TYPE_CHECKING, Any

from .air_emitter import (
    _BK_FULL,
    _DESC_TY,
    _NAX_OP_RUN,
    AirKernelSpec,
    _ct_run,
    _ct_setup,
    _CtCfg,
    _emit_coord_ptrs,
    _emit_nax_epilogue_f32,
    _emit_strided_allocas,
    _emit_tensor_init_2d,
    _emit_tensor_meta_setup,
    _extract_air_layout_2d,
    _f32_llvm_hex,
    _format_air_sig,
    _log2_exact,
)
from .codec_algebra import INT8_SCALE_LAYOUTS, RadixSpec

if TYPE_CHECKING:
    from .air_emitter import AirModuleBuilder
    from .codec_micro_ir import CodecTransducerSpec
    from .tile_morphism_ir import CtaTraversalSpec


def _radix_places(rad: RadixSpec) -> list[tuple[int, int, int]]:
    return sorted(
        (rad.base_a**u * rad.base_w**v, u, v) for u in range(rad.row_pack) for v in range(rad.col_pack)
    )


def stratum_radix_window(rad: RadixSpec) -> int:
    """Largest declared window with unique signed coefficient recovery."""
    bound = rad.q_a_max * rad.q_w_max
    places = _radix_places(rad)
    if len({place for place, _, _ in places}) != len(places):
        raise ValueError("Packed bilinear coefficients share a place weight")
    limit = ((1 << (rad.acc_bits - 1)) - 1) // (bound * sum(p for p, _, _ in places))
    if rad.k_window:
        limit = min(limit, rad.k_window)
    lower = 0
    for place, _, _ in places:
        if lower:
            limit = min(limit, (place - 1) // (2 * bound * lower))
        lower += place
    if limit < 1:
        raise ValueError("Packed product has no carry-free reduction window")
    return limit


class _Body:
    def __init__(self):
        self.lines = []
        self.serial = 0
        self.block = "entry"

    def emit(self, ir):
        self.lines.append(ir)

    def value(self, ir):
        self.serial += 1
        v = f"%v{self.serial}"
        self.emit(f"  {v} = {ir}")
        return v

    def label(self, name):
        self.block = name
        self.emit(f"{name}:")

    def jump(self, name):
        self.emit(f"  br label %{name}")

    def loop(self, tag, start, limit, step, body):
        pred = self.block
        self.jump(tag)
        self.label(tag)
        i = self.value(f"phi i32 [ {start}, %{pred} ], [ %{tag}_next, %{tag}_latch ]")
        ok = self.value(f"icmp ult i32 {i}, {limit}")
        self.emit(f"  br i1 {ok}, label %{tag}_body, label %{tag}_end")
        self.label(f"{tag}_body")
        advance = body(i)
        self.jump(f"{tag}_latch")
        self.label(f"{tag}_latch")
        self.emit(f"  %{tag}_next = add nuw i32 {i}, {advance if step is None else step}")
        self.jump(tag)
        self.label(f"{tag}_end")

    def ptr(self, ty, space, base, index):
        return self.value(f"getelementptr inbounds {ty}, {ty} addrspace({space})* {base}, i32 {index}")

    def load(self, ty, space, ptr):
        return self.value(f"load {ty}, {ty} addrspace({space})* {ptr}")

    def barrier(self):
        self.emit("  call void @air.wg.barrier(i32 2, i32 1) #15")


def _crt_fraction(b, vals, moduli):
    """Return the exact centered Garner integer divided by the modulus product."""
    product = 1
    x = "0"
    for val, modulus in zip(vals, moduli):
        residue = b.value(f"srem i32 {val}, {modulus}")
        prev = b.value(f"urem i32 {x}, {modulus}")
        delta = b.value(f"sub i32 {residue}, {prev}")
        delta = b.value(f"add i32 {delta}, {2 * modulus}")
        digit = b.value(f"mul nuw i32 {delta}, {pow(product, -1, modulus)}")
        digit = b.value(f"urem i32 {digit}, {modulus}")
        scaled = b.value(f"mul nuw i32 {digit}, {product}")
        x = b.value(f"add nuw i32 {x}, {scaled}")
        product *= modulus
    high = b.value(f"icmp ugt i32 {x}, {product // 2}")
    minus = b.value(f"sub i32 {x}, {product}")
    centered = b.value(f"select i1 {high}, i32 {minus}, i32 {x}")
    dot = b.value(f"sitofp i32 {centered} to float")
    return b.value(f"fmul float {dot}, {_f32_llvm_hex(1 / product)}")


def _radix_digits(b, remainder, rad):
    digits = {}
    for place, u, v in reversed(_radix_places(rad)):
        if place == 1:
            digits[u, v] = remainder
            continue
        quotient = b.value(f"sdiv i32 {remainder}, {place}")
        rem = b.value(f"srem i32 {remainder}, {place}")
        up = b.value(f"icmp sgt i32 {rem}, {place // 2}")
        down = b.value(f"icmp slt i32 {rem}, {-(place // 2)}")
        inc = b.value(f"zext i1 {up} to i32")
        dec = b.value(f"sext i1 {down} to i32")
        adjustment = b.value(f"add i32 {inc}, {dec}")
        digits[u, v] = b.value(f"add i32 {quotient}, {adjustment}")
        adjust_place = b.value(f"mul i32 {adjustment}, {place}")
        remainder = b.value(f"sub i32 {rem}, {adjust_place}")
    return digits


@cache
def reconstruction_op_counts(radix: RadixSpec | None, moduli: tuple[int, ...]) -> tuple[int, int]:
    body = _Body()
    if radix is not None:
        _radix_digits(body, "%dot", radix)
    elif moduli:
        _crt_fraction(body, tuple(f"%r{i}" for i in range(len(moduli))), moduli)
    float_ops = sum(line.partition(" = ")[2].startswith(("fmul ", "sitofp ")) for line in body.lines)
    return len(body.lines) - float_ops, float_ops


def stratum_accumulator_layout(ts: CodecTransducerSpec) -> tuple[str, tuple[bool, ...]]:
    owners = []
    folds = {"bf16": 0, "i8": 0}
    for product in ts.products:
        ast, wst = ts.strata[product.a_stratum], ts.strata[product.w_stratum]
        rad = product.radix_spec
        owner = "bf16" if ast.stratum_kind == "bf16" else "i8"
        if rad and (rad.row_pack, rad.col_pack) != (1, 1):
            owner = None
        owners.append(owner)
        if owner is not None:
            block = ast.scale_block_k or wst.scale_block_k or ast.k_len
            window = min(block, stratum_radix_window(rad)) if rad else block
            blocks, tail = divmod(ast.k_len, block)
            folds[owner] += blocks * ((block + window - 1) // window) + (tail + window - 1) // window
    # Minimize full-tile redistributions across all contraction windows.
    accumulator = max(folds, key=folds.get)
    return accumulator, tuple(owner != accumulator for owner in owners)


def stratum_scale_workspace(ts, exchanges, bm, bn, sram_bytes):
    batches = []
    words = 0
    for product, exchange in zip(ts.products, exchanges):
        a, w = ts.strata[product.a_stratum], ts.strata[product.w_stratum]
        exchange_words = bm * bn if exchange else 0
        planes = (0 if a.stratum_kind == "bf16" else 3 if a.ozaki_spec and a.ozaki_spec.unsigned_intra_block
                  else 2 if product.radix_spec and product.radix_spec.unsigned_intra_block
                  and product.a_stratum == product.w_stratum else 1)
        block = a.scale_block_k or w.scale_block_k or a.k_len
        blocks = (a.k_len + block - 1) // block
        scale_words = planes * (bm + bn)
        available = (sram_bytes // 4 - exchange_words) if sram_bytes is not None else scale_words
        batch = min(blocks, max(1, available // scale_words)) if scale_words else 1
        batches.append(batch)
        words = max(words, exchange_words + scale_words * batch)
    return tuple(batches), words


def emit_stratum_gemm(
    builder: AirModuleBuilder,
    name: str,
    ts: CodecTransducerSpec,
    m: int | None,
    n: int,
    bm: int,
    bn: int,
    nsg: int,
    epilogue: Any,
    sram_bytes: int | None,
    simd_width: int | None,
    accum_out: bool = False,
    scale_const: float | None = None,
    layout_o: Any = None,
    coherent_out: bool = False,
    coherent_out_volatile: bool = True,
    cta_traversal: CtaTraversalSpec | None = None,
    output_float: bool = False,
) -> AirKernelSpec:
    if m is None or not ts.products:
        raise ValueError("Per-stratum contraction requires solved extents and bilinear products")
    if simd_width is None or simd_width <= 0:
        raise ValueError("Per-stratum contraction requires the target SIMD width")
    kinds = {st.stratum_kind for st in ts.strata}
    if unsupported := kinds - {"bf16", "direct_i8", "mr", "ozaki"}:
        raise ValueError(f"No packed NAX operands for strata {sorted(unsupported)}")
    b = _Body()
    wg = simd_width * nsg
    dc, tc = builder.cap.dtype_codes, builder.cap.tensor_dtype_codes
    args = {}
    defs = []
    allocas = []

    def stream(key, ty):
        if key in args and args[key] != ty:
            raise ValueError(f"Incompatible packed stream {key}")
        args[key] = ty
        return "%" + key

    def scratch(key, count):
        sym = f"@{name}_{key}"
        defs.append(f"{sym} = internal addrspace(3) global [{count} x float] undef, align 16")
        return (
            f"getelementptr inbounds ([{count} x float], [{count} x float] addrspace(3)* {sym}, i32 0, i32 0)"
        )

    owner, exchanges = stratum_accumulator_layout(ts)
    acc_ct = _CtCfg(bm, bn, _BK_FULL, dc[owner], dc[owner], dc["f32" if owner == "bf16" else "i32"],
                    mode=int(owner == "bf16"))
    batches, words = stratum_scale_workspace(ts, exchanges, bm, bn, sram_bytes)
    if sram_bytes is not None and 4 * words > sram_bytes:
        raise ValueError("Per-stratum accumulator and scales exceed solved threadgroup memory")
    workspace = scratch("workspace", words) if words else None
    b.emit("  %tsz = call i64 @mesh_tensor_size() #11")
    for tag in ("A", "B"):
        b.emit(f"  %t{tag}_raw = alloca i8, i64 %tsz, align 8")
        b.emit(_emit_strided_allocas(tag))
        b.emit(_emit_tensor_meta_setup(tag, None, None))
    b.emit("  %coord = alloca [2 x i32], align 4")
    b.emit(_emit_coord_ptrs())
    b.emit("  %sgsz = call i32 @air.get_simdgroup_size.i32() #11")
    b.emit(f"  %nt = mul nuw i32 %sgsz, {nsg}")
    axes = {}
    gx, gy = (b.value(f"extractelement <2 x i32> %group, i32 {axis}") for axis in range(2))
    gm, gn = (m + bm - 1) // bm, (n + bn - 1) // bn
    if cta_traversal is not None and (cta_traversal.m_tiles, cta_traversal.n_tiles) == (gm, gn):
        pos = b.value(f"mul nuw i32 {gy}, {gm}")
        pos = b.value(f"add nuw i32 {pos}, {gx}")
        b.emit(cta_traversal.emit_air_invert_sigma(pos, tm_out="%gx", tn_out="%gy", pfx="stratum_sw"))
        gx, gy = "%gx", "%gy"
    for g, side, tile, dim in ((gx, "a", bm, m), (gy, "w", bn, n)):
        origin = b.value(f"mul nuw i32 {g}, {tile}")
        ext = tile
        if dim % tile:
            rem = b.value(f"sub nuw i32 {dim}, {origin}")
            short = b.value(f"icmp ult i32 {rem}, {tile}")
            ext = b.value(f"select i1 {short}, i32 {rem}, i32 {tile}")
        axes[side] = (origin, ext, tile, dim)

    acc_desc = f"@{name}_acc_desc"
    acc_size = f"@{name}_acc_size"
    defs.extend((acc_ct.desc_const(acc_desc), acc_ct.sz_fn(acc_size, _log2_exact(nsg))))
    allocas.extend(
        (
            f"  %acc_desc = alloca {_DESC_TY}, align 4",
            f"  %acc_size = call i64 {acc_size}() #11",
            "  %acc_raw = alloca i8, i64 %acc_size, align 4",
        )
    )
    b.emit(_ct_setup(acc_ct, "%acc_raw", "%acc_desc", acc_desc, "%nt", "%acc_base", "%acc_ne", "acc"))
    acc_count = b.value("zext i16 %acc_ne to i32")

    if owner == "i8":
        b.emit(f"  %acc_values = alloca float, i32 {acc_count}, align 4")

    def acc_ptr(tag, i16):
        if owner == "i8":
            idx = b.value(f"zext i16 {i16} to i32")
            return b.value(f"getelementptr inbounds float, float* %acc_values, i32 {idx}")
        ptr = f"%{tag}_acc_el"
        b.emit(acc_ct.ptr(ptr, "%acc_raw", i16))
        return b.value(f"bitcast i8* {ptr} to float*")

    def init_acc(i):
        ptr = acc_ptr("zero", b.value(f"trunc i32 {i} to i16"))
        b.emit(f"  store float 0.0, float* {ptr}, align 4")

    def visit_acc(tag, action):
        def element(i):
            i16 = b.value(f"trunc i32 {i} to i16")
            valid = f"%{tag}_valid"
            b.emit(acc_ct.valid(valid, "%acc_raw", i16, "%nt"))
            b.emit(f"  br i1 {valid}, label %{tag}_coord, label %{tag}_skip")
            b.label(tag + "_coord")
            b.emit(acc_ct.coord("%acc_raw", i16, "%coord_i8", dc["i32"], "%nt"))
            col = b.value("load i32, i32* %coord_0")
            row = b.value("load i32, i32* %coord_1")
            rm = b.value(f"icmp ult i32 {row}, {axes['a'][1]}")
            cn = b.value(f"icmp ult i32 {col}, {axes['w'][1]}")
            inside = b.value(f"and i1 {rm}, {cn}")
            b.emit(f"  br i1 {inside}, label %{tag}_inside, label %{tag}_skip")
            b.label(tag + "_inside")
            action(row, col, acc_ptr(tag, i16))
            b.jump(tag + "_skip")
            b.label(tag + "_skip")

        b.loop(tag + "_el", 0, acc_count, 1, element)

    b.loop("init", 0, acc_count, 1, init_acc)

    def emit_product(pi, product):
        ast, wst = ts.strata[product.a_stratum], ts.strata[product.w_stratum]
        rad = product.radix_spec
        oz = ast.ozaki_spec
        if oz and oz.active_phase_channels != 1:
            raise ValueError("Scalar-output stratum requires real Ozaki channels")
        k = ast.k_len
        if k != wst.k_len or ast.k_start != wst.k_start:
            raise ValueError("Bilinear operand supports differ")
        ra, rw = (rad.row_pack, rad.col_pack) if rad else (1, 1)
        if bm % ra or bn % rw:
            raise ValueError("Selected tile does not contain integral packed cells")
        atom = "bf16" if ast.stratum_kind == "bf16" else "i8"
        ty, result = ("bfloat", "float") if atom == "bf16" else ("i8", "i32")
        ct = _CtCfg(bm // ra, bn // rw, _BK_FULL, dc[atom], dc[atom], dc["f32" if atom == "bf16" else "i32"])
        tag = f"p{pi}"
        desc, raw, base = f"%{tag}_desc", f"%{tag}_raw", f"%{tag}_base"
        global_desc, szfn = f"@{name}_{tag}_desc", f"@{name}_{tag}_size"
        same_owner = not exchanges[pi]
        native_accumulate = atom == "bf16" and same_owner and not wst.gain_stream
        if native_accumulate:
            desc, raw, base = "%acc_desc", "%acc_raw", "%acc_base"
        else:
            defs.extend((ct.desc_const(global_desc), ct.sz_fn(szfn, _log2_exact(nsg))))
            allocas.append(f"  {desc} = alloca {_DESC_TY}, align 4")
            size = f"%{tag}_size"
            allocas.append(f"  {size} = call i64 {szfn}() #11")
            allocas.append(f"  {raw} = alloca i8, i64 {size}, align 4")
            b.emit(_ct_setup(ct, raw, desc, global_desc, "%nt", base, f"%{tag}_nel", tag))
        parts = {}
        cross = product.a_stratum != product.w_stratum
        block = ast.scale_block_k or wst.scale_block_k or k
        step = min(block, stratum_radix_window(rad)) if rad else block
        gain = b.load("float", 1, stream(wst.gain_stream, "float")) if wst.gain_stream else None
        blocks = (k + block - 1) // block
        planes = (
            3 if oz and oz.unsigned_intra_block else 2 if rad and rad.unsigned_intra_block and not cross else 1
        )
        batch = batches[pi]
        exchange = workspace if not same_owner else None
        if atom != "bf16":
            scale_base = bm * bn if exchange else 0
            scales = {side: b.ptr("float", 3, workspace, start)
                      for side, start in (("a", scale_base), ("w", scale_base + planes * bm * batch))}
        for side, st, pack, coarse in (("a", ast, ra, product.a_coarse), ("w", wst, rw, product.w_coarse)):
            prefix = side + "_" + st.stream_prefix.removeprefix("w_")
            if coarse:
                prefix += "coarse_"
            data = stream(prefix + "data", ty)
            scale = scale_ty = None
            if atom != "bf16":
                scale_ty = (
                    "half"
                    if st.scale_fmt is not None and INT8_SCALE_LAYOUTS[st.scale_fmt][1] == "f16" and not coarse
                    else "float"
                )
                scale = stream(prefix + ("scale" if st.scale_block_k and not oz else "rscale"), scale_ty)
            origin, ext, _, _ = axes[side]
            physical_origin = b.value(f"udiv i32 {origin}, {pack}")
            rounded = b.value(f"add nuw i32 {ext}, {pack - 1}")
            physical_ext = b.value(f"udiv i32 {rounded}, {pack}")
            parts[side] = (data, scale, scale_ty, physical_origin, physical_ext)

        moduli = oz.moduli if oz else (None,)
        if oz and prod(moduli) > (1 << 32):
            raise ValueError("Ozaki CRT reconstruction exceeds 32 bits")
        tiles = [(raw, base)]
        for mi in range(1, len(moduli)):
            craw = f"%{tag}_raw{mi}"
            allocas.append(f"  {craw} = alloca i8, i64 {size}, align 4")
            b.emit(ct.init(craw, "%nt"))
            cbase = f"%{tag}_base{mi}"
            b.emit(ct.ptr(cbase, craw, -1))
            tiles.append((craw, cbase))

        # The average is a candidate specialization. AIR supplies the actual
        # lane cardinality and validity, including padding and edge tiles.
        slots = bm * bn // wg if ct == acc_ct and owner == "i8" and bm * bn % wg == 0 else 0
        fixed_slots = []
        if slots:
            exact = b.value(f"icmp eq i16 %{tag}_nel, {slots}")
            acc_exact = b.value(f"icmp eq i16 %acc_ne, {slots}")
            exact = b.value(f"and i1 {exact}, {acc_exact}")
            allocas.append(f"  %{tag}_sums = alloca [{slots} x float], align 4")
            b.emit(f"  br i1 {exact}, label %{tag}_slot_init, label %{tag}_slot_ready")
            b.label(tag + "_slot_init")
            for i in range(slots):
                local = f"getelementptr inbounds [{slots} x float], [{slots} x float]* %{tag}_sums, i32 0, i32 {i}"
                dest = b.value(local)
                src = acc_ptr(tag + "_import", i)
                previous = b.value(f"load float, float* {src}, align 4")
                b.emit(f"  store float {previous}, float* {dest}, align 4")
            b.jump(tag + "_slot_ready")
            b.label(tag + "_slot_ready")
            for i in range(slots):
                # Keep invalid or absent slots out of both coordinate and
                # element-pointer queries.
                pre = b.block
                q = f"{tag}_slot{i}"
                b.emit(f"  br i1 {exact}, label %{q}_check, label %{q}_ready")
                b.label(q + "_check")
                b.emit(ct.valid(f"%{q}_valid", raw, i, "%nt"))
                b.emit(f"  br i1 %{q}_valid, label %{q}_coord, label %{q}_ready")
                b.label(q + "_coord")
                b.emit(ct.coord(raw, i, "%coord_i8", dc["i32"], "%nt"))
                col = b.value("load i32, i32* %coord_0")
                row = b.value("load i32, i32* %coord_1")
                linear = b.value(f"mul nuw i32 {row}, {bn}")
                linear = b.value(f"add nuw i32 {linear}, {col}")
                if m % bm or n % bn:
                    rm = b.value(f"icmp ult i32 {row}, {axes['a'][1]}")
                    cn = b.value(f"icmp ult i32 {col}, {axes['w'][1]}")
                    inside = b.value(f"and i1 {rm}, {cn}")
                    linear = b.value(f"select i1 {inside}, i32 {linear}, i32 -1")
                b.jump(q + "_ready")
                b.label(q + "_ready")
                pos = b.value(f"phi i32 [ -1, %{pre} ], [ -1, %{q}_check ], [ {linear}, %{q}_coord ]")
                fixed_slots.append(pos)

        def window(offset):
            remaining = b.value(f"sub nuw i32 {k}, {offset}")
            tail = b.value(f"icmp ult i32 {remaining}, {step}")
            width = b.value(f"select i1 {tail}, i32 {remaining}, i32 {step}")
            if step != block:
                within = b.value(f"urem i32 {offset}, {block}")
                until_boundary = b.value(f"sub nuw i32 {block}, {within}")
                cut = b.value(f"icmp ult i32 {until_boundary}, {width}")
                width = b.value(f"select i1 {cut}, i32 {until_boundary}, i32 {width}")
            if k % step == 0 and block % step == 0:
                width = step
            bi = b.value(f"udiv i32 {offset}, {block}")

            def preload_side(side):
                _, scale, sty, _, _ = parts[side]
                origin, ext, tile, dim = axes[side]

                def preload(i):
                    if oz:
                        local = b.value(f"urem i32 {i}, {ext}")
                        lane_block = b.value(f"udiv i32 {i}, {ext}")
                    else:
                        local = b.value(f"udiv i32 {i}, {preload_count}")
                        lane_block = b.value(f"urem i32 {i}, {preload_count}")
                    row = b.value(f"add nuw i32 {origin}, {local}")
                    read_block = b.value(f"add nuw i32 {bi}, {lane_block}")
                    for plane in range(planes):
                        if oz:
                            off = b.value(f"add nuw i32 {read_block}, {plane * blocks}")
                            idx = b.value(f"mul nuw i32 {off}, {dim}")
                            idx = b.value(f"add nuw i32 {idx}, {row}")
                        else:
                            idx = b.value(f"mul nuw i32 {row}, {blocks}")
                            idx = b.value(f"add nuw i32 {idx}, {read_block}")
                            idx = b.value(f"add nuw i32 {idx}, {plane * blocks * dim}")
                        value = b.load(sty, 1, b.ptr(sty, 1, scale, idx))
                        if sty == "half":
                            value = b.value(f"fpext half {value} to float")
                        slab = b.value(f"mul nuw i32 {lane_block}, {tile}")
                        pos = b.value(f"add nuw i32 {slab}, {local}")
                        pos = b.value(f"add nuw i32 {pos}, {plane * tile * batch}")
                        p = b.ptr("float", 3, scales[side], pos)
                        b.emit(f"  store float {value}, float addrspace(3)* {p}")

                count = b.value(f"mul nuw i32 {ext}, {preload_count}")
                b.loop(f"{tag}_{side}_sc", "%tid", count, wg, preload)

            if atom != "bf16":
                group_span = batch * block
                grouped = step < group_span
                if grouped:
                    within = b.value(f"urem i32 {offset}, {group_span}")
                    boundary = b.value(f"icmp eq i32 {within}, 0")
                    b.emit(f"  br i1 {boundary}, label %{tag}_sc_load, label %{tag}_sc_ready")
                    b.label(tag + "_sc_load")
                preload_count = batch
                if blocks % batch:
                    left = b.value(f"sub nuw i32 {blocks}, {bi}")
                    short = b.value(f"icmp ult i32 {left}, {batch}")
                    preload_count = b.value(f"select i1 {short}, i32 {left}, i32 {batch}")
                preload_side("a")
                preload_side("w")
                b.barrier()
                if grouped:
                    b.jump(tag + "_sc_ready")
                    b.label(tag + "_sc_ready")
                slab = b.value(f"urem i32 {bi}, {batch}")

            for mi, (craw, cbase) in enumerate(tiles):
                for side, tag_ab in (("a", "A"), ("w", "B")):
                    data, _, _, row0, extent = parts[side]
                    pack = ra if side == "a" else rw
                    dim = axes[side][3]
                    row64 = b.value(f"zext i32 {row0} to i64")
                    r = b.value(f"add nuw i64 {row64}, {mi * ((dim + pack - 1) // pack)}")
                    off = b.value(f"mul nuw i64 {r}, {k}")
                    offset64 = b.value(f"zext i32 {offset} to i64")
                    off = b.value(f"add nuw i64 {off}, {offset64}")
                    ptr = b.value(f"getelementptr inbounds {ty}, {ty} addrspace(1)* {data}, i64 {off}")
                    if ty != "i8":
                        ptr = b.value(f"bitcast {ty} addrspace(1)* {ptr} to i8 addrspace(1)*")
                    b.emit(_emit_tensor_init_2d(tag_ab, ptr, width, extent, 1, k, tc[atom]))
                if native_accumulate:
                    b.emit(
                        _ct_run(
                            _NAX_OP_RUN[(atom, atom)], "%acc_desc", "%tA_raw", "%tB_raw", "%acc_base", "%nt"
                        )
                    )
                    return width
                b.emit(_ct_run(_NAX_OP_RUN[(atom, atom)], desc, "%tA_raw", "%tB_raw", cbase, "%nt"))

            def fold(i, prefix, fixed_pos=None):
                if fixed_pos is None:
                    b.emit(ct.coord(raw, i, "%coord_i8", dc["i32"], "%nt"))
                    col = b.value("load i32, i32* %coord_0")
                    row = b.value("load i32, i32* %coord_1")
                else:
                    row = b.value(f"udiv i32 {fixed_pos}, {bn}")
                    col = b.value(f"urem i32 {fixed_pos}, {bn}")
                vals = []
                for mi, (craw, _) in enumerate(tiles):
                    ptr = f"%{prefix}_cp{mi}"
                    b.emit(ct.ptr(ptr, craw, i))
                    p = b.value(f"bitcast i8* {ptr} to {result}*")
                    vals.append(b.value(f"load {result}, {result}* {p}"))
                dot = vals[0]
                if oz:
                    dot = _crt_fraction(b, vals, moduli)
                digits = _radix_digits(b, dot, rad) if rad else {}

                def sc(side, coord, tile, plane):
                    plane_block = b.value(f"add nuw i32 {slab}, {plane * batch}")
                    base = b.value(f"mul nuw i32 {plane_block}, {tile}")
                    idx = b.value(f"add nuw i32 {coord}, {base}")
                    return b.load("float", 3, b.ptr("float", 3, scales[side], idx))

                for u in range(ra):
                    for v in range(rw):
                        lr = b.value(f"mul nuw i32 {row}, {ra}")
                        lr = b.value(f"add nuw i32 {lr}, {u}")
                        lc = b.value(f"mul nuw i32 {col}, {rw}")
                        lc = b.value(f"add nuw i32 {lc}, {v}")
                        if fixed_pos is None and (m % bm or n % bn):
                            in_m = b.value(f"icmp ult i32 {lr}, {axes['a'][1]}")
                            in_n = b.value(f"icmp ult i32 {lc}, {axes['w'][1]}")
                            ok = b.value(f"and i1 {in_m}, {in_n}")
                            lbl = f"{prefix}_uv{u}_{v}"
                            b.emit(f"  br i1 {ok}, label %{lbl}, label %{lbl}_end")
                            b.label(lbl)
                        val = dot
                        if atom != "bf16":
                            if not oz:
                                val = b.value(f"sitofp i32 {digits.get((u, v), dot)} to float")
                            for plane in range(planes):
                                sa, sw = sc("a", lr, bm, plane), sc("w", lc, bn, plane)
                                pair = b.value(f"fmul float {sa}, {sw}")
                                if plane and rad:
                                    first = b.value(f"icmp eq i32 {offset}, 0")
                                    pair = b.value(f"select i1 {first}, float {pair}, float 0.0")
                                op = "fadd" if plane else "fmul"
                                val = b.value(f"{op} float {val}, {pair}")
                        if gain is not None:
                            val = b.value(f"fmul float {val}, {gain}")
                        if same_owner:
                            if fixed_pos is None:
                                ptr = acc_ptr(tag + "_gain", i)
                            else:
                                ptr = b.value(f"getelementptr inbounds [{slots} x float], [{slots} x float]* %{tag}_sums, i32 0, i32 {i}")
                            prev = b.value(f"load float, float* {ptr}, align 4")
                            total = b.value(f"fadd float {prev}, {val}")
                            b.emit(f"  store float {total}, float* {ptr}, align 4")
                        else:
                            pos = b.value(f"mul nuw i32 {lr}, {bn}")
                            pos = b.value(f"add nuw i32 {pos}, {lc}")
                            p = b.ptr("float", 3, exchange, pos)
                            b.emit(f"  store float {val}, float addrspace(3)* {p}")
                        if fixed_pos is None and (m % bm or n % bn):
                            b.jump(lbl + "_end")
                            b.label(lbl + "_end")

            def valid_fold(i):
                valid = f"%{tag}_ok"
                b.emit(ct.valid(valid, raw, i, "%nt"))
                b.emit(f"  br i1 {valid}, label %{tag}_valid, label %{tag}_skip")
                b.label(tag + "_valid")
                fold(i, tag)
                b.jump(tag + "_skip")
                b.label(tag + "_skip")

            if slots:
                b.emit(f"  br i1 {exact}, label %{tag}_fixed, label %{tag}_dynamic")
                b.label(tag + "_fixed")
                for i, pos in enumerate(fixed_slots):
                    prefix = f"{tag}_fixed{i}"
                    valid = b.value(f"icmp ne i32 {pos}, -1")
                    b.emit(f"  br i1 {valid}, label %{prefix}_fold, label %{prefix}_end")
                    b.label(prefix + "_fold")
                    fold(i, prefix, pos)
                    b.jump(prefix + "_end")
                    b.label(prefix + "_end")
                b.jump(tag + "_fold_done")
                b.label(tag + "_dynamic")
            b.loop(tag + "_el", 0, f"%{tag}_nel32", 1, lambda i: valid_fold(b.value(f"trunc i32 {i} to i16")))
            if slots:
                b.jump(tag + "_fold_done")
                b.label(tag + "_fold_done")
            if not same_owner:
                b.barrier()

                def gather(lr, lc, ptr):
                    pos = b.value(f"mul nuw i32 {lr}, {bn}")
                    pos = b.value(f"add nuw i32 {pos}, {lc}")
                    val = b.load("float", 3, b.ptr("float", 3, exchange, pos))
                    prev = b.value(f"load float, float* {ptr}, align 4")
                    total = b.value(f"fadd float {prev}, {val}")
                    b.emit(f"  store float {total}, float* {ptr}, align 4")

                visit_acc(tag + "_gather", gather)
            if not same_owner:
                b.barrier()
            elif atom != "bf16":
                if grouped:
                    end = b.value(f"add nuw i32 {offset}, {width}")
                    within = b.value(f"urem i32 {end}, {group_span}")
                    boundary = b.value(f"icmp eq i32 {within}, 0")
                    last = b.value(f"icmp eq i32 {end}, {k}")
                    sync = b.value(f"or i1 {boundary}, {last}")
                    b.emit(f"  br i1 {sync}, label %{tag}_sc_release, label %{tag}_sc_done")
                    b.label(tag + "_sc_release")
                b.barrier()
                if grouped:
                    b.jump(tag + "_sc_done")
                    b.label(tag + "_sc_done")
            return width

        if not native_accumulate:
            b.emit(f"  %{tag}_nel32 = zext i16 %{tag}_nel to i32")
        b.loop(tag + "_k", 0, k, None, window)
        if slots:
            b.emit(f"  br i1 {exact}, label %{tag}_slot_export, label %{tag}_slot_end")
            b.label(tag + "_slot_export")
            for i in range(slots):
                src = b.value(f"getelementptr inbounds [{slots} x float], [{slots} x float]* %{tag}_sums, i32 0, i32 {i}")
                value = b.value(f"load float, float* {src}, align 4")
                dest = acc_ptr(tag + "_export", i)
                b.emit(f"  store float {value}, float* {dest}, align 4")
            b.jump(tag + "_slot_end")
            b.label(tag + "_slot_end")

    for pi, product in enumerate(ts.products):
        emit_product(pi, product)

    out_ty, out_bits = ("float", "i32") if output_float else ("bfloat", "i16")

    def publish(lr, lc, acc_el):
        r = b.value(f"add nuw i32 {lr}, {axes['a'][0]}")
        c = b.value(f"add nuw i32 {lc}, {axes['w'][0]}")
        val = b.value(f"load float, float* {acc_el}, align 4")
        sr, sc, offset = _extract_air_layout_2d(layout_o, def_sr=n)
        r64 = b.value(f"zext i32 {r} to i64")
        c64 = b.value(f"zext i32 {c} to i64")
        row_off = b.value(f"mul i64 {r64}, {sr}")
        col_off = b.value(f"mul i64 {c64}, {sc}")
        idx = b.value(f"add i64 {row_off}, {col_off}")
        idx = b.value(f"add i64 {idx}, {offset}")
        ptr = b.value(f"getelementptr inbounds {out_ty}, {out_ty} addrspace(1)* %Y, i64 {idx}")
        if accum_out:
            old = b.load(out_ty, 1, ptr)
            if not output_float:
                old = b.value(f"fpext bfloat {old} to float")
            val = b.value(f"fadd float {val}, {old}")
        if scale_const is not None:
            val = b.value(f"fmul float {val}, {_f32_llvm_hex(scale_const)}")
        b.emit(_emit_nax_epilogue_f32(val, False, epilogue, "final", "%final_value"))
        y = "%final_value" if output_float else b.value("fptrunc float %final_value to bfloat")
        if coherent_out:
            bits = b.value(f"bitcast {out_ty} {y} to {out_bits}")
            dest = b.value(f"bitcast {out_ty} addrspace(1)* {ptr} to {out_bits} addrspace(1)*")
            op = "system_coherent.volatile" if coherent_out_volatile else "system_coherent"
            attr = 9 if coherent_out_volatile else 14
            b.emit(f"  call void @air.store.{op}.{out_bits}.p1{out_bits}({out_bits} {bits}, {out_bits} addrspace(1)* {dest}) #{attr}")
        else:
            b.emit(f"  store {out_ty} {y}, {out_ty} addrspace(1)* {ptr}")

    visit_acc("publish", publish)
    b.emit("  ret void")
    args = tuple(("buf_r", ty, key) for key, ty in args.items()) + (
        ("buf_rw" if accum_out else "buf_w", out_ty, "Y"),
        ("tid", "", "tid"),
        ("group_u2", "", "group"),
    )
    ir = "\n".join(
        [
            *defs,
            f"define void @{name}({_format_air_sig(args)}) local_unnamed_addr #0 {{",
            "entry:",
            *allocas,
            *b.lines,
            "}",
            "",
        ]
    )
    return builder._register(AirKernelSpec(name, "air_dyn", wg, dyn_args=args), ir)
