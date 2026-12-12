"""Exact mixed-radix reconstruction shared by streamed and stratum AIR."""
from math import prod


def layout(moduli):
    bits = prod(moduli).bit_length()
    return (64, 1) if 32 < bits <= 64 else (32, (bits + 31) // 32)


def step(emit, moduli, j, residue, words):
    bits, count = layout(moduli)
    ty = f"i{bits}"
    prefix, m = prod(moduli[:j]), moduli[j]
    rem = "0"
    if count == 1:
        rem = emit(f"urem {ty} {words[0]}, {m}")
        if bits == 64:
            rem = emit(f"trunc i64 {rem} to i32")
    else:
        for word in reversed(words):
            upper = emit(f"shl i64 {rem}, 32")
            low = emit(f"zext i32 {word} to i64")
            x = emit(f"or i64 {upper}, {low}")
            rem = emit(f"urem i64 {x}, {m}")
        rem = emit(f"trunc i64 {rem} to i32")
    r = emit(f"srem i32 {residue}, {m}")
    delta = emit(f"sub i32 {r}, {rem}")
    pos = emit(f"add i32 {delta}, {2*m}")
    weighted = emit(f"mul nuw i32 {pos}, {pow(prefix, -1, m)}")
    digit = emit(f"urem i32 {weighted}, {m}")
    if bits == 64 or count > 1:
        digit = emit(f"zext i32 {digit} to i64")
    if count == 1:
        term = emit(f"mul nuw {ty} {digit}, {prefix}")
        return [emit(f"add nuw {ty} {words[0]}, {term}")]
    carry, out = "0", []
    for word in words:
        term = emit(f"mul nuw i64 {digit}, {prefix & 0xffffffff}")
        prev = emit(f"zext i32 {word} to i64")
        total = emit(f"add nuw i64 {term}, {prev}")
        total = emit(f"add nuw i64 {total}, {carry}")
        out.append(emit(f"trunc i64 {total} to i32"))
        carry = emit(f"lshr i64 {total}, 32")
        prefix >>= 32
    return out


def fraction(emit, moduli, words, literal):
    product = prod(moduli)
    bits, count = layout(moduli)
    if count == 1:
        ty, x = f"i{bits}", words[0]
        neg = emit(f"icmp ugt {ty} {x}, {product // 2}")
        sub = emit(f"sub {ty} {x}, {product}")
        centered = emit(f"select i1 {neg}, {ty} {sub}, {ty} {x}")
        dot = emit(f"sitofp {ty} {centered} to float")
        return emit(f"fmul float {dot}, {literal(1 / product)}")

    # Compare low to high, overriding the result at each unequal word.
    neg, borrow, complement = "false", "0", []
    for i, word in enumerate(words):
        half = (product >> (32*i + 1)) & 0xffffffff
        gt = emit(f"icmp ugt i32 {word}, {half}")
        eq = emit(f"icmp eq i32 {word}, {half}")
        neg = emit(f"select i1 {eq}, i1 {neg}, i1 {gt}")
        wide = emit(f"zext i32 {word} to i64")
        diff = emit(f"sub i64 {(product >> (32*i)) & 0xffffffff}, {wide}")
        diff = emit(f"sub i64 {diff}, {borrow}")
        borrow = emit(f"lshr i64 {diff}, 63")
        complement.append(emit(f"trunc i64 {diff} to i32"))
    # Convert only after centering. Accumulate normalized magnitude to avoid
    # cancellation near P and overflow of a large unscaled prefix.
    acc = "0.000000e+00"
    for i, (x, y) in enumerate(zip(words, complement)):
        mag = emit(f"select i1 {neg}, i32 {y}, i32 {x}")
        val = emit(f"uitofp i32 {mag} to float")
        term = emit(f"fmul float {val}, {literal((1 << (32*i)) / product)}")
        acc = emit(f"fadd float {acc}, {term}")
    minus = emit(f"fsub float 0.000000e+00, {acc}")
    return emit(f"select i1 {neg}, float {minus}, float {acc}")
