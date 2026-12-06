# SPDX-License-Identifier: Apache-2.0
"""Static VRegProgram Verifier, SASS Scoreboard Hazard Checker, & KernelLaunchContract."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .sm120_isa import PT, RZ, URZ, EncodedInsn, LatencyClass


class KernelLaunchContractError(ValueError):
    """Raised statically prior to GPU dispatch when a launch violates KernelLaunchContract."""


class VRegVerificationError(ValueError):
    """Raised statically before cubin assembly on CFG, alignment, BSSY, or scoreboard bugs."""


@dataclass(frozen=True)
class KernelLaunchContract:
    """Typed static & pre-launch contract attached to compiled GPU kernels."""

    kernel_name: str
    required_block_dim: tuple[int, int, int] | None = None
    min_smem_bytes: int = 0
    smem_bytes_fn: Callable[[Mapping[str, int]], int] | None = None
    min_ptr_align_bytes: int = 16
    divisibility_constraints: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if not self.kernel_name:
            raise ValueError("KernelLaunchContract.kernel_name must be non-empty")
        if self.required_block_dim is not None and (
            len(self.required_block_dim) != 3 or any(int(d) <= 0 for d in self.required_block_dim)
        ):
            raise ValueError(f"required_block_dim must be 3 positive ints, got {self.required_block_dim!r}")
        if int(self.min_smem_bytes) < 0:
            raise ValueError(f"min_smem_bytes must be >= 0, got {self.min_smem_bytes}")
        a = int(self.min_ptr_align_bytes)
        if a < 1 or (a & (a - 1)) != 0:
            raise ValueError(f"min_ptr_align_bytes must be a power of 2 >= 1, got {a}")
        for dim_name, divisor in self.divisibility_constraints:
            if not dim_name or int(divisor) < 1:
                raise ValueError(f"Invalid divisibility constraint ({dim_name!r}, {divisor!r})")

    def required_smem_bytes(self, shape_dims: Mapping[str, int] | None = None) -> int:
        req = int(self.min_smem_bytes)
        if self.smem_bytes_fn is not None and shape_dims is not None:
            req = max(req, int(self.smem_bytes_fn(shape_dims)))
        return req

    def validate_launch(
        self,
        *,
        block_dim: tuple[int, int, int] | None = None,
        smem_bytes: int | None = None,
        ptr_addrs: Mapping[str, int] | None = None,
        shape_dims: Mapping[str, int] | None = None,
    ) -> None:
        """Fail-closed validation before GPU dispatch."""
        if (
            self.required_block_dim is not None
            and block_dim is not None
            and tuple(int(x) for x in block_dim) != self.required_block_dim
        ):
            raise KernelLaunchContractError(
                f"Kernel {self.kernel_name!r} requires block_dim={self.required_block_dim}, got {block_dim}"
            )
        if smem_bytes is not None:
            need = self.required_smem_bytes(shape_dims)
            if int(smem_bytes) < need:
                raise KernelLaunchContractError(
                    f"Kernel {self.kernel_name!r} requires smem_bytes >= {need}, got {smem_bytes}"
                )
        if ptr_addrs is not None and self.min_ptr_align_bytes > 1:
            align = int(self.min_ptr_align_bytes)
            for pname, addr in ptr_addrs.items():
                iaddr = int(addr)
                if iaddr != 0 and (iaddr % align) != 0:
                    raise KernelLaunchContractError(
                        f"Kernel {self.kernel_name!r} pointer {pname!r}=0x{iaddr:x} violates {align}-byte alignment"
                    )
        if shape_dims is not None:
            for dim_name, divisor in self.divisibility_constraints:
                if dim_name in shape_dims and (int(shape_dims[dim_name]) % int(divisor)) != 0:
                    raise KernelLaunchContractError(
                        f"Kernel {self.kernel_name!r} dimension {dim_name}={shape_dims[dim_name]} not divisible by {divisor}"
                    )


@dataclass(frozen=True)
class VRegVerificationReport:
    kernel_name: str
    num_insns: int
    num_blocks: int
    num_bssy_pairs: int
    checked_bundles: int


@dataclass(frozen=True)
class SasserHazardReport:
    kernel_name: str
    num_insns: int
    num_blocks: int
    num_async_producers: int
    num_bssy_pairs: int


@dataclass(frozen=True)
class _CfgBlock:
    bid: int
    start: int
    end: int
    succs: tuple[int, ...]


def _reachable_from(blocks: Sequence[_CfgBlock], root: int = 0) -> set[int]:
    seen, stack = {root}, [root]
    while stack:
        for nxt in blocks[stack.pop()].succs:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def _build_insn_cfg(insns: Sequence[Any], labels: Mapping[str, int], *, kernel_name: str) -> tuple[list[_CfgBlock], dict[int, int]]:
    n = len(insns)
    if n == 0:
        return [], {}
    leaders: set[int] = {0}
    for idx, insn in enumerate(insns):
        bt = getattr(insn, "branch_target", None)
        is_bssy = bool(getattr(insn, "is_bssy", False))
        if bt is not None:
            if bt not in labels:
                raise VRegVerificationError(f"Kernel {kernel_name!r}: undefined target {bt!r} at insn {idx}")
            tgt = int(labels[bt])
            if not (0 <= tgt < n):
                raise VRegVerificationError(f"Kernel {kernel_name!r}: label {bt!r} idx {tgt} out of [0, {n})")
            leaders.add(tgt)
            if not is_bssy and idx + 1 < n:
                leaders.add(idx + 1)
        elif bool(getattr(insn, "is_exit", False)) and idx + 1 < n:
            leaders.add(idx + 1)
    sorted_leaders = sorted(leaders)
    start_to_bid = {s: bid for bid, s in enumerate(sorted_leaders)}
    blocks: list[_CfgBlock] = []
    for bid, start in enumerate(sorted_leaders):
        end = (sorted_leaders[bid + 1] - 1) if (bid + 1 < len(sorted_leaders)) else (n - 1)
        last = insns[end]
        bt = getattr(last, "branch_target", None)
        is_bssy = bool(getattr(last, "is_bssy", False))
        is_exit = bool(getattr(last, "is_exit", False))
        pg = getattr(last, "pred_guard", None)
        is_pred = pg is not None and pg != PT
        succs: list[int] = []
        if is_exit:
            if is_pred and end + 1 < n:
                succs.append(start_to_bid[end + 1])
        elif bt is not None and not is_bssy:
            tbid = start_to_bid[int(labels[bt])]
            succs.append(tbid)
            if is_pred and end + 1 < n and start_to_bid[end + 1] != tbid:
                succs.append(start_to_bid[end + 1])
        elif end + 1 < n:
            succs.append(start_to_bid[end + 1])
        blocks.append(_CfgBlock(bid=bid, start=start, end=end, succs=tuple(succs)))
    return blocks, start_to_bid


def _is_bsync(insn: Any) -> bool:
    return str(getattr(insn, "op", getattr(insn, "mnemonic", ""))).strip().upper().startswith("BSYNC")


def _check_bssy_bsync_balance(
    insns: Sequence[Any], labels: Mapping[str, int], blocks: Sequence[_CfgBlock],
    start_to_bid: Mapping[int, int], *, kernel_name: str,
) -> int:
    if not insns:
        return 0
    idx_to_bid = [0] * len(insns)
    for b in blocks:
        for i in range(b.start, b.end + 1):
            idx_to_bid[i] = b.bid
    reach = [_reachable_from(blocks, b.bid) for b in blocks]
    pairs = 0
    for idx, insn in enumerate(insns):
        if not bool(getattr(insn, "is_bssy", False)):
            continue
        tgt_label = getattr(insn, "branch_target", None)
        if tgt_label is None or tgt_label not in labels:
            raise VRegVerificationError(f"Kernel {kernel_name!r}: BSSY at {idx} missing target {tgt_label!r}")
        tgt_idx = int(labels[tgt_label])
        tgt_bid = start_to_bid.get(tgt_idx, idx_to_bid[tgt_idx])
        if tgt_bid not in reach[idx_to_bid[idx]]:
            raise VRegVerificationError(f"Kernel {kernel_name!r}: BSSY {tgt_label!r} at {idx} unreachable")
        tblock = blocks[tgt_bid]
        has_bsync = (tgt_idx > 0 and _is_bsync(insns[tgt_idx - 1])) or any(
            _is_bsync(insns[j]) for j in range(tgt_idx, tblock.end + 1)
        )
        if not has_bsync:
            raise VRegVerificationError(f"Kernel {kernel_name!r}: BSSY {tgt_label!r} at {idx} has no matching BSYNC")
        pairs += 1
    return pairs


def _check_vreg_alignment(prog: Any, *, kernel_name: str) -> int:
    bundles = getattr(prog, "_bundles", ())
    ubundles = getattr(prog, "_ubundles", ())
    bundle_by_id = {int(b.id): b for b in bundles}
    for b in (*bundles, *ubundles):
        w, a = int(b.width), int(b.align)
        if w not in (1, 2, 4) or a not in (1, 2, 4) or a < w or len(b.lanes) != w:
            raise VRegVerificationError(f"Kernel {kernel_name!r}: malformed bundle {b!r}")
    for idx, insn in enumerate(getattr(prog, "_insns", ())):
        op = str(getattr(insn, "op", "")).upper()
        writes_r, reads_r = getattr(insn, "writes_r", ()), getattr(insn, "reads_r", ())
        if ".B128" in op or ".128" in op:
            vec = writes_r if op.startswith(("LDG", "LDS")) else reads_r
            if len(vec) < 4:
                raise VRegVerificationError(f"Kernel {kernel_name!r}: {op} at {idx} needs 4-reg bundle")
            head_ids = {getattr(r, "bundle_id", None) for r in vec[:4]}
            tail_ids = {getattr(r, "bundle_id", None) for r in vec[-4:]}
            bid = next(iter(head_ids)) if (len(head_ids) == 1 and None not in head_ids) else (
                next(iter(tail_ids)) if (len(tail_ids) == 1 and None not in tail_ids) else None
            )
            bobj = bundle_by_id.get(int(bid)) if bid is not None else None
            if bobj is None or int(bobj.width) < 4 or int(bobj.align) < 4:
                raise VRegVerificationError(f"Kernel {kernel_name!r}: {op} at {idx} needs 4-aligned bundle")
        if op.startswith(("LDG.E", "STG.E", "ATOM")):
            addr_ids = {getattr(r, "bundle_id", None) for r in reads_r[:2]} if len(reads_r) >= 2 else set()
            bid = next(iter(addr_ids)) if (len(addr_ids) == 1 and None not in addr_ids) else None
            ab = bundle_by_id.get(int(bid)) if bid is not None else None
            if ab is None or int(ab.width) < 2 or int(ab.align) < 2:
                raise VRegVerificationError(f"Kernel {kernel_name!r}: {op} at {idx} needs 2-aligned addr bundle")
    return len(bundles) + len(ubundles)


def _vreg_rw(insn: Any, write: bool) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    for r in getattr(insn, "writes_r" if write else "reads_r", ()):
        if not getattr(r, "is_zero", False):
            out.add(("r", int(r.id)))
    for u in getattr(insn, "writes_ur" if write else "reads_ur", ()):
        if not getattr(u, "is_zero", False):
            out.add(("ur", int(u.id)))
    for p in getattr(insn, "writes_p" if write else "reads_p", ()):
        if not getattr(p, "is_true", False):
            out.add(("p", int(p.id)))
    if not write:
        pg = getattr(insn, "pred_guard", None)
        if pg is not None and not getattr(pg, "is_true", False):
            out.add(("p", int(pg.id)))
    return out


def _check_vreg_dominance(prog: Any, blocks: Sequence[_CfgBlock], *, kernel_name: str) -> None:
    insns = getattr(prog, "_insns", ())
    if not insns or not blocks:
        return
    preds: list[list[int]] = [[] for _ in blocks]
    for b in blocks:
        for s in b.succs:
            preds[s].append(b.bid)
    reachable = _reachable_from(blocks, 0)
    all_defs: set[tuple[str, int]] = set()
    block_gen: list[set[tuple[str, int]]] = []
    for b in blocks:
        g: set[tuple[str, int]] = set()
        for i in range(b.start, b.end + 1):
            g |= _vreg_rw(insns[i], True)
        all_defs |= g
        block_gen.append(g)
    def_in = [set() if b.bid == 0 else set(all_defs) for b in blocks]
    def_out = [def_in[b.bid] | block_gen[b.bid] for b in blocks]
    changed = True
    while changed:
        changed = False
        for b in blocks:
            if b.bid == 0 or b.bid not in reachable:
                continue
            rp = [p for p in preds[b.bid] if p in reachable]
            new_in = set.intersection(*(def_out[p] for p in rp)) if rp else set()
            new_out = new_in | block_gen[b.bid]
            if new_in != def_in[b.bid] or new_out != def_out[b.bid]:
                def_in[b.bid], def_out[b.bid], changed = new_in, new_out, True
    for b in blocks:
        if b.bid not in reachable:
            continue
        cur = set(def_in[b.bid])
        for i in range(b.start, b.end + 1):
            undef = _vreg_rw(insns[i], False) - cur
            if undef:
                fmt = ", ".join(f"%{k}{vid}" for k, vid in sorted(undef))
                raise VRegVerificationError(
                    f"Kernel {kernel_name!r}: CFG dominance violation at insn {i} ({getattr(insns[i], 'op', '?')}): undef [{fmt}]"
                )
            cur |= _vreg_rw(insns[i], True)


def verify_vreg_program(prog: Any) -> VRegVerificationReport:
    """Mandatory static verifier for VRegProgram (CFG dominance, alignment, BSSY/BSYNC)."""
    kernel_name = str(getattr(prog, "name", "<anon>"))
    insns, labels = getattr(prog, "_insns", ()), getattr(prog, "_labels", {})
    if not insns:
        raise VRegVerificationError(f"Kernel {kernel_name!r} has no instructions")
    blocks, start_to_bid = _build_insn_cfg(insns, labels, kernel_name=kernel_name)
    checked = _check_vreg_alignment(prog, kernel_name=kernel_name)
    pairs = _check_bssy_bsync_balance(insns, labels, blocks, start_to_bid, kernel_name=kernel_name)
    _check_vreg_dominance(prog, blocks, kernel_name=kernel_name)
    return VRegVerificationReport(kernel_name, len(insns), len(blocks), pairs, checked)


def _phys_keys(regs: Sequence[int], uregs: Sequence[int], preds: Sequence[int]) -> list[tuple[str, int]]:
    return (
        [("R", int(r)) for r in regs if r != RZ]
        + [("UR", int(u)) for u in uregs if u != URZ]
        + [("P", int(p) & 0x7) for p in preds if p != PT]
    )


def verify_sasser_hazards(
    program_or_insns: Any, *, labels: Mapping[str, int] | None = None, name: str | None = None,
) -> SasserHazardReport:
    """Verify scoreboard RAW/WAW/WAR barrier safety & BSSY balance on scheduled SASS."""
    if hasattr(program_or_insns, "_insns") and hasattr(program_or_insns, "_labels"):
        insns: Sequence[EncodedInsn] = program_or_insns._insns
        eff_labels: Mapping[str, int] = labels if labels is not None else program_or_insns._labels
        kernel_name = name or str(getattr(program_or_insns, "name", "<sasser>"))
    else:
        insns, eff_labels, kernel_name = program_or_insns, labels or {}, name or "<sasser>"
    if not insns:
        raise VRegVerificationError(f"SasserProgram {kernel_name!r} has no instructions")
    blocks, start_to_bid = _build_insn_cfg(insns, eff_labels, kernel_name=kernel_name)
    pairs = _check_bssy_bsync_balance(insns, eff_labels, blocks, start_to_bid, kernel_name=kernel_name)
    preds: list[list[int]] = [[] for _ in blocks]
    for b in blocks:
        for s in b.succs:
            preds[s].append(b.bid)

    State = set[tuple[str, int, int]]
    wr_in: list[State] = [set() for _ in blocks]
    rd_in: list[State] = [set() for _ in blocks]
    edge_wr: dict[tuple[int, int], State] = {}
    edge_rd: dict[tuple[int, int], State] = {}

    def _step(b: _CfgBlock, init_wr: State, init_rd: State, check: bool) -> tuple[dict[int, State], dict[int, State], int]:
        cur_wr, cur_rd, async_cnt = set(init_wr), set(init_rd), 0
        last_wr, last_rd = cur_wr, cur_rd
        for i in range(b.start, b.end + 1):
            insn = insns[i]
            wm = int(insn.sched.wait_mask)
            eff_wr = {x for x in cur_wr if ((wm >> x[2]) & 1) == 0}
            eff_rd = {x for x in cur_rd if ((wm >> x[2]) & 1) == 0}
            last_wr, last_rd = eff_wr, eff_rd
            rkeys = _phys_keys(insn.reads_r, insn.reads_ur, insn.reads_p)
            wkeys = _phys_keys(insn.writes_r, insn.writes_ur, insn.writes_p)
            if check:
                for rk in rkeys:
                    if any(k == rk[0] and r == rk[1] for k, r, _ in eff_wr):
                        raise VRegVerificationError(f"Kernel {kernel_name!r}: RAW hazard at {i} ({insn.mnemonic}) on {rk[0]}{rk[1]}")
                for wk in wkeys:
                    if any(k == wk[0] and r == wk[1] for k, r, _ in eff_wr):
                        raise VRegVerificationError(f"Kernel {kernel_name!r}: WAW hazard at {i} ({insn.mnemonic}) on {wk[0]}{wk[1]}")
                    if any(k == wk[0] and r == wk[1] for k, r, _ in eff_rd):
                        raise VRegVerificationError(f"Kernel {kernel_name!r}: WAR hazard at {i} ({insn.mnemonic}) on {wk[0]}{wk[1]}")
            if insn.pred_guard == PT:
                cur_wr, cur_rd = eff_wr, eff_rd
            if insn.latency_class in (LatencyClass.VAR_MEM_LD, LatencyClass.VAR_SPECIAL):
                if wkeys:
                    async_cnt += 1
                    wb = int(insn.sched.wr_bar)
                    if not (0 <= wb <= 5):
                        if check:
                            raise VRegVerificationError(f"Kernel {kernel_name!r}: async producer at {i} invalid wr_bar={wb}")
                    else:
                        cur_wr.update((wk[0], wk[1], wb) for wk in wkeys)
                if insn.latency_class == LatencyClass.VAR_MEM_LD and rkeys and 0 <= int(insn.sched.rd_bar) <= 5:
                    cur_rd.update((rk[0], rk[1], int(insn.sched.rd_bar)) for rk in rkeys)
            elif insn.latency_class == LatencyClass.VAR_MEM_ST and rkeys:
                async_cnt += 1
                if 0 <= int(insn.sched.rd_bar) <= 5:
                    cur_rd.update((rk[0], rk[1], int(insn.sched.rd_bar)) for rk in rkeys)
        last = insns[b.end]
        is_pbra = last.branch_target is not None and not last.is_bssy and last.pred_guard != PT
        tbid = start_to_bid[int(eff_labels[last.branch_target])] if (is_pbra and last.branch_target) else -1
        ow = {s: set(last_wr if (is_pbra and s == tbid) else cur_wr) for s in b.succs}
        or_ = {s: set(last_rd if (is_pbra and s == tbid) else cur_rd) for s in b.succs}
        return ow, or_, async_cnt

    changed = True
    while changed:
        changed = False
        for b in blocks:
            nwr = set().union(*(edge_wr.get((p, b.bid), set()) for p in preds[b.bid]))
            nrd = set().union(*(edge_rd.get((p, b.bid), set()) for p in preds[b.bid]))
            ow, or_, _ = _step(b, nwr, nrd, False)
            if nwr != wr_in[b.bid] or nrd != rd_in[b.bid]:
                wr_in[b.bid], rd_in[b.bid], changed = nwr, nrd, True
            for s in b.succs:
                if edge_wr.get((b.bid, s)) != ow[s] or edge_rd.get((b.bid, s)) != or_[s]:
                    edge_wr[(b.bid, s)], edge_rd[(b.bid, s)], changed = ow[s], or_[s], True

    reachable = _reachable_from(blocks, 0)
    total_async = sum(_step(b, wr_in[b.bid], rd_in[b.bid], True)[2] for b in blocks if b.bid in reachable)
    return SasserHazardReport(kernel_name, len(insns), len(blocks), total_async, pairs)


__all__ = [
    "KernelLaunchContract",
    "KernelLaunchContractError",
    "SasserHazardReport",
    "VRegVerificationError",
    "VRegVerificationReport",
    "verify_sasser_hazards",
    "verify_vreg_program",
]
