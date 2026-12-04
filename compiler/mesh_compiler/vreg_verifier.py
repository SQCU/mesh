# SPDX-License-Identifier: Apache-2.0
"""Static VRegProgram Verifier, SASS Scoreboard Hazard Checker, & KernelLaunchContract (Phase 2).

Implements §3.4 of ``docs/compiler-plt-abi-sow.md``:
  1. ``KernelLaunchContract`` (with fail-closed ``KernelLaunchContractError``) attached
     to ``AssembledCubin``, ``Sm120JitKernelSource``, ``Sm120TcKernelSource``, and
     ``TileAirLoweringReport``:
       - ``required_block_dim``
       - ``smem_bytes_fn`` / ``min_smem_bytes``
       - ``min_ptr_align_bytes``
       - ``divisibility_constraints``
  2. ``verify_vreg_program(prog)`` (mandatory before ``VRegProgram.assemble()``):
       - CFG must-define dominance (every read VReg/VPred/VUReg dominated by a def)
       - Bundle width & alignment invariants (64-bit addr pairs, 128-bit vector quads)
       - Structured control-flow balance (every ``BSSY`` pairs with a reachable ``BSYNC``)
  3. ``verify_sasser_hazards(insns, labels=..., name=...)`` (mandatory inside
     ``SasserProgram.assemble()``):
       - Forward CFG dataflow scoreboard verification (RAW, WAW, WAR barriers across
         ``VAR_MEM_LD``, ``VAR_MEM_ST``, ``VAR_SPECIAL`` via ``wr_bar``/``rd_bar``/``wait_mask``)
       - Predicated wait non-retirement soundness
       - ``BSSY`` / ``BSYNC`` pairing verification on encoded instructions

Pure Python stdlib + ``sm120_isa`` only (zero ``torch`` / ``numpy`` imports).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .sm120_isa import PT, RZ, URZ, EncodedInsn, LatencyClass


# ============================================================================
# 1. Fail-Closed Exceptions
# ============================================================================


class KernelLaunchContractError(ValueError):
    """Raised statically prior to GPU dispatch when a launch violates KernelLaunchContract."""


class VRegVerificationError(ValueError):
    """Raised statically before cubin assembly on CFG, alignment, BSSY, or scoreboard bugs."""


# ============================================================================
# 2. Typed KernelLaunchContract
# ============================================================================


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
        if self.required_block_dim is not None:
            if len(self.required_block_dim) != 3 or any(
                int(d) <= 0 for d in self.required_block_dim
            ):
                raise ValueError(
                    f"KernelLaunchContract.required_block_dim must be 3 positive ints, "
                    f"got {self.required_block_dim!r}"
                )
        if int(self.min_smem_bytes) < 0:
            raise ValueError(
                f"KernelLaunchContract.min_smem_bytes must be >= 0, got {self.min_smem_bytes}"
            )
        if int(self.min_ptr_align_bytes) < 1 or (
            int(self.min_ptr_align_bytes) & (int(self.min_ptr_align_bytes) - 1)
        ) != 0:
            raise ValueError(
                f"KernelLaunchContract.min_ptr_align_bytes must be a power of 2 >= 1, "
                f"got {self.min_ptr_align_bytes}"
            )
        for dim_name, divisor in self.divisibility_constraints:
            if not dim_name or int(divisor) < 1:
                raise ValueError(
                    f"Invalid divisibility constraint ({dim_name!r}, {divisor!r})"
                )

    def required_smem_bytes(
        self, shape_dims: Mapping[str, int] | None = None
    ) -> int:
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
        """Fail-closed validation before ``cuLaunchKernel`` or ``dispatchThreadgroups``."""
        if (
            self.required_block_dim is not None
            and block_dim is not None
            and tuple(int(x) for x in block_dim) != self.required_block_dim
        ):
            raise KernelLaunchContractError(
                f"Kernel {self.kernel_name!r} launch contract requires "
                f"block_dim={self.required_block_dim}, got {block_dim}"
            )

        if smem_bytes is not None:
            need_smem = self.required_smem_bytes(shape_dims)
            if int(smem_bytes) < need_smem:
                raise KernelLaunchContractError(
                    f"Kernel {self.kernel_name!r} launch contract requires "
                    f"smem_bytes >= {need_smem}, got {smem_bytes}"
                )

        if ptr_addrs is not None and self.min_ptr_align_bytes > 1:
            align = int(self.min_ptr_align_bytes)
            for pname, addr in ptr_addrs.items():
                iaddr = int(addr)
                if iaddr != 0 and (iaddr % align) != 0:
                    raise KernelLaunchContractError(
                        f"Kernel {self.kernel_name!r} pointer {pname!r}=0x{iaddr:x} "
                        f"violates {align}-byte alignment contract"
                    )

        if shape_dims is not None:
            for dim_name, divisor in self.divisibility_constraints:
                if dim_name in shape_dims:
                    val = int(shape_dims[dim_name])
                    if (val % int(divisor)) != 0:
                        raise KernelLaunchContractError(
                            f"Kernel {self.kernel_name!r} dimension {dim_name}={val} "
                            f"is not divisible by {divisor}"
                        )


# ============================================================================
# 3. Static VRegProgram Verifier (CFG Dominance + Alignment + BSSY/BSYNC)
# ============================================================================


@dataclass(frozen=True)
class VRegVerificationReport:
    """Summary emitted by ``verify_vreg_program`` on a well-formed ``VRegProgram``."""

    kernel_name: str
    num_insns: int
    num_blocks: int
    num_bssy_pairs: int
    checked_bundles: int


@dataclass(frozen=True)
class _CfgBlock:
    bid: int
    start: int
    end: int
    succs: tuple[int, ...]


def _build_insn_cfg(
    insns: Sequence[Any],
    labels: Mapping[str, int],
    *,
    kernel_name: str,
) -> tuple[list[_CfgBlock], dict[int, int]]:
    n = len(insns)
    if n == 0:
        return [], {}

    leaders: set[int] = {0}
    for idx, insn in enumerate(insns):
        bt = getattr(insn, "branch_target", None)
        is_bssy = bool(getattr(insn, "is_bssy", False))
        is_exit = bool(getattr(insn, "is_exit", False))
        if bt is not None:
            if bt not in labels:
                raise VRegVerificationError(
                    f"Kernel {kernel_name!r}: undefined branch/BSSY target {bt!r} at insn {idx}"
                )
            tgt = int(labels[bt])
            if not (0 <= tgt < n):
                raise VRegVerificationError(
                    f"Kernel {kernel_name!r}: label {bt!r} index {tgt} out of bounds [0, {n})"
                )
            leaders.add(tgt)
            if not is_bssy and idx + 1 < n:
                leaders.add(idx + 1)
        elif is_exit and idx + 1 < n:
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
        is_predicated = (pg is not None) and (pg != PT)
        succs: list[int] = []
        if is_exit:
            if is_predicated and end + 1 < n:
                succs.append(start_to_bid[end + 1])
        elif bt is not None and not is_bssy:
            tgt_bid = start_to_bid[int(labels[bt])]
            succs.append(tgt_bid)
            if is_predicated and end + 1 < n:
                fall_bid = start_to_bid[end + 1]
                if fall_bid != tgt_bid:
                    succs.append(fall_bid)
        else:
            if end + 1 < n:
                succs.append(start_to_bid[end + 1])
        blocks.append(_CfgBlock(bid=bid, start=start, end=end, succs=tuple(succs)))
    return blocks, start_to_bid


def _extract_bsync_bar(op_or_mnem: str) -> int | None:
    s = op_or_mnem.strip().upper()
    if not s.startswith("BSYNC"):
        return None
    parts = s.split()
    for tok in parts[1:]:
        if tok.startswith("B") and tok[1:].isdigit():
            return int(tok[1:])
    return 0


def _check_bssy_bsync_balance(
    insns: Sequence[Any],
    labels: Mapping[str, int],
    blocks: Sequence[_CfgBlock],
    start_to_bid: Mapping[int, int],
    *,
    kernel_name: str,
) -> int:
    """Verify every ``BSSY target`` lands on a reachable ``BSYNC`` reconvergence point."""
    n = len(insns)
    if n == 0:
        return 0

    # Map each instruction index -> block id
    idx_to_bid: list[int] = [0] * n
    for b in blocks:
        for i in range(b.start, b.end + 1):
            idx_to_bid[i] = b.bid

    # Compute reachability between blocks
    num_b = len(blocks)
    reach: list[set[int]] = []
    for src in range(num_b):
        seen: set[int] = {src}
        stack = [src]
        while stack:
            cur = stack.pop()
            for nxt in blocks[cur].succs:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        reach.append(seen)

    pairs = 0
    for idx, insn in enumerate(insns):
        if not bool(getattr(insn, "is_bssy", False)):
            continue
        tgt_label = getattr(insn, "branch_target", None)
        if tgt_label is None or tgt_label not in labels:
            raise VRegVerificationError(
                f"Kernel {kernel_name!r}: BSSY at insn {idx} missing valid target label {tgt_label!r}"
            )
        tgt_idx = int(labels[tgt_label])
        tgt_bid = start_to_bid.get(tgt_idx, idx_to_bid[tgt_idx])
        src_bid = idx_to_bid[idx]
        if tgt_bid not in reach[src_bid]:
            raise VRegVerificationError(
                f"Kernel {kernel_name!r}: BSSY {tgt_label!r} at insn {idx} target block {tgt_bid} "
                f"is unreachable from BSSY block {src_bid}"
            )
        # NVIDIA SM120 SASS convention:
        #   - Standard: ``BSSY B<k>, L_reconv; ...; BSYNC B<k>; L_reconv: <next>``
        #     (BSYNC immediately precedes L_reconv at ``tgt_idx - 1``), OR
        #   - Alternate: ``BSSY B<k>, L_reconv; ...; L_reconv: BSYNC B<k>``
        #     (BSYNC sits inside the target block starting at ``tgt_idx``).
        tgt_block = blocks[tgt_bid]
        has_bsync = False
        if tgt_idx > 0:
            prev_op = str(getattr(insns[tgt_idx - 1], "op", getattr(insns[tgt_idx - 1], "mnemonic", "")))
            if _extract_bsync_bar(prev_op) is not None:
                has_bsync = True
        if not has_bsync:
            for j in range(tgt_idx, tgt_block.end + 1):
                op_name = str(getattr(insns[j], "op", getattr(insns[j], "mnemonic", "")))
                if _extract_bsync_bar(op_name) is not None:
                    has_bsync = True
                    break
        if not has_bsync:
            raise VRegVerificationError(
                f"Kernel {kernel_name!r}: BSSY {tgt_label!r} at insn {idx} has no matching "
                f"BSYNC at or immediately before reconvergence label {tgt_label!r} "
                f"(insn {tgt_idx}..{tgt_block.end})"
            )
        pairs += 1
    return pairs


def _check_vreg_alignment(prog: Any, *, kernel_name: str) -> int:
    """Verify bundle alignment & op-level width contracts on ``VRegProgram``."""
    bundles = getattr(prog, "_bundles", ())
    ubundles = getattr(prog, "_ubundles", ())
    bundle_by_id: dict[int, Any] = {int(b.id): b for b in bundles}
    checked = 0

    for b in bundles:
        w = int(b.width)
        a = int(b.align)
        if w not in (1, 2, 4) or a not in (1, 2, 4) or a < w or len(b.lanes) != w:
            raise VRegVerificationError(
                f"Kernel {kernel_name!r}: malformed VRegBundle {b!r} (width={w}, align={a})"
            )
        checked += 1

    for ub in ubundles:
        w = int(ub.width)
        a = int(ub.align)
        if w not in (1, 2, 4) or a not in (1, 2, 4) or a < w or len(ub.lanes) != w:
            raise VRegVerificationError(
                f"Kernel {kernel_name!r}: malformed VURegBundle {ub!r} (width={w}, align={a})"
            )
        checked += 1

    # Verify op-level vector width / 64-bit address bundle alignment on instructions
    for idx, insn in enumerate(getattr(prog, "_insns", ())):
        op = str(getattr(insn, "op", "")).upper()
        writes_r = getattr(insn, "writes_r", ())
        reads_r = getattr(insn, "reads_r", ())

        # 128-bit memory ops require a 4-register 4-aligned VRegBundle
        if ".B128" in op or ".128" in op:
            vec_regs = writes_r if op.startswith(("LDG", "LDS")) else reads_r
            if len(vec_regs) < 4:
                raise VRegVerificationError(
                    f"Kernel {kernel_name!r}: {op} at insn {idx} requires 4-reg bundle, "
                    f"got {len(vec_regs)} regs"
                )
            b_ids = {getattr(r, "bundle_id", None) for r in vec_regs[:4]}
            bid_chk: int | None
            if len(b_ids) != 1 or None in b_ids:
                # For STG.E.B128 reads_r = [addr_lo, addr_hi, val0, val1, val2, val3]
                tail_ids = {getattr(r, "bundle_id", None) for r in vec_regs[-4:]}
                if len(tail_ids) != 1 or None in tail_ids:
                    raise VRegVerificationError(
                        f"Kernel {kernel_name!r}: {op} at insn {idx} data operand is not "
                        f"a contiguous 4-aligned VRegBundle"
                    )
                bid_chk = next(iter(tail_ids))
            else:
                bid_chk = next(iter(b_ids))
            assert bid_chk is not None
            b_obj = bundle_by_id.get(int(bid_chk))
            if b_obj is None or int(b_obj.width) < 4 or int(b_obj.align) < 4:
                raise VRegVerificationError(
                    f"Kernel {kernel_name!r}: {op} at insn {idx} requires 4-reg 4-aligned "
                    f"VRegBundle, got {b_obj!r}"
                )

        # 64-bit address ops (LDG.E / STG.E / ATOM) require a 2-reg even-aligned address bundle
        if op.startswith(("LDG.E", "STG.E", "ATOM")):
            if len(reads_r) < 2:
                raise VRegVerificationError(
                    f"Kernel {kernel_name!r}: {op} at insn {idx} requires 2-reg 64-bit address bundle"
                )
            addr_bids = {getattr(r, "bundle_id", None) for r in reads_r[:2]}
            if len(addr_bids) != 1 or None in addr_bids:
                raise VRegVerificationError(
                    f"Kernel {kernel_name!r}: {op} at insn {idx} 64-bit address is not an "
                    f"even-aligned 2-reg VRegBundle"
                )
            addr_bid = next(iter(addr_bids))
            assert addr_bid is not None
            ab = bundle_by_id.get(int(addr_bid))
            if ab is None or int(ab.width) < 2 or int(ab.align) < 2:
                raise VRegVerificationError(
                    f"Kernel {kernel_name!r}: {op} at insn {idx} address bundle {ab!r} "
                    f"must have width>=2 and align>=2"
                )

    return checked


def _check_vreg_dominance(
    prog: Any,
    blocks: Sequence[_CfgBlock],
    *,
    kernel_name: str,
) -> None:
    """Forward CFG must-define dominance check on every read VReg / VPred / VUReg."""
    insns = getattr(prog, "_insns", ())
    if not insns or not blocks:
        return

    num_b = len(blocks)
    preds: list[list[int]] = [[] for _ in range(num_b)]
    for b in blocks:
        for s in b.succs:
            preds[s].append(b.bid)

    # Identify reachable blocks from entry (block 0)
    reachable: set[int] = {0}
    stack = [0]
    while stack:
        cur = stack.pop()
        for nxt in blocks[cur].succs:
            if nxt not in reachable:
                reachable.add(nxt)
                stack.append(nxt)

    def _insn_reads(insn: Any) -> set[tuple[str, int]]:
        out: set[tuple[str, int]] = set()
        for r in getattr(insn, "reads_r", ()):
            if not getattr(r, "is_zero", False):
                out.add(("r", int(r.id)))
        for u in getattr(insn, "reads_ur", ()):
            if not getattr(u, "is_zero", False):
                out.add(("ur", int(u.id)))
        for p in getattr(insn, "reads_p", ()):
            if not getattr(p, "is_true", False):
                out.add(("p", int(p.id)))
        pg = getattr(insn, "pred_guard", None)
        if pg is not None and not getattr(pg, "is_true", False):
            out.add(("p", int(pg.id)))
        return out

    def _insn_writes(insn: Any) -> set[tuple[str, int]]:
        out: set[tuple[str, int]] = set()
        for r in getattr(insn, "writes_r", ()):
            if not getattr(r, "is_zero", False):
                out.add(("r", int(r.id)))
        for u in getattr(insn, "writes_ur", ()):
            if not getattr(u, "is_zero", False):
                out.add(("ur", int(u.id)))
        for p in getattr(insn, "writes_p", ()):
            if not getattr(p, "is_true", False):
                out.add(("p", int(p.id)))
        return out

    # Collect universe of all defined keys for intersection initialization
    all_defs: set[tuple[str, int]] = set()
    block_gen: list[set[tuple[str, int]]] = [set() for _ in range(num_b)]
    for b in blocks:
        g: set[tuple[str, int]] = set()
        for i in range(b.start, b.end + 1):
            w = _insn_writes(insns[i])
            g |= w
            all_defs |= w
        block_gen[b.bid] = g

    # Fixed-point must-define intersection across reachable CFG edges
    def_in: list[set[tuple[str, int]]] = [
        set() if b.bid == 0 else set(all_defs) for b in blocks
    ]
    def_out: list[set[tuple[str, int]]] = [
        def_in[b.bid] | block_gen[b.bid] for b in blocks
    ]

    changed = True
    while changed:
        changed = False
        for b in blocks:
            if b.bid == 0 or b.bid not in reachable:
                continue
            r_preds = [p for p in preds[b.bid] if p in reachable]
            if not r_preds:
                new_in: set[tuple[str, int]] = set()
            else:
                new_in = set(def_out[r_preds[0]])
                for p in r_preds[1:]:
                    new_in &= def_out[p]
            new_out = new_in | block_gen[b.bid]
            if new_in != def_in[b.bid] or new_out != def_out[b.bid]:
                def_in[b.bid] = new_in
                def_out[b.bid] = new_out
                changed = True

    # Verify every read inside every reachable block is dominated by a definition
    for b in blocks:
        if b.bid not in reachable:
            continue
        cur_def = set(def_in[b.bid])
        for i in range(b.start, b.end + 1):
            insn = insns[i]
            reads = _insn_reads(insn)
            undef = reads - cur_def
            if undef:
                op_name = str(getattr(insn, "op", "?"))
                fmt = ", ".join(f"%{k}{vid}" for k, vid in sorted(undef))
                raise VRegVerificationError(
                    f"Kernel {kernel_name!r}: CFG dominance violation at insn {i} ({op_name}): "
                    f"reads undefined virtual register(s) [{fmt}] not dominated along all paths from entry"
                )
            cur_def |= _insn_writes(insn)


def verify_vreg_program(prog: Any) -> VRegVerificationReport:
    """Mandatory static verifier for ``VRegProgram`` (CFG dominance, alignment, BSSY/BSYNC)."""
    kernel_name = str(getattr(prog, "name", "<anon>"))
    insns = getattr(prog, "_insns", ())
    labels = getattr(prog, "_labels", {})
    if not insns:
        raise VRegVerificationError(f"Kernel {kernel_name!r} has no instructions")

    blocks, start_to_bid = _build_insn_cfg(insns, labels, kernel_name=kernel_name)
    checked_bundles = _check_vreg_alignment(prog, kernel_name=kernel_name)
    num_bssy_pairs = _check_bssy_bsync_balance(
        insns, labels, blocks, start_to_bid, kernel_name=kernel_name
    )
    _check_vreg_dominance(prog, blocks, kernel_name=kernel_name)

    return VRegVerificationReport(
        kernel_name=kernel_name,
        num_insns=len(insns),
        num_blocks=len(blocks),
        num_bssy_pairs=num_bssy_pairs,
        checked_bundles=checked_bundles,
    )


# ============================================================================
# 4. Static SASS Scoreboard / Barrier Hazard Verifier (verify_sasser_hazards)
# ============================================================================


@dataclass(frozen=True)
class SasserHazardReport:
    """Summary emitted by ``verify_sasser_hazards`` on a scheduled SASS stream."""

    kernel_name: str
    num_insns: int
    num_blocks: int
    num_async_producers: int
    num_bssy_pairs: int


def _phys_keys(
    regs: Sequence[int], uregs: Sequence[int], preds: Sequence[int]
) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for r in regs:
        if r != RZ:
            out.append(("R", int(r)))
    for u in uregs:
        if u != URZ:
            out.append(("UR", int(u)))
    for p in preds:
        if p != PT:
            out.append(("P", int(p) & 0x7))
    return out


def verify_sasser_hazards(
    program_or_insns: Any,
    *,
    labels: Mapping[str, int] | None = None,
    name: str | None = None,
) -> SasserHazardReport:
    """Verify scoreboard RAW/WAW/WAR barrier safety & BSSY balance on scheduled SASS.

    Accepts either a ``SasserProgram`` or a scheduled ``Sequence[EncodedInsn]`` plus
    optional ``labels`` / ``name``.
    """
    if hasattr(program_or_insns, "_insns") and hasattr(program_or_insns, "_labels"):
        insns: Sequence[EncodedInsn] = program_or_insns._insns
        eff_labels: Mapping[str, int] = (
            labels if labels is not None else program_or_insns._labels
        )
        kernel_name = name or str(getattr(program_or_insns, "name", "<sasser>"))
    else:
        insns = program_or_insns
        eff_labels = labels or {}
        kernel_name = name or "<sasser>"

    if not insns:
        raise VRegVerificationError(f"SasserProgram {kernel_name!r} has no instructions")

    blocks, start_to_bid = _build_insn_cfg(insns, eff_labels, kernel_name=kernel_name)
    num_bssy_pairs = _check_bssy_bsync_balance(
        insns, eff_labels, blocks, start_to_bid, kernel_name=kernel_name
    )

    num_b = len(blocks)
    preds: list[list[int]] = [[] for _ in range(num_b)]
    for b in blocks:
        for s in b.succs:
            preds[s].append(b.bid)

    # Forward may-be-pending barrier state per block entry and per CFG edge (src -> dst):
    # (res_kind, res_idx, bar_slot)
    wr_in: list[set[tuple[str, int, int]]] = [set() for _ in range(num_b)]
    rd_in: list[set[tuple[str, int, int]]] = [set() for _ in range(num_b)]
    edge_wr: dict[tuple[int, int], set[tuple[str, int, int]]] = {}
    edge_rd: dict[tuple[int, int], set[tuple[str, int, int]]] = {}

    def _step_block(
        b: _CfgBlock,
        init_wr: set[tuple[str, int, int]],
        init_rd: set[tuple[str, int, int]],
        *,
        check_errors: bool,
    ) -> tuple[
        dict[int, set[tuple[str, int, int]]],
        dict[int, set[tuple[str, int, int]]],
        int,
    ]:
        cur_wr = set(init_wr)
        cur_rd = set(init_rd)
        async_count = 0
        last_eff_wr = cur_wr
        last_eff_rd = cur_rd

        for i in range(b.start, b.end + 1):
            insn = insns[i]
            sched = insn.sched
            wait_mask = int(sched.wait_mask)
            is_uncond = insn.pred_guard == PT

            # Effective remaining pending sets AFTER this instruction's wait_mask
            eff_wr = {
                item for item in cur_wr if ((wait_mask >> item[2]) & 1) == 0
            }
            eff_rd = {
                item for item in cur_rd if ((wait_mask >> item[2]) & 1) == 0
            }
            last_eff_wr = eff_wr
            last_eff_rd = eff_rd

            read_keys = _phys_keys(insn.reads_r, insn.reads_ur, insn.reads_p)
            write_keys = _phys_keys(insn.writes_r, insn.writes_ur, insn.writes_p)

            if check_errors:
                for rk in read_keys:
                    unwaited = [bar for (k, r, bar) in eff_wr if k == rk[0] and r == rk[1]]
                    if unwaited:
                        raise VRegVerificationError(
                            f"Kernel {kernel_name!r}: RAW scoreboard hazard at insn {i} "
                            f"({insn.mnemonic}): reads {rk[0]}{rk[1]} while async write "
                            f"barrier(s) {sorted(set(unwaited))} not waited "
                            f"(wait_mask=0x{wait_mask:02x})"
                        )
                for wk in write_keys:
                    unwaited_w = [bar for (k, r, bar) in eff_wr if k == wk[0] and r == wk[1]]
                    if unwaited_w:
                        raise VRegVerificationError(
                            f"Kernel {kernel_name!r}: WAW scoreboard hazard at insn {i} "
                            f"({insn.mnemonic}): overwrites {wk[0]}{wk[1]} while async write "
                            f"barrier(s) {sorted(set(unwaited_w))} not waited "
                            f"(wait_mask=0x{wait_mask:02x})"
                        )
                    unwaited_r = [bar for (k, r, bar) in eff_rd if k == wk[0] and r == wk[1]]
                    if unwaited_r:
                        raise VRegVerificationError(
                            f"Kernel {kernel_name!r}: WAR scoreboard hazard at insn {i} "
                            f"({insn.mnemonic}): overwrites {wk[0]}{wk[1]} while async read "
                            f"barrier(s) {sorted(set(unwaited_r))} not waited "
                            f"(wait_mask=0x{wait_mask:02x})"
                        )

            # Unconditional waits permanently retire barriers; predicated waits do NOT
            # retire barriers on fall-through lanes.
            if is_uncond:
                cur_wr = eff_wr
                cur_rd = eff_rd

            # Track new async producers
            if insn.latency_class in (LatencyClass.VAR_MEM_LD, LatencyClass.VAR_SPECIAL):
                if write_keys:
                    async_count += 1
                    if not (0 <= int(sched.wr_bar) <= 5):
                        if check_errors:
                            raise VRegVerificationError(
                                f"Kernel {kernel_name!r}: async producer at insn {i} "
                                f"({insn.mnemonic}) writes {write_keys} with invalid "
                                f"wr_bar={sched.wr_bar} (must be 0..5)"
                            )
                    else:
                        for wk in write_keys:
                            cur_wr.add((wk[0], wk[1], int(sched.wr_bar)))
                if insn.latency_class == LatencyClass.VAR_MEM_LD and read_keys:
                    if 0 <= int(sched.rd_bar) <= 5:
                        for rk in read_keys:
                            cur_rd.add((rk[0], rk[1], int(sched.rd_bar)))
            elif insn.latency_class == LatencyClass.VAR_MEM_ST and read_keys:
                async_count += 1
                if 0 <= int(sched.rd_bar) <= 5:
                    for rk in read_keys:
                        cur_rd.add((rk[0], rk[1], int(sched.rd_bar)))

        # Compute exact per-successor edge states:
        # On a predicated branch ``@P BRA tgt``, threads taking ``tgt`` DID execute
        # ``BRA``'s ``wait_mask`` (retiring barriers -> last_eff_*), whereas fall-through
        # threads skipped ``BRA`` (keeping unretired cur_*).
        last_insn = insns[b.end]
        is_pred_bra = (
            last_insn.branch_target is not None
            and not last_insn.is_bssy
            and last_insn.pred_guard != PT
        )
        taken_bid = (
            start_to_bid[int(eff_labels[last_insn.branch_target])]
            if is_pred_bra and last_insn.branch_target is not None
            else -1
        )
        out_wr_map: dict[int, set[tuple[str, int, int]]] = {}
        out_rd_map: dict[int, set[tuple[str, int, int]]] = {}
        for s in b.succs:
            if is_pred_bra and s == taken_bid:
                out_wr_map[s] = set(last_eff_wr)
                out_rd_map[s] = set(last_eff_rd)
            else:
                out_wr_map[s] = set(cur_wr)
                out_rd_map[s] = set(cur_rd)
        return out_wr_map, out_rd_map, async_count

    # Fixed-point forward may-be-pending propagation
    changed = True
    while changed:
        changed = False
        for b in blocks:
            new_wr_in: set[tuple[str, int, int]] = set()
            new_rd_in: set[tuple[str, int, int]] = set()
            for p in preds[b.bid]:
                new_wr_in |= edge_wr.get((p, b.bid), set())
                new_rd_in |= edge_rd.get((p, b.bid), set())
            out_wr_map, out_rd_map, _ = _step_block(
                b, new_wr_in, new_rd_in, check_errors=False
            )
            if new_wr_in != wr_in[b.bid] or new_rd_in != rd_in[b.bid]:
                wr_in[b.bid] = new_wr_in
                rd_in[b.bid] = new_rd_in
                changed = True
            for s, s_wr in out_wr_map.items():
                s_rd = out_rd_map[s]
                if edge_wr.get((b.bid, s)) != s_wr or edge_rd.get((b.bid, s)) != s_rd:
                    edge_wr[(b.bid, s)] = s_wr
                    edge_rd[(b.bid, s)] = s_rd
                    changed = True

    # Final verification pass over all reachable blocks
    reachable: set[int] = {0}
    stack = [0]
    while stack:
        cur = stack.pop()
        for nxt in blocks[cur].succs:
            if nxt not in reachable:
                reachable.add(nxt)
                stack.append(nxt)

    total_async = 0
    for b in blocks:
        if b.bid not in reachable:
            continue
        _, _, cnt = _step_block(b, wr_in[b.bid], rd_in[b.bid], check_errors=True)
        total_async += cnt

    return SasserHazardReport(
        kernel_name=kernel_name,
        num_insns=len(insns),
        num_blocks=len(blocks),
        num_async_producers=total_async,
        num_bssy_pairs=num_bssy_pairs,
    )


__all__ = [
    "KernelLaunchContract",
    "KernelLaunchContractError",
    "SasserHazardReport",
    "VRegVerificationError",
    "VRegVerificationReport",
    "verify_sasser_hazards",
    "verify_vreg_program",
]
