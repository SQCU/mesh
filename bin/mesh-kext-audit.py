#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Static safety & ABI verifier for EL1 XNU-linked kexts (mesh-uk.kext).

Enforces invariants K1-K10 from design/SPEC-mesh-uk-el1-safety.md before any
EL1 binary may be deployed to a headless M6 canary pair. Zero numpy dependency.
"""

from __future__ import annotations

import argparse
import os
import plistlib
import re
import subprocess
import sys
from pathlib import Path


PRIVATE_APPLE_CLASSES = (
    "IOThunderbolt",
    "IOSurfaceSharedEvent",
    "IOGPU",
    "AppleThunderbolt",
    "AppleGen3DART",
)

BANNED_SYNC_CALLS = (
    "activateSynchronous",
    "deactivateSynchronous",
    "dispatchSync",
    "dispatchBlockSync",
    "dispatchWait",
    "scheduleTerminatePhase2",
    "waitToBecomeTerminateThread",
    "panic(",
    "PE_enter_debugger",
)

BOOT_FORBIDDEN_TOKENS = (
    "IOThunderboltTransmitQueue",
    "IOThunderboltReceiveQueue",
    "IOThunderboltPath",
    "IOThunderboltProtocolListener",
    "IODMACommand",
    "IOSurfaceSharedEvent",
    "prepare(",
    "setProperty(",
)


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def extract_function_body(src: str, func_pattern: str) -> list[tuple[str, str]]:
    """Extract (signature, body) pairs for matching C++ function definitions."""
    out: list[tuple[str, str]] = []
    for m in re.finditer(func_pattern, src):
        brace_pos = src.find("{", m.end() - 1)
        if brace_pos < 0:
            continue
        depth = 0
        end = brace_pos
        for idx in range(brace_pos, len(src)):
            ch = src[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = idx
                    break
        out.append((m.group(0).strip(), src[brace_pos : end + 1]))
    return out


def audit_source(path: Path, *, allow_el0_mmio: bool = False) -> list[str]:
    raw = path.read_text(encoding="utf-8")
    src = strip_comments(raw)
    viols: list[str] = []

    # K1: start() and probe() MUST stay dormant (zero hardware/DMA/Thunderbolt calls).
    for fn_name in ("start", "probe"):
        bodies = extract_function_body(
            src, rf"[A-Za-z_][A-Za-z0-9_:*&\s]+::\s*{fn_name}\s*\([^)]*\)[^{{;]*\{{"
        )
        for sig, body in bodies:
            # Allow userclient start/stop only if not matching IOResources? No: even UC start must be passive!
            for tok in BOOT_FORBIDDEN_TOKENS:
                if tok in body:
                    viols.append(
                        f"K1[{path.name}]: forbidden boot-time hardware/DMA token '{tok}' inside {sig}"
                    )

    # K2: Ban synchronous/deadlock-prone calls & foreign Thunderbolt closeGate().
    for banned in BANNED_SYNC_CALLS:
        if banned in src:
            viols.append(f"K2[{path.name}]: banned blocking/panic API '{banned}' found")

    # Allow closeGate() ONLY when immediately bracketing completeAllCommands() on an
    # IOThunderbolt*Queue (verified against KDK 26B131: completeAllCommands does not
    # acquire the workloop gate internally, whereas allocate/start/stop/shutdown/deallocate do).
    bracketed_complete_re = re.compile(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*->\s*closeGate\s*\(\s*\)\s*;\s*"
        r"\1\s*->\s*completeAllCommands\s*\([^)]*\)\s*;\s*"
        r"\1\s*->\s*openGate\s*\(\s*\)\s*;"
    )
    src_no_bracketed_cg = bracketed_complete_re.sub("", src)
    if re.search(r"->\s*closeGate\s*\(", src_no_bracketed_cg) and re.search(r"Thunderbolt", src):
        viols.append(
            f"K2[{path.name}]: calling closeGate() on Thunderbolt object outside immediate completeAllCommands() bracket risks IOServiceTerminateThread deadlock"
        )

    # Check no terminate() or IOKit blocking call strictly between IOLockLock and IOLockUnlock.
    for m in re.finditer(r"\bIOLockLock\s*\([^)]*\)\s*;([\s\S]*?)(?:\bIOLockUnlock\s*\([^)]*\)\s*;|\Z)", src):
        locked_region = m.group(1)
        if re.search(r"\bterminate\s*\(", locked_region):
            viols.append(f"K2[{path.name}]: terminate() invoked while holding IOLockLock")
        if re.search(
            r"\b(IOSleep|IODelay|withController|serviceMatching|getMatchingServices|closeGate|openGate|allocate|deallocate|shutdown|completeAllCommands)\s*\(",
            locked_region,
        ):
            viols.append(f"K2[{path.name}]: blocking/IOKit call invoked while holding leaf IOLockLock")

    # K3: Every while/for loop in EL1 must carry a bounded iteration or deadline check.
    for m in re.finditer(r"\bwhile\s*\(([^)]*)\)\s*\{", src):
        cond = m.group(1).strip()
        if cond in ("1", "true", "TRUE"):
            body_start = m.end() - 1
            depth, end = 0, body_start
            for idx in range(body_start, len(src)):
                if src[idx] == "{":
                    depth += 1
                elif src[idx] == "}":
                    depth -= 1
                    if depth == 0:
                        end = idx
                        break
            body = src[body_start : end + 1]
            if not re.search(r"(mach_absolute_time|deadline|max_iter|budget|break)", body):
                viols.append(
                    f"K3[{path.name}]: unbounded while({cond}) loop without deadline or iteration bound"
                )
        elif not re.search(r"(<|<=|>|>=|!=|deadline|budget|iter|limit|retry|timeout|next)", cond):
            viols.append(
                f"K3[{path.name}]: potentially unbounded while({cond}) loop lacks explicit bound"
            )

    for m in re.finditer(r"\bIOSleep\s*\(\s*(\d+)\s*\)", src):
        if int(m.group(1)) > 10:
            viols.append(f"K3[{path.name}]: IOSleep({m.group(1)} ms) exceeds 10 ms EL1 bound")

    # K4: Quiesce-before-unmap & DART safety.
    uses_tb_queue = (
        "IOThunderboltTransmitQueue" in src or "IOThunderboltReceiveQueue" in src
    )
    if uses_tb_queue and "setPanicOnDoubleBuffer(false)" not in src:
        viols.append(
            f"K4[{path.name}]: IOThunderbolt*Queue used without explicit setPanicOnDoubleBuffer(false)"
        )
    if ("clearMemoryDescriptor" in src or "->complete(" in src) and uses_tb_queue:
        for kw in ("stop(", "completeAllCommands(", "shutdown(", "deallocate("):
            if kw not in src:
                viols.append(
                    f"K4[{path.name}]: DART/memory unmap present without mandatory quiesce step '{kw}'"
                )
    if not allow_el0_mmio and "copyDeviceMemory" in src and "createMappingInTask" in src:
        viols.append(
            f"K4[{path.name}]: mapping raw NHI device MMIO into EL0 (copyDeviceMemory + createMappingInTask) is disabled by default"
        )
    if "copyDeviceMemory" in src and "clientMemoryForType" in src:
        if "removeMappingForDescriptor(" not in src:
            viols.append(
                f"K4[{path.name}]: EL0 NHI MMIO mapping via clientMemoryForType() requires removeMappingForDescriptor() revocation before ring teardown and DART unmap"
            )
        if "kIOMapInhibitCache" not in src:
            viols.append(
                f"K4[{path.name}]: EL0 NHI MMIO mapping via copyDeviceMemory() requires kIOMapInhibitCache"
            )

    # K5: No virtual method declarations on private opaque Apple classes (arm64e PAC safety).
    for cls_prefix in PRIVATE_APPLE_CLASSES:
        for m in re.finditer(
            rf"\b(?:class|struct)\s+{cls_prefix}[A-Za-z0-9_]*\b[^{{;]*\{{", src
        ):
            brace = m.end() - 1
            depth, end = 0, brace
            for idx in range(brace, len(src)):
                if src[idx] == "{":
                    depth += 1
                elif src[idx] == "}":
                    depth -= 1
                    if depth == 0:
                        end = idx
                        break
            cls_body = src[brace : end + 1]
            if re.search(r"\bvirtual\b", cls_body):
                viols.append(
                    f"K5[{path.name}]: 'virtual' declaration inside private Apple class '{m.group(0).strip()}' risks arm64e PAC panic; use direct non-virtual qualified symbols"
                )

    # K6: Explicit OS build allowlist check required in service implementation.
    if "IOService" in src and "start(" in src:
        if not re.search(r"(osversion|MESH_UK_ALLOWED_BUILD|checkAllowedOSBuild)", src):
            viols.append(
                f"K6[{path.name}]: missing OS build allowlist check (osversion / checkAllowedOSBuild) in IOService"
            )

    # K7: Any IOUserClient subclass MUST override clientDied() for SIGKILL-safe teardown,
    # and if it registers async IOSurfaceSharedEvent callbacks it MUST free locks in free(), not stop().
    if re.search(r"public\s+IOUserClient\b", src):
        if not re.search(r"\bclientDied\s*\(", src):
            viols.append(
                f"K7[{path.name}]: IOUserClient subclass missing clientDied() override for SIGKILL-safe quiesce"
            )
        if "notifyListener(" in src:
            for sig, body in extract_function_body(
                src, r"[A-Za-z_][A-Za-z0-9_:*&\s]+UserClient::\s*stop\s*\([^)]*\)[^{;]*\{"
            ):
                if "IOLockFree(" in body:
                    viols.append(
                        f"K7[{path.name}]: UserClient frees IOLock in stop() while using async notifyListener(); free lock in free() instead"
                    )

    # K9: Forbid IOThunderboltController::copyMapper() (returns IOThunderboltMultiMapper, which
    # overwrites outAddr across per-ring AppleGen3DARTs and panics in IODARTMapper::_iovmFreeDMACommand).
    if re.search(r"IOThunderboltController::\s*copyMapper|__ZN23IOThunderboltController10copyMapperEv", src):
        viols.append(
            f"K9[{path.name}]: forbidden IOThunderboltController::copyMapper() (IOThunderboltMultiMapper IOVA mismatch hazard); bind a single per-ring IODARTMapper (mapper-acio*-tx-2) instead"
        )

    # K10: Stage 2 NHI ring gate hygiene & teardown ordering in quiesceSession().
    if uses_tb_queue:
        # Every completeAllCommands() call must be strictly bracketed by closeGate()/openGate().
        if re.search(r"->\s*completeAllCommands\s*\(", src_no_bracketed_cg):
            viols.append(
                f"K10[{path.name}]: completeAllCommands() called without immediate closeGate()/openGate() bracket on same queue"
            )
        q_bodies = extract_function_body(
            src, r"[A-Za-z_][A-Za-z0-9_:*&\s]+::\s*quiesceSession\s*\([^)]*\)[^{;]*\{"
        )
        if not q_bodies:
            viols.append(
                f"K10[{path.name}]: IOThunderbolt*Queue used without quiesceSession() teardown path"
            )
        for sig, body in q_bodies:
            ring_pos = -1
            for tok in ("releaseRingsLockedSafe(", "->deallocate("):
                pos = body.find(tok)
                if pos >= 0 and (ring_pos < 0 or pos < ring_pos):
                    ring_pos = pos
            if ring_pos < 0:
                viols.append(
                    f"K10[{path.name}]: {sig} does not quiesce/deallocate IOThunderbolt*Queue rings"
                )
            unpin_pos = body.find("unpinBufferLockedSafe(")
            arena_unpin_pos = body.find("unpinArenaLockedSafe(")
            if ring_pos >= 0 and unpin_pos >= 0 and ring_pos > unpin_pos:
                viols.append(
                    f"K10[{path.name}]: {sig} unpins DART buffers before quiescing/deallocating NHI rings"
                )
            if ring_pos >= 0 and arena_unpin_pos >= 0 and ring_pos > arena_unpin_pos:
                viols.append(
                    f"K10[{path.name}]: {sig} unpins DART arena before quiescing/deallocating NHI rings"
                )
            if "copyDeviceMemory" in src and "clientMemoryForType" in src:
                rev_pos = body.find("releaseDirectMappingsLockedSafe(")
                if rev_pos < 0:
                    rev_pos = body.find("removeMappingForDescriptor(")
                if rev_pos < 0:
                    viols.append(
                        f"K10[{path.name}]: {sig} does not revoke EL0 ring/MMIO mappings before stopping NHI rings"
                    )
                elif ring_pos >= 0 and rev_pos > ring_pos:
                    viols.append(
                        f"K10[{path.name}]: {sig} revokes EL0 ring/MMIO mappings AFTER stopping NHI rings (must revoke first)"
                    )

    return viols


def audit_info_plist(plist_path: Path) -> list[str]:
    viols: list[str] = []
    with plist_path.open("rb") as fh:
        pl = plistlib.load(fh)
    pers = pl.get("IOKitPersonalities", {})
    if not pers:
        viols.append(f"K1[{plist_path.name}]: IOKitPersonalities empty")
    for name, cfg in pers.items():
        prov = cfg.get("IOProviderClass", "")
        if prov != "IOResources":
            viols.append(
                f"K1[{plist_path.name}]: personality '{name}' matches '{prov}' instead of 'IOResources' (boot-loop hazard)"
            )
    libs = pl.get("OSBundleLibraries", {})
    for forbidden_dep in ("com.apple.driver.AppleThunderboltRDMA", "com.apple.iokit.IORDMAFamily"):
        if forbidden_dep in libs:
            viols.append(
                f"K8[{plist_path.name}]: unexpected dependency on '{forbidden_dep}' in direct-NHI EL1 kext"
            )
    return viols


def audit_binary(
    macho_path: Path, reference_bins: list[Path], own_classes: set[str] | None = None
) -> list[str]:
    viols: list[str] = []
    if not macho_path.exists():
        return [f"K5[{macho_path}]: Mach-O binary does not exist"]

    # Check undefined symbols against reference KDK/BootKC binaries (if provided).
    undef = subprocess.check_output(
        ["nm", "-u", "-arch", "arm64e", str(macho_path)], text=True
    ).splitlines()
    undef_syms = {line.strip().split()[-1] for line in undef if line.strip()}

    # Verify no forbidden blocking symbols and no missing self-class definitions in final linked binary.
    dem_undef = subprocess.check_output(
        ["c++filt"], input="\n".join(sorted(undef_syms)), text=True
    ).splitlines()
    for sym, d in zip(sorted(undef_syms), dem_undef):
        for banned in BANNED_SYNC_CALLS:
            tok = banned.rstrip("(")
            if tok in d:
                viols.append(f"K2[{macho_path.name}]: linked undefined banned symbol '{d}'")
        if own_classes:
            for cls in own_classes:
                if d.startswith(f"{cls}::"):
                    viols.append(
                        f"K5[{macho_path.name}]: undefined self-class method '{d}' ({sym}) will fail AuxKC link"
                    )

    if reference_bins:
        exported: set[str] = set()
        for ref in reference_bins:
            if not ref.exists():
                continue
            out = subprocess.check_output(
                ["nm", "-g", "-arch", "arm64e", str(ref)], text=True
            )
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 3 and parts[1] in ("T", "S", "D", "B"):
                    exported.add(parts[2])
        # Every private Apple C++ symbol imported must exist verbatim in target build exports.
        for sym, dem in zip(sorted(undef_syms), dem_undef):
            if any(dem.startswith(p) or f" {p}" in dem for p in PRIVATE_APPLE_CLASSES):
                if sym not in exported:
                    viols.append(
                        f"K5[{macho_path.name}]: private symbol '{dem}' ({sym}) NOT found in target KDK exports"
                    )

    return viols


def main() -> int:
    ap = argparse.ArgumentParser(description="Static safety & ABI verifier for EL1 kexts")
    ap.add_argument("--sources", nargs="*", default=[], help="C/C++/header source files to audit")
    ap.add_argument("--plist", default=None, help="Info.plist to audit")
    ap.add_argument("--binary", default=None, help="Compiled arm64e kext Mach-O binary to audit")
    ap.add_argument(
        "--kdk-refs",
        nargs="*",
        default=[],
        help="Reference target-build KDK binaries (IOThunderboltFamily, IOSurface) for symbol verification",
    )
    ap.add_argument("--allow-el0-mmio", action="store_true", help="Permit EL0 NHI MMIO mapping")
    args = ap.parse_args()

    violations: list[str] = []
    own_classes: set[str] = set()
    for s in args.sources:
        p = Path(s)
        violations.extend(audit_source(p, allow_el0_mmio=args.allow_el0_mmio))
        src_clean = strip_comments(p.read_text(encoding="utf-8"))
        for m in re.finditer(r"\bOSDeclareDefaultStructors\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", src_clean):
            own_classes.add(m.group(1))
    if args.plist:
        violations.extend(audit_info_plist(Path(args.plist)))
    if args.binary:
        violations.extend(
            audit_binary(Path(args.binary), [Path(r) for r in args.kdk_refs], own_classes=own_classes)
        )

    if violations:
        print(f"MESH-KEXT-AUDIT FAILED ({len(violations)} violation(s)):", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 2

    print("MESH-KEXT-AUDIT PASSED (K1-K10 verified, 0 violations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
