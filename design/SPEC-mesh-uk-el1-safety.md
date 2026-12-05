# EL1 Direct-NHI Unikernel (`mesh-uk.kext`) Safety, Static Analysis & Headless M6 Canary Specification

Date: 2026-12-04  
Contract: Follows [`AGENTS.md`](../AGENTS.md) (*"Accessibility is required. Inaccessibility is contractually forbidden"*) and prevents every observed failure mode from [`RDMA-KERNEL-RECOVERY.md`](RDMA-KERNEL-RECOVERY.md).

## 1. Failure Modes Prevented by Construction

Static binary analysis of `KDK_27.2.1_26B131` (`IOThunderboltFamily`, `IOSurface`, `AppleThunderboltRDMA`) plus prior live cluster incidents identifies **5 concrete kernel hazards** that can wedge or unboot a headless Apple Silicon node:

| Hazard | Root Mechanism | Mandatory Structural Elimination |
|---|---|---|
| **H1. Boot-loop / Unbootable AuxKC** | Panic inside `start()`/`probe()` during early boot before `sshd` + Tailscale come up. | Match **`IOResources` only**; `start()` stays **100% dormant** (zero Thunderbolt/DMA/DART/IOSurface calls). Hardware touches happen ONLY after explicit post-boot root `IOUserClient` open. Any crash during testing reboots cleanly to dormant + SSH reachable. |
| **H2. `deallocPD ↔ IOServiceTerminateThread` Deadlock** | Holding an `IOThunderboltController` workloop gate while invoking synchronous `terminate()` / `scheduleTerminatePhase2()` / `*Synchronous()` ([RDMA-KERNEL-RECOVERY.md](RDMA-KERNEL-RECOVERY.md#L112-L129)). | Private `IOWorkLoop` strictly separated from `IOThunderboltController`; leaf `IOLock` NEVER held across IOKit calls; **hard static ban** on `activateSynchronous`, `deactivateSynchronous`, `dispatchSync`, `dispatchWait`, `scheduleTerminatePhase2`, and foreign `closeGate()`. |
| **H3. Unbounded EL1 Spin / Watchdog Reset** | Busy-polling `IOSurfaceSharedEvent::getSignalPointer()` or NHI rings in EL1 without a deadline, starving `watchdogd` (`wdog,reset_in_1`). | Event-driven `IOSurfaceSharedEvent::notifyListener(...)` + `IOThunderboltReceiveQueue` callbacks; any micro-spin capped at `<= 2048` iters AND `<= 50 µs` via `mach_absolute_time()`; all `externalMethod` calls bounded `<= 500 ms` (`kIOReturnTimeout`). |
| **H4. DART `InvalidSTE` UAF & `SIGKILL` Teardown Race** | Completing/unmapping `IOMemoryDescriptor`/`IODMACommand` while NHI hardware descriptors still reference IOVAs, or `SIGKILL` (`clientDied()`) hitting active EL0 doorbell mappings (`tbt_post_recv+512`). | Strict 6-phase monotonic teardown state machine (below); explicit `setPanicOnDoubleBuffer(false)`; `clientDied()` runs the exact same quiesce FSM before releasing wired kernel descriptors; **no EL0 MMIO BAR mapping** in Stages 0–2 (EL1 owns all NHI doorbells). |
| **H5. `arm64e` PAC Vtable Skew Across macOS Builds** | Declaring fake `virtual` headers for private Apple C++ classes (`IOThunderboltTransmitQueue`, `IOSurfaceSharedEvent`): a 1-slot shift or type mismatch traps `blraa` PAC authentication immediately on boot/call. | Binary audit proved `IOThunderboltTransmitQueue`, `IOThunderboltReceiveQueue`, and `IOSurfaceSharedEvent` (`__OSFinalClass`) have **zero subclasses** and export all methods as **direct non-virtual `T` symbols**. Call exclusively via **direct non-virtual qualified symbols (`bl`)** verified against the target build's KDK export table, plus a runtime `kern.osversion` allowlist gate (`26B131` only during M6 canary). |

## 2. Six-Phase Monotonic Teardown State Machine

```mermaid
stateDiagram-v2
    [*] --> DORMANT : start() on IOResources (0 HW calls)
    DORMANT --> LIVE : Root IOUserClient arm + build check OK
    LIVE --> DRAINING : Close / clientDied() / DART fault / timeout
    DRAINING --> HW_STOPPED : Unregister IOSurfaceSharedEventListener; txQ/rxQ->stop() + completeAllCommands(Aborted) + shutdown()
    HW_STOPPED --> PATH_DOWN : txQ/rxQ->deallocate(); async path->deactivate(false) + deallocate()
    PATH_DOWN --> DART_UNMAPPED : IODMACommand::clearMemoryDescriptor(); IOMemoryDescriptor::complete()
    DART_UNMAPPED --> DORMANT : Release IOSurfaceSharedEvent + Controller refs
```

**Invariant:** `DART_UNMAPPED` is unreachable unless `HW_STOPPED` (`!isStarted() && isShutdown()`) AND `PATH_DOWN` have completed. If `txQ->stop()` / `rxQ->stop()` fails to quiesce within `250 ms`, the state machine transitions to `FAULT_QUARANTINED` (retaining wired `IOMemoryDescriptor`s intentionally until reboot rather than risking a live DART `InvalidSTE` panic).

## 3. Automated Static Verifier (`bin/mesh-kext-audit.py`)

Every EL1 kext source, `Info.plist`, and compiled `arm64e` Mach-O MUST pass `bin/mesh-kext-audit.py` (`exit 0`) before deployment to any machine:

- **K1:** `Info.plist` matches `IOResources` only; `start()`/`probe()` contain zero Thunderbolt/DMA/DART/IOSurface/property calls.
- **K2:** Zero occurrences (source or linked binary) of `activateSynchronous`, `deactivateSynchronous`, `dispatchSync`, `dispatchBlockSync`, `dispatchWait`, `scheduleTerminatePhase2`, `panic(`, foreign `closeGate()`, or `terminate()` under `IOLockLock`.
- **K3:** Every EL1 loop has an explicit iteration/deadline bound; no `IOSleep(>10 ms)`.
- **K4:** Explicit `setPanicOnDoubleBuffer(false)` when using `IOThunderbolt*Queue`; DART/memory unmap requires `stop`/`completeAllCommands`/`shutdown`/`deallocate`; EL0 raw NHI MMIO mapping blocked by default.
- **K5:** Zero `virtual` declarations in private Apple forward classes; 100% of imported private `_ZN...` symbols exist verbatim in the target OS build's KDK export table.
- **K6:** Runtime `osversion` allowlist gate present in `IOService`.
- **K7:** Every `IOUserClient` overrides `clientDied()` for `SIGKILL`-safe quiesce.
- **K8:** Zero accidental dependency on `AppleThunderboltRDMA` or `IORDMAFamily`.

## 4. Conservative Pairwise Canary Ladder (Headless M6 Pair `m6v3 ↔ m6v5` ONLY)

**Hard boundary:** Zero deployment to any M5 Ultra Studio, M4 Pro Mini, or interactive workstation until **Stage 3 passes with zero panics, zero leaked rings, and clean `shutdown -r now` (< 30 s SSH recovery)**.

| Stage | Scope on `m6v3 ↔ m6v5` | What Is Exercised | Pass Gate Before Next Stage |
|---|---|---|---|
| **Stage 0 (Dormant Probe)** | Single node `m6v3` only | Load `MeshUKProbe.kext` (dormant at boot), open `IOUserClient`, read `osversion` + enumerate 3 `IOThunderboltController`s + `copyMapper()` read-only, close + `SIGKILL` test + `shutdown -r now`. | Clean boot, SSH `< 30 s`, 0 leaks, `clientDied()` clean. |
| **Stage 1 (Local Event + DART Loop)** | Single node `m6v3` only | Retain `MTLSharedEvent` (`IOSurfaceSharedEvent::retainFromTask`), bind `notifyListener`, signal from Metal GPU shader, verify EL1 callback fires and calls `signalCompleted` on `rxEvent`; pin/unpin `MTLBuffer` via `IODMACommand` + `SIGKILL` stress (100 cycles). | 100/100 `SIGKILL` cycles clean, 0 DART faults, clean reboot. |
| **Stage 2 (Pairwise TX/RX Ring Ping-Pong)** | Pair `m6v3 ↔ m6v5` (`p0 ↔ p0`) | Allocate 1 `IOThunderboltTransmitQueue` + 1 `IOThunderboltReceiveQueue` + `IOThunderboltPath` on `m6v3:p0 ↔ m6v5:p0` (custom XDomain Protocol ID), run 64 B RTT + 4 MiB BW + cable-unplug/peer-reboot + `SIGKILL` stress. | Beats `RDMA_BRIDGE` latency (`< 4 µs` RTT), 0 `InvalidSTE`, clean peer reboot recovery. |
| **Stage 3 (Metal GPU ↔ NHI ↔ Metal GPU)** | Pair `m6v3 ↔ m6v5`, then 9 Permissive M6s | End-to-end `MTLSharedEvent → NHI TX → wire → NHI RX → MTLSharedEvent` on `mesh-graph` (`M=16, 64, 256, 1024`), verify numerical match + `shutdown -r now` on all 9 nodes. | Eligible for M5 Ultra / M4 Pro TB5 rollout (post-1TR). |
