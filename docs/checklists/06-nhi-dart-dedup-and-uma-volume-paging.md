# Checklist 06 — Direct-NHI DART/IOMemoryDescriptor Deduplication & Unified UMA Volume Paging

**Mandate:** Eliminate the `~4.6–5.6 GiB` idle per-port DART/IOMemoryDescriptor wired-RAM overhead on M5 Ultra (`Mac17,15`, Darwin 27.0) and M4 Pro (`Mac16,11`, Darwin 25.5) TB5 clusters—caused by eagerly pinning the entire `82 GiB` `/mesh0` region into `20–24` distinct per-ring ACIO DART SIDs (`nhi[0]` + `nhi_aot`, TX + RX) and `10–12` duplicate `IOGeneralMemoryDescriptor::prepare()` allocations—while preserving 100% first-class zero-copy async DMA accessibility for weights, activations, KV cache, and arbitrary UMA/Metal/heap volumes across the entire pool (`~89–90 / 96 GiB` per M5 Ultra, `~19–20 / 24 GiB` on M4 Pro).

**Delegation Mandate:** ≥80% of work ticket exercises delegated to `codex` subagents uniformly blended 50/50 between `gpt-6.2-sol` and `gpt-6.2-astra`, with strict author ≠ reviewer separation for `[X]` sign-off.

---

## Review & Anti-Self-Attestation Protocol (Mandatory)

- `[ ]` **Undone / discovered task.** Committed a priori before any implementation edits.
- `[\]` **Implemented & programmatically checked, pending independent review.** Author records commit SHA, touched files, and verification evidence. Never self-mark `[X]`.
- `[X]` **Reviewed & grounded completion.** Marked **only** after an independent reviewer (different model/agent from the implementer) inspects the actual diff and live verification evidence and signs `(reviewer, commit, date, note)`.

---

## Checklist Items

- [ ] **N1 (Kernel Safety & ABI Audit — T1 `gpt-6.2-astra`):** Audit `rdma/el1/MeshUKProbe.cpp`, `bin/mesh-kext-audit.py`, `rdma/mesh-link.c`, and Kernel.framework headers to verify XNU-safe lifetime/ownership semantics for provider-shared `IOMemoryDescriptor`s across sibling `IOUserClient`s under `SIGKILL`, directional TX/RX ACIO DART mapping (`mapper-acio*-tx-*` / `rx-*`), and backward-compatible `v0.7.1`/`v0.7.2` → `v0.8.0` external-method ABI. *(review: —)*
- [ ] **N2 (EL1 `MeshUKProbe v0.8.0` Kext — T2 `gpt-6.2-sol`):** Implement directional `TX_ONLY`/`RX_ONLY`/`TX_RX` + `txMap == rxMap` DART dedup, expanded `64 MiB` extent slot capacity (up to `128 GiB` addressable), SIGKILL-safe provider-shared `IOMemoryDescriptor` volume table (`vol_id`, `slot`), per-slot unpin (`sArenaUnpinSlot`), and Unified UMA Volume Paging selectors (`sVolumePin`, `sVolumeUnpin`, `sVolumeAttach`) in `rdma/el1/MeshUKProbe.cpp` + `rdma/el1/Info.plist`; pass both `make all` (Darwin 27.0) and `make kext-darwin25` (Darwin 25.5) with zero `bin/mesh-kext-audit.py` violations. *(review: —)*
- [ ] **N3 (EL0 On-Demand/Directional Extent Paging & UMA Volume API — T3 `gpt-6.2-astra`):** Update `rdma/el1/mesh-direct-nhi.[ch]`, `rdma/mesh-link.c`, `rdma/mesh-bridge.h`, and `rdma/el1/mesh-uk-ctl.mm` so (a) `nhi[0]` pins only control extent 0 at connect and lazily pins any higher extent on first `nhi_post_tx`/`nhi_post_rx` touch, (b) `nhi_aot` pins 0 extents at connect and directionally (`TX`/`RX`) pins exact `tx_ops`/`rx_ops` extents during `ARM` with zero added hot-path instructions, (c) all port children attach to provider-shared `IOMemoryDescriptor`s for `/mesh0` (`vol_id = 0`), (d) arbitrary page-aligned UMA/Metal/heap buffers can register/attach/unpin via `mesh_nhi_volume_*`, and (e) `mesh-uk-ctl` exercises multi-client shared-MD + `SIGKILL` teardown (`post-stress pinned_bytes=0`). *(review: —)*
- [ ] **N4 (Pre-Deploy Safety, MTE & ABI Audit — T4 `gpt-6.2-sol`):** Independent read-only audit of all N2 + N3 changes verifying K1–K10 invariants, lock ordering, refcounting under concurrent owner/child `SIGKILL`, `v0.7.1` backward compatibility, and zero regression on hot-path descriptor submission before any live cluster deployment. *(review: —)*
- [ ] **N5 (M4/M5 TB5 Cluster Canary, Rollout, Pool Expansion & Live Verification — T5 `gpt-6.2-astra`):** Deploy and test `MeshUKProbe v0.8.0` + updated `mesh-flow` starting with `m4-mini` canary (Darwin 25.5, `mesh-uk-ctl` SIGKILL stress + clean reboot), then roll out across all 4 M5 Ultras (`studio-1..4`, Darwin 27.0); verify idle wired-RAM overhead drops from `~4.6–5.6 GiB` to `< 1.0 GiB`, raise `/mesh0` pool safely toward `~89–90 GiB` on M5 Ultras (and `~19 GiB` on `m4-mini`) with healthy `memory_pressure`, and verify live 5-node TB5 distributed collectives + UMA volume zero-copy DMA transfer. *(review: —)*
- [ ] **N6 (Independent Post-Verification Sign-Off — T6 `gpt-6.2-sol` + `gpt-6.2-astra`):** Independent model-separated review of final committed diffs and live silicon telemetry (`vm_stat`, `IOKitDiagnostics`, `mesh-stat`, `mesh-uk-ctl` SIGKILL, 5-node collective throughput/correctness) signing `AFFIRM_X` on every item N1–N5. *(review: —)*
