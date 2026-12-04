# Heterogeneous M6 (`Mac18,5`) Multi-Transport Capability File & Primal-Dual Polytope Case Study

Date: 2026-12-04  
Fleet: 12× Mac mini (`Mac18,5`, Apple M6, `applegpu_g18g`, 12 GPU cores, 16 GiB RAM, `142 GB/s` DRAM, macOS `27.2.1` / `26B131`, `xnu-13432.41.4~25/RELEASE_ARM64_T8152`).  
Explicit capability file: [`etc/m6-fleet-capabilities.json`](../etc/m6-fleet-capabilities.json).

## 1. Live Fleet Audit & SSH-Coverable Actions Completed

The 12-node M6 pool is intentionally **non-uniform across two independent axes** — proving that explicit capability files and primal-dual polytopic LP/DP optimization achieve provable optimality *without* first forcing hardware or software uniformity:

1. **Axis 1 — Security/RDMA driver capability (`9` Permissive vs `3` Degraded):**
   - **`m6v3`, `m6v5`–`m6v12` (9 nodes):** Recovery-OS prerequisites complete (`rdma_ctl=enabled`, `bputil` Permissive `smb0 && smb1`, `3pKext smb2=1`, `SIP` customized `sip0=19` Kext Signing + KIP disabled, `Kernel CTRR` disabled `sip2=1`).  
     *SSH-coverable actions completed (2026-12-04):* Extracted `AppleThunderboltRDMA.kext` and `IORDMAFamily.kext` from exact-build `KDK_27.2.1_26B131.dmg` (marked `OSBundleRequired=Auxiliary`, ad-hoc signed), cross-compiled `arm64e` `RDMAEnabler.kext` (`zhaofengli/tb4-rdma-enabler`, setting `Supported Link Speed |= SPEED_GEN4` (`12 -> 14`) on every `IOThunderboltPort`), staged all three kexts into `/Library/Extensions/`, and submitted them via `sudo kmutil load` (queued for one-time System Settings AuxKC approval + reboot).
   - **`m6v1`, `m6v2`, `m6v4` (3 degraded nodes):** `rdma_ctl=enabled` and `smb2=1` only; still at `Security Mode: Reduced (smb0)`, `SIP: Enabled`, `Kernel CTRR: Enabled (sip2)`. Promoting these 3 to AuxKC requires 1 physical Recovery-OS (1TR) visit.  
     *SSH-coverable actions completed:* Bootstrapped `~/.venv-mesh-uv` (Python 3.12 + PyTorch + MPS), installed `mesh_no_numpy.pth` across all 12 nodes, destroyed `bridge0` broadcast-storm loops (`m6v1`, `m6v9`), brought up all 36 point-to-point `AppleThunderboltIP` interfaces with EUI-64 IPv6 link-locals at **MTU 9000**.
2. **Axis 2 — Non-uniform Switched Ethernet (`en0`, `1000baseT`):**
   - Only **5 nodes** (`m6v2`, `m6v3`, `m6v4`, `m6v5`, `m6v6`) have active wired `en0` switched Ethernet (`10.103.0.x`), including 2 of the 3 degraded nodes (`m6v2`, `m6v4`) and 3 RDMA nodes (`m6v3`, `m6v5`, `m6v6`). The remaining 7 nodes (`m6v1`, `m6v7`–`m6v12`) have `en0` inactive (Wi-Fi `en1` only for LAN).

## 2. Exact Physical Graph & Live Measured Multi-Transport Profiles

Probing `IOThunderboltLocalNode` / `IOThunderboltXDomainLink` across all 12 nodes yields an exact **3-regular 18-cable graph**:
- **10 `TB4_RDMA`-eligible edges** over `{m6v3, m6v5..m6v12}`, which form a **9-node Hamiltonian cycle (`m6v3–m6v5–m6v11–m6v10–m6v12–m6v6–m6v8–m6v7–m6v9–m6v3`) plus chord `m6v9–m6v11`**.
- **8 degraded `TB4_IP` edges** touching `{m6v1, m6v2, m6v4}`: `(v1–v5, v1–v6, v1–v10)`, `(v2–v4, v2–v8, v2–v12)`, `(v4–v3, v4–v7)`.
- **1 non-uniform 5-port switched Ethernet domain (`sw_eth_en0_10_103`)** over `{m6v2, m6v3, m6v4, m6v5, m6v6}`.

| Transport Profile | Measured BW (`GB/s` / `Gb/s`) | One-Way Latency `α` (`µs`) | RTT (`µs`) | Zero-Copy / GPU Ring | DRAM Amp | Source |
|---|---:|---:|---:|---|---:|---|
| `tb4_rdma` | `4.680` / `37.44` | `3.0` | `6.0` | Yes / Yes | `1.0×` | `tb4-rdma-enabler` 40G |
| `tb4_ip_mtu9000` | **`4.514` / `36.11`** | **`44.3`** | **`88.5`** | No / No | `2.0×` | Live `m6v1↔m6v5` `en3` MTU 9000 (2026-12-04) |
| `eth_1g_switch` | **`0.118` / `0.94`** | **`294.0`** | **`588.0`** | No / No | `2.0×` | Live `m6v2↔m6v3` `en0` 1000baseT (2026-12-04) |
| `wifi_en1` | `0.009` / `0.08` | `5619.0` | `11238.0` | No / No | `2.0×` | Live `m6v1↔m6v7` `en1` (2026-12-04) |
| `tb4_nhi_el1_target` | `4.720` / `37.76` | `1.2` | `2.4` | Yes / EL1 `MTLSharedEvent` | `1.0×` | Direct `AppleThunderboltNHIType7` AuxKC target |

## 3. Exact Primal-Dual Multi-Transport LP Formulation

Implemented in [`compiler/mesh_compiler/hardware_model.py`](../compiler/mesh_compiler/hardware_model.py) (`HeterogeneousFabricGraph`, `solve_multitransport_flow_lp`, `solve_heterogeneous_stratum_partition`) with zero heuristics and zero `numpy` dependency:

- Dedicated TB4 edges are directed arcs `(u, v)` with capacity $c_e \cdot \max(0, T - \alpha_e)$ bytes over makespan $T$.
- Each non-uniform switched Ethernet domain $S$ is modeled **exactly** as a port-capacitated virtual switch vertex $s_S$ with directed arcs $(m, s_S)$ and $(s_S, m)$ of capacity $c_{\text{port}} \cdot \max(0, T - \alpha_S)$ for each $m \in \text{members}(S)$.
- Solving $\min T \text{ s.t. } \operatorname{MaxFlow}_G(e \mapsto c_e \max(0, T - \alpha_e)) \ge B$ via monotone root-finding + Edmonds-Karp yields both the **primal multi-transport byte split** and the **saturated dual min-cut certificate** (`duality_gap_bytes = 0.00e+00`).

### Certified Results on the Live Non-Uniform 12-Node M6 Fleet

1. **Degraded Cut (`{m6v1, m6v2, m6v4} → 9 RDMA nodes`, `duality_gap = 0.00e+00`):**
   - `B ≤ 1 MiB`: LP assigns `0.000 GB/s` to `en0` (`T = 44.82–77.48 µs < 294 µs`, `sw_used=False`).
   - `B = 8 MiB`: `en0` auto-activates (`+0.010 GB/s`, `T = 309.78 → 309.66 µs`).
   - `B = 32 MiB`: `en0` carries `0.173 GB/s` across `m6v2` and `m6v4` in parallel with `TB4_IP` (`30.333 → 30.499 GB/s`, `T = 1106.22 → 1100.19 µs`).
2. **Stratum Crossover (Zero Magic Byte Cutoffs):**
   - **Latency-bound (`16 KiB`, `comp=28 µs`):** `RDMA9 = 57.4 µs` vs `ALL12 = 90.8 µs` (degraded `2×44.3 µs` round-trip floor) → LP proves **`split_tp_rdma_pp_degraded`**.
   - **Compute/BW-bound (`≥ 64 KiB` or SwiGLU `284 µs`):** Enrolling the 3 degraded nodes restores all 18 3-regular cables (`2.1×` bisection bandwidth over the 10-edge 9-node subgraph!), cutting AllReduce makespan at `256 KiB` from `209.0 µs` (`RDMA9`) to `124.1 µs` (`ALL12`), and at `16 MiB` from `11,678 µs` (`RDMA9`) to `5,432 µs` (`ALL12 + en0`, `-1.20%` from the non-uniform `en0` switch alone) → LP proves **`joint_12node_multitransport`**.
3. **Continuous Heterogeneous Compute Shares (at `16 MiB`):**
   - Pure-RDMA degree-3 chord nodes (`m6v9`, `m6v11`): **`0.0888`**
   - RDMA + `en0` bridgehead nodes (`m6v3`, `m6v5`, `m6v6`): **`0.0852`**
   - RDMA without `en0` (`m6v7`, `m6v8`, `m6v10`, `m6v12`): **`0.0849`**
   - Degraded + `en0` (`m6v2`, `m6v4`): **`0.0758`**
   - Degraded without `en0` (`m6v1`): **`0.0756`**

## 4. Darwin/XNU Kernel Pareto Frontier & EL1 XNU-Linked Unikernel (`mesh-uk.kext`)

On `Mac18,5` (`Permissive Security` + `Kext Signing: disabled` + `Kernel CTRR: Disabled`), an `AuxKC` kext is statically prelinked in EL1 against `com.apple.kernel`, `IOThunderboltFamily`, `AppleThunderboltNHIType7`, `AppleGen3DART`, and `IOGPUFamily` — using XNU as a library OS while preserving SSH/APFS/Tailscale/Metal reachability:

- **Small (`64 B – 16 KiB`):** Direct EL1 `AppleThunderboltNHIType7` TX/RX ring + `MTLSharedEvent` completion callback eliminates `mesh-flow` userspace polling and `IORDMAFamily` framing (`~13 µs → ~2.4–4 µs` RTT, `doorbell_alpha_us: 1.2 → 0.25 µs`).
- **Medium (`16 KiB – 512 KiB`):** Static `AppleGen3DART` mappings + deep `512`-entry NHI rings eliminate `lane_wr_depth=64`, `max_qp=11`, the `tbt_post_recv` 32-bit SGE wrap bug, and the `deallocPD ↔ IOServiceTerminateThread` gate deadlock ([RDMA-KERNEL-RECOVERY.md](RDMA-KERNEL-RECOVERY.md)).
- **Large (`≥ 512 KiB`):** Zero-copy GPU-direct `MTLBuffer` DART pinning avoids `2×` DRAM amplification (`14–28 GB/s` saved out of `142 GB/s` M6 DRAM across 3 full-duplex 40G ports).
