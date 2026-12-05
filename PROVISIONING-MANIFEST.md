# Mesh Node Provisioning & Standup Manifest

**Single canonical standup manifest and script ([`bootstrap.sh`](bootstrap.sh)) for every Apple Silicon mesh node.**
There are no node types and no optional steps. Anything that can execute from another node is excluded from the hands-on critical path. The desk path establishes **only** the irreducible authorization required to administer the node remotely forever (~2–3 minutes total, once in the machine's lifetime).

---

## Part A — Desk Hands-On Critical Path (Authorization Only, Once Forever)

### 1. Setup Assistant (out of box)
Create local admin `<ADMIN_USER>`, leave **FileVault = OFF**, skip Apple Account / Find My (**Activation Lock = Disabled**).

### 2. RecoveryOS `1TR` (hold Power button → Options → Continue → Utilities → Terminal)
```bash
bputil -k -c -a
spctl kext-consent disable
rdma_ctl enable
reboot
```
*(`bputil -k -c -a` sets Permissive Security, 3rd-party kexts ON, Kernel CTRR OFF, and SIP Kext Signing OFF in one command; `spctl kext-consent disable` removes per-kext consent; `rdma_ctl enable` writes `rdma-enable=1` to NVRAM — exit 77 outside 1TR.)*

### 3. Screen Sharing TCC (1 switch on desktop, ~5 s)
**System Settings → General → Sharing → Screen Sharing → ON** (if already ON, toggle OFF → ON).
*(Apple's `kickstart` binds TCP `:5900` but cannot grant TCC `ScreenCapture` / `PostEvent` on macOS 12.1+/15/26. This single switch is your remote GUI lifeline forever.)*

### 4. Authorize SSH + Root + Verify 6/6 Gate (last physical keystroke, ~2 s)
```bash
curl -fsSL https://raw.githubusercontent.com/SQCU/mesh/main/bootstrap.sh | sudo bash
```

Desk `bootstrap.sh` does **zero** builds, **zero** toolchains, and **zero** downloads beyond `keys/authorized_keys`. It opens `sshd :22`, merges `keys/authorized_keys`, writes `visudo`-checked `/etc/sudoers.d/mesh` (`NOPASSWD: ALL`), enables `screensharing` + ARD `naprivs` + firewall OFF, and checks the **6 irreducible authorization invariants**:

1. `FileVault OFF`
2. `1TR bputil -k -c -a` (`Permissive`, 3rd-party kexts ON, CTRR OFF, SIP Kext Signing OFF)
3. `1TR spctl kext-consent DISABLED`
4. `1TR rdma_ctl enabled`
5. `Screen Sharing TCC` (`tccstate`: `screenCapture=True` AND `postEvent=True`)
6. `SSH + keys + passwordless sudo` (`sshd :22`, `authorized_keys`, `sudo -n true`)

When it prints **`AUTH GATE: 6/6 PASSED — UNPLUG & RACK NOW`**, unplug HDMI + keyboard and rack the machine immediately. Never touch it physically again.

---

## Part B — Remote Convergence (From Any Other Node Over SSH, After Racking)

Run in parallel across racked nodes from a controller holding gitignored `networks.conf`, `tailscale.key`, and `/Applications/Xcode-*.app`:

```bash
./bootstrap.sh --converge <ADMIN_USER>@<NODE_ADDR> --bridge-config ~/mesh/etc/bridge/<NODE_CONFIG>.toml
```

What `--converge` performs remotely with zero physical touch:
1. Pushes `networks.conf` + `tailscale.key` (`0600`) into `/usr/local/mesh/` and runs `mesh-networks.sh` + `mesh-tailscale-init.sh`.
2. Copies `/Applications/Xcode-*.app` via `ditto` if absent, accepts license, runs `-runFirstLaunch`, downloads `MetalToolchain`, clears root + user `xcrun` caches (`xcrun --kill-cache`).
3. On `Mac18,5` (M6 TB4), stages exact-build `IORDMAFamily.kext`, `AppleThunderboltRDMA.kext`, and `RDMAEnabler.kext` from `$MESH_KEXT_SRC` (default `m6v3`) into `/Library/Extensions/` and runs `kmutil load`. *(M4/M5 TB5 ships `AppleThunderboltRDMA` in stock `BootKC`.)*
4. Fetches `$MESH_REPO@$MESH_BRANCH` tarball and runs `install.sh` (power policy, boot resilience, firewall off, headless CLT `verbs.h`, `bridge0` teardown + EUI-64 `fe80::` + IPv6 forwarding + weak end-system sysctls, `tailscaled`, all `io.mesh.*` LaunchDaemons).
5. Clones/updates `~/mesh` to `origin/main` (preserving local edits on a branch), builds `make -C ~/mesh/rdma all install && make -C ~/mesh/rdma graph`, creates `~/.venv-mesh-uv` + `mesh_no_numpy.pth`, destroys any stray `bridge0`, sets Thunderbolt interfaces to MTU 9000, and starts `io.mesh.bridge` via `bin/mesh-user.sh`.
6. Prints `model`, `user`, `IOPlatformUUID`, `IOPlatformSerialNumber`, and Tailscale IPv4 for [`etc/fleet-ops-roster.json`](etc/fleet-ops-roster.json) and [`etc/mesh-nodes.json`](etc/mesh-nodes.json), and runs the full Auth + Convergence verification (`./bootstrap.sh --check`).

**Post-converge remote finish:**
- If new M6 RDMA kexts were loaded into `AuxKC`: `ssh <NODE> 'sudo shutdown -r now'`.
- On macOS 27+, if `io.mesh.bridge` (`mesh-heartbeat`) logs `EHOSTUNREACH` on `ff02::1`: open VNC (`open vnc://<tailscale-ip>`), toggle **System Settings → Privacy & Security → Local Network → `mesh-heartbeat` = ON** (never `launchctl bootout gui/<uid>` while the prompt is open), then `ssh <NODE> 'launchctl kill SIGHUP "user/$(id -u)/io.mesh.bridge"'`.

---

## Operational Rules & Remediation Matrix

- **Check any node:** `ssh <NODE> '~/mesh/bootstrap.sh --check'` or `http://localhost:8790/` (`viz/fleet_ops.py`).
- **Re-converge any node (branch head only, never commit-pinned):** `./bootstrap.sh --converge <NODE>`.
- **Never `pkill` / `kill -9` a verbs owner (`mesh-flow`):** wedges PD/QPs in kernel sleep (`U` state), breaks `ibv_alloc_pd` node-wide, hangs `shutdown -r now`, and requires a physical power pull ([`AGENTS.md`](AGENTS.md)). Stop only via `SIGTERM`.

| Missing gate | Dashboard state | Minimal intervention |
|---|---|---|
| `bridge0`, MTU 9000, git drift, `venv`, Xcode/Metal, daemons, `rdma` build | `NEEDS_SSH_SYNC` | `./bootstrap.sh --converge <NODE>` |
| M6 kexts unloaded, `VNC:OK` (`tccstate` true/true), `consent:ENABLED` | `NEEDS_VNC_ALLOW` | VNC → System Settings → Privacy & Security → Allow → Restart |
| M6 kexts unloaded, `VNC:TCC-BLOCKED` (`tccstate` false/false), `consent:ENABLED` | `NEEDS_LOCAL_CONSOLE` | Local HDMI+keyboard: Part A Step 3 (Screen Sharing OFF→ON) + Allow kexts (or 1TR `spctl kext-consent disable`) |
| `Reduced`/`Full` security, SIP-Kext ON, CTRR ON, `rdma_ctl` off, or `consent:ENABLED` | `NEEDS_1TR_PHYSICAL` | Physical 1TR: Part A Step 2 (`bputil -k -c -a`, `spctl kext-consent disable`, `rdma_ctl enable`, `reboot`) |
