# Mesh Node Provisioning & Standup Manifest

**Single canonical standup manifest and script ([`bootstrap.sh`](bootstrap.sh)) for every Apple Silicon mesh node.**
There are no node types and no optional steps. Anything that can execute from another node is excluded from the hands-on critical path. The desk path establishes **only** the irreducible authorization required to administer the node remotely forever (~2–3 minutes total, once in the machine's lifetime).

---

## Part A — Desk Hands-On Critical Path (Authorization Only, Once Forever)

### 1. Setup Assistant (out of box)
Create local admin `<ADMIN_USER>`, leave **FileVault = OFF**, skip Apple Account / Find My (**Activation Lock = Disabled**).

### 2. RecoveryOS `1TR` (hold Power button → Options → Continue → Utilities → Terminal)
```bash
bputil -k -c
csrutil enable --without kext
rdma_ctl enable
reboot
```
*(Apple Silicon `LocalPolicy` breakdown: `bputil -k -c` sets `smb2=1` [3rd-party `AuxKC` trusted] and `sip2=1` [Kernel CTRR disabled, entering **Permissive Security** `smb0 && smb1 = 1`]; `csrutil enable --without kext` sets `sip0` [`Kext Signing: disabled`], which `bputil` has no flag for and which is required for ad-hoc/unsigned M6 RDMA and EL1 kexts; `rdma_ctl enable` writes `rdma-enable=1` to NVRAM [exit 77 outside 1TR]. Note: do **not** rely on Intel-era `spctl kext-consent disable` — on Apple Silicon, `AuxKC` approval is bound to the SEP-signed `LocalPolicy` `auxp`/`auxi` hashes and still requires System Settings → Privacy & Security → Allow over VNC or console unless MDM Bootstrap Token is enrolled.)*

### 3. Screen Sharing TCC (1 switch on desktop, ~5 s)
**System Settings → General → Sharing → Screen Sharing → ON** (if already ON, toggle OFF → ON).
*(Apple's `kickstart` binds TCP `:5900` on macOS 12.1+/15/26/27, but cannot grant TCC `ScreenCapture` / `PostEvent`. This single switch is your remote GUI lifeline forever — enabling remote `AuxKC` kext approval and macOS 27 Local Network approval over VNC without ever touching the chassis again.)*

### 4. Authorize SSH + Root + Verify 5/5 Gate (last physical keystroke, ~2 s)
```bash
curl -fsSL https://raw.githubusercontent.com/SQCU/mesh/main/bootstrap.sh | sudo bash
```

Desk `bootstrap.sh` does **zero** builds, **zero** toolchains, and **zero** downloads beyond `keys/authorized_keys`. It opens `sshd :22`, merges `keys/authorized_keys`, writes `visudo`-checked `/etc/sudoers.d/mesh` (`NOPASSWD: ALL`), enables `screensharing` + ARD `naprivs` + firewall OFF, and checks the **5 irreducible Apple Silicon authorization invariants**:

1. `FileVault OFF`
2. `1TR Permissive` (`bputil -k -c` + `csrutil enable --without kext`: `Permissive`, `smb2=1` 3rd-party kexts ON, `sip2=1` CTRR OFF, `sip0` SIP Kext Signing OFF)
3. `1TR rdma_ctl enabled`
4. `Screen Sharing TCC` (`tccstate`: `screenCapture=True` AND `postEvent=True`)
5. `SSH + keys + passwordless sudo` (`sshd :22`, `authorized_keys`, `sudo -n true`)

When it prints **`AUTH GATE: 5/5 PASSED — UNPLUG & RACK NOW`**, unplug HDMI + keyboard and rack the machine immediately. Never touch it physically again.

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
- If new M6 RDMA kexts were staged and `kmutil load` reports `User interaction required`: open VNC (`open vnc://<tailscale-ip>`) → **System Settings → Privacy & Security → Allow** → authenticate → **Restart** (updates SEP-signed `LocalPolicy` `auxp`/`auxi`).
- On macOS 27+, if `io.mesh.bridge` (`mesh-heartbeat`) logs `EHOSTUNREACH` on `ff02::1`: open VNC (`open vnc://<tailscale-ip>`), toggle **System Settings → Privacy & Security → Local Network → `mesh-heartbeat` = ON** (never `launchctl bootout gui/<uid>` while the prompt is open), then `ssh <NODE> 'launchctl kill SIGHUP "user/$(id -u)/io.mesh.bridge"'`.

---

## Operational Rules & Remediation Matrix

- **Check any node:** `ssh <NODE> '~/mesh/bootstrap.sh --check'` or `http://localhost:8790/` (`viz/fleet_ops.py`).
- **Re-converge any node (branch head only, never commit-pinned):** `./bootstrap.sh --converge <NODE>`.
- **Never `pkill` / `kill -9` a verbs owner (`mesh-flow`):** wedges PD/QPs in kernel sleep (`U` state), breaks `ibv_alloc_pd` node-wide, hangs `shutdown -r now`, and requires a physical power pull ([`AGENTS.md`](AGENTS.md)). Stop only via `SIGTERM`.

| Missing gate | Dashboard state | Minimal intervention |
|---|---|---|
| `bridge0`, MTU 9000, git drift, `venv`, Xcode/Metal, daemons, `rdma` build | `NEEDS_SSH_SYNC` | `./bootstrap.sh --converge <NODE>` |
| M6 kexts unloaded, `VNC:OK` (`tccstate` true/true) | `NEEDS_VNC_ALLOW` | VNC → System Settings → Privacy & Security → Allow → Restart |
| M6 kexts unloaded, `VNC:TCC-BLOCKED` (`tccstate` false/false) | `NEEDS_LOCAL_CONSOLE` | Local HDMI+keyboard: Part A Step 3 (Screen Sharing OFF→ON) + System Settings → Privacy & Security → Allow → Restart |
| `Reduced`/`Full` security, SIP-Kext ON, CTRR ON, or `rdma_ctl` off | `NEEDS_1TR_PHYSICAL` | Physical 1TR: Part A Step 2 (`bputil -k -c`, `csrutil enable --without kext`, `rdma_ctl enable`, `reboot`) |
