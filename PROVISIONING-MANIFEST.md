# Mesh Node Provisioning & Standup Manifest

**Single canonical standup manifest and script ([`bootstrap.sh`](bootstrap.sh)) for every Apple Silicon mesh node.**
There are no node types and no optional standup steps. Every operation below is mandatory and runs on every node in strict causal order. Do not unplug HDMI/keyboard or rack a machine until `bootstrap.sh` prints **`RESULT: ALL PASSED — SAFE TO RACK`** (exit code `0`).

---

## Why There Are Exactly 4 Steps (3 Physical Vendor Gates + 1 Script)

Apple enforces four OS/hardware security gates that no script can cross without MDM/ADE supervision:

1. **RecoveryOS (`1TR`, physical power-button hold):** `bputil -k -c -a`, `csrutil enable --without kext --without fs --without debug`, `spctl kext-consent disable`, and `rdma_ctl enable` (`exit=77` under booted macOS).
2. **Screen Sharing TCC (`kTCCServiceScreenCapture` + `kTCCServicePostEvent` for `com.apple.screensharing.agent`):** `launchctl` + ARD `kickstart` bind TCP `:5900` and set `naprivs`, but cannot grant `ScreenCapture` or `PostEvent` on macOS 12.1+/15/26.
3. **Remote Login Full Disk Access (`kTCCServiceSystemPolicyAllFiles` for `/usr/libexec/sshd-keygen-wrapper`):** Required for `systemsetup`, reading `TCC.db`, and avoiding FDA refusals over SSH.
4. **Local Network Privacy (macOS 27+, `/Library/Preferences/com.apple.networkextension.plist`):** `io.mesh.bridge` (`mesh-heartbeat`) multicast hellos (`ff02::1`) fail with `EHOSTUNREACH` until allowed on console.

Everything else is collapsed into **one idempotent script**: [`bootstrap.sh`](bootstrap.sh).

---

## Step 1 — Setup Assistant (Physical: Local HDMI + Keyboard)

1. Skip Apple Account / iCloud / Find My (**Activation Lock = Disabled**).
2. Create local admin account `<ADMIN_USER>` (`v1`..`v12` or `mdot`).
3. Leave **FileVault = OFF**.
4. Decline Siri / Analytics / Screen Time / Location Services.

---

## Step 2 — One-Time RecoveryOS (`1TR`) (Physical: Hold Power Button)

Power off → **hold Power button** → **Options** → **Continue** → authenticate as `<ADMIN_USER>` → **Utilities → Terminal**.

Run **all four** commands in this single visit, verify all four, then reboot:

```bash
bputil -k -c -a
csrutil enable --without kext --without fs --without debug
spctl kext-consent disable
rdma_ctl enable

bputil -d | grep -E "Security Mode|3rd Party Kexts|Kernel CTRR|smb0|smb1|smb2|sip2"
csrutil status
spctl kext-consent status
rdma_ctl status

reboot
```

Required before `reboot`: `Permissive Security`, `3rd Party Kexts Status: Enabled (smb2): 1`, `Kernel CTRR Status: Disabled (sip2): 1`, `Kext Signing: disabled`, `Filesystem Protections: disabled`, `Debugging Restrictions: disabled`, `Kernel Extension User Consent: DISABLED`, `rdma_ctl status` = `enabled`.

---

## Step 3 — System Settings TCC Grants (Physical: Local Desktop)

Log into `<ADMIN_USER>` on the local display and open **System Settings → General → Sharing**:

1. **Remote Login** → **ON** → click **`(i)`** → **"Allow full disk access for remote users"** → **ON** → Allow access for All users / Administrators.
2. **Screen Sharing** → **ON** (if already ON, toggle **OFF**, wait 2 s, toggle **ON**) → click **`(i)`** → Allow access for All users / `<ADMIN_USER>`.

---

## Step 4 — Run `bootstrap.sh` (Everything Else, Collapsed Into One Script)

### 4.1 First run on the desk (opens SSH, base OS, auto-login, checkout, build, venv, MTU 9000, kexts, verification gate)

```bash
curl -fsSL https://raw.githubusercontent.com/SQCU/mesh/main/bootstrap.sh | sudo bash
```

Enter `<ADMIN_USER>`'s password when prompted for `/etc/kcpassword` auto-login (`enable-autologin.sh`).

### 4.2 Controller push + finish (credentials, Tailnet, Xcode + MetalToolchain, M6 TB4 RDMA kexts, bridge service, roster identity)

From the controller Mac holding gitignored `networks.conf`, `tailscale.key`, `/Applications/Xcode-*.app`, and SSH access to the node:

```bash
./bootstrap.sh --remote <ADMIN_USER>@<NODE_ADDR> --bridge-config ~/mesh/etc/bridge/<NODE_CONFIG>.toml
```

What `bootstrap.sh --remote` performs automatically in one invocation:
1. Pushes gitignored `networks.conf` and `tailscale.key` (`0600`) to `/usr/local/mesh/` and runs `mesh-networks.sh` + `mesh-tailscale-init.sh`.
2. Copies `/Applications/Xcode-*.app` via `ditto` if missing on target.
3. On `Mac18,5` (M6 TB4), copies exact-build `IORDMAFamily.kext`, `AppleThunderboltRDMA.kext`, and `RDMAEnabler.kext` from `$MESH_KEXT_SRC` (default `m6v3`) into `/Library/Extensions/` (`root:wheel`). *(On M4/M5 TB5, stock `BootKC` already supplies `AppleThunderboltRDMA`.)*
4. Runs `bootstrap.sh` on the target node:
   - Opens `sshd :22` first, fetches `$MESH_REPO@$MESH_BRANCH` generation tarball, runs `install.sh` (power policy, boot resilience, firewall off, `sshd`, `screensharing` + ARD + `tccstate` gate, pubkey roster merge, passwordless sudo, headless CLT `verbs.h`, `bridge0` teardown + EUI-64 `fe80::` + IPv6 forwarding + weak end-system sysctls, `rdma_ctl` check, `tailscaled`, all `io.mesh.*` LaunchDaemons).
   - Configures auto-login (`enable-autologin.sh`, `dscl . -authonly` validated) if `/etc/kcpassword` / `autoLoginUser` is missing.
   - Runs `xcodebuild -license accept`, `-runFirstLaunch`, `-downloadComponent MetalToolchain`, and `xcrun --kill-cache` for both root and `<ADMIN_USER>`.
   - Clones/updates `~/mesh` to `origin/main` (preserving local edits on a branch, never reset/stash/clean), runs `make -C ~/mesh/rdma all install && make -C ~/mesh/rdma graph`, builds `~/.venv-mesh-uv` + `mesh_no_numpy.pth`.
   - Destroys any stray `bridge0` and sets all Thunderbolt interfaces `up mtu 9000`.
   - Runs `kmutil load` for any unloaded RDMA kexts staged in `/Library/Extensions/`.
   - Installs/starts `io.mesh.bridge` via `bin/mesh-user.sh <BRIDGE_CONFIG> ~/mesh`.
   - Runs the 25-point Pre-Rack Hard Verification Gate.
5. Prints the node's `model`, `user`, `IOPlatformUUID`, `IOPlatformSerialNumber`, and Tailscale IPv4 for [`etc/fleet-ops-roster.json`](etc/fleet-ops-roster.json) and [`etc/mesh-nodes.json`](etc/mesh-nodes.json).

### 4.3 Reboot once (when M6 RDMA kexts were newly loaded) & approve Local Network on macOS 27+

1. If `bootstrap.sh` loaded new M6 kexts into `AuxKC`: reboot (`ssh <NODE> 'sudo shutdown -r now'`). *(Because Step 2 ran `spctl kext-consent disable`, no GUI Allow click is needed.)*
2. On macOS 27+, approve **System Settings → Privacy & Security → Local Network → `mesh-heartbeat` = ON** while at the console (never run `launchctl bootout gui/<uid>` while the prompt is open), then reload: `ssh <NODE> 'launchctl kill SIGHUP "user/$(id -u)/io.mesh.bridge"'`.
3. Re-run the standalone hard gate and confirm exit code `0`:

```bash
ssh <NODE> '~/mesh/bootstrap.sh --check'
```

**Hard Gate (25 checks — ALL MUST PRINT `PASS` BEFORE RACKING):**
FileVault OFF · Boot policy Permissive · 3rd-party kexts enabled · Kernel CTRR disabled · SIP Kext Signing OFF · SIP Filesystem OFF · `spctl kext-consent DISABLED` · `rdma_ctl enabled` · Screen Sharing TCC (`tccstate` `screenCapture=True postEvent=True`) · `sshd` Full Disk Access (`TCC.db` `auth_value=2`) · Auto-login (`autoLoginUser` + `/etc/kcpassword`) · `sshd :22` · `screensharing :5900` · passwordless `sudo` · `bridge0` destroyed · IPv6 forwarding = 1 · RDMA verbs devices (`3` on M4/M6, `6` on M5 Ultra) · `io.mesh.beacon` · `io.mesh.router` · `io.mesh.telemetry` · `io.mesh.observer` · Tailscale IPv4 · SDK `verbs.h` · Xcode + `MetalToolchain` · `~/mesh` on `main` · `~/.venv-mesh-uv` + `mesh_no_numpy.pth`.

Confirm on the Fleet Ops dashboard (`python3 viz/fleet_ops.py --host 127.0.0.1 --port 8790` → `http://localhost:8790/`) that the node reads **`READY`**, **`VNC:OK`**, **`sshd:FDA`**, and **`verbs:3`** (M4/M6) or **`verbs:6`** (M5 Ultra).

---

## Drift Convergence, Safety Rules, & Remediation Matrix

- **Re-converge any node (always branch head, never commit-pinned):** `./bootstrap.sh --remote <NODE>` (or on-node `sudo ~/mesh/bootstrap.sh`).
- **Never `pkill` / `kill -9` a process holding open RDMA verbs (`mesh-flow`):** wedges PD/QPs in kernel sleep (`U` state), breaks `ibv_alloc_pd` node-wide, hangs `shutdown -r now`, and requires a physical power pull ([`AGENTS.md`](AGENTS.md)). Stop only via `SIGTERM`.
- **Never index version control by commit hash** in any provisioning script (`main` or a named branch only).

| Missing gate | Dashboard state | Minimal intervention |
|---|---|---|
| `bridge0`, MTU 9000, git drift, `venv`, Xcode/Metal, daemons, `rdma` build | `NEEDS_SSH_SYNC` | `./bootstrap.sh --remote <NODE>` |
| M6 kexts unloaded, `VNC:OK` (`tccstate` true/true), `consent:ENABLED` | `NEEDS_VNC_ALLOW` | VNC → System Settings → Privacy & Security → Allow → Restart |
| M6 kexts unloaded, `VNC:TCC-BLOCKED` (`tccstate` false/false), `consent:ENABLED` | `NEEDS_LOCAL_CONSOLE` | Local HDMI+keyboard: Step 3 (Remote Login FDA + Screen Sharing OFF→ON) + Allow kexts (or Step 2 1TR `spctl kext-consent disable`) |
| `Reduced`/`Full` security, SIP-Kext/FS ON, CTRR ON, `rdma_ctl` off, or `consent:ENABLED` | `NEEDS_1TR_PHYSICAL` | Physical 1TR: run all four Step 2 commands in one visit |
