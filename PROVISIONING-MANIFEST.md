# Mesh Node Provisioning & Standup Manifest

**Single canonical source of truth for bringing up, verifying, and converging any Apple Silicon mesh node.**
Every literal operation required to turn a stock Mac into a fully reachable, RDMA-capable, workload-ready mesh node is listed verbatim in strict causal order below. Nothing is omitted, summarized away, or assumed from prior setup.

Do not rack a machine or disconnect local HDMI + keyboard until **Phase 9 (Pre-Rack Verification Gate)** passes with **0 failures**.

---

## Scope & Hardware Applicability

Per [`AGENTS.md`](AGENTS.md), there are **no node types**: every machine on the fabric receives the same power policy, firewall posture, remote-access surface, TCC grants, pubkey roster, sudoers rule, fabric addressing, and daemons.

The only hardware-conditional steps are explicitly labeled by silicon / OS:
- **All Apple Silicon Macs** (`Mac16,11` M4 Pro, `Mac17,6` M5 Max, `Mac17,15` M5 Ultra, `Mac18,5` M6 mini): Phases **0, 1, 2, 3, 4, 5, 6, 8, 9**.
- **M6 / Thunderbolt 4 (`Mac18,5`) ONLY** (stock `BootKC` omits TB4 RDMA): Phase **7** (`IORDMAFamily.kext` + `AppleThunderboltRDMA.kext` + `RDMAEnabler.kext`). M4 Pro / M5 Max / M5 Ultra (Thunderbolt 5) ship `AppleThunderboltRDMA` in stock `BootKC` and skip Phase 7 unless staging optional EL1 `MeshUKProbe.kext`.
- **macOS 27+ ONLY**: Phase **8.2** (Local Network privacy grant for `io.mesh.bridge`).

---

## Non-Automatable Vendor Gates (Why Phases 0, 1, 2, and 8.2 Happen on the Desk)

Apple enforces four OS/hardware security boundaries that **cannot** be crossed by `bootstrap.sh`, `install.sh`, `kickstart`, or SSH without MDM/ADE supervision:

1. **RecoveryOS (`1TR`, physical power-button hold):** `bputil -k -c -a`, `csrutil enable --without kext --without fs --without debug`, `spctl kext-consent disable`, and `rdma_ctl enable` (returns `exit=77` in booted macOS). One physical 1TR visit per machine, forever — run **all four** in that single visit.
2. **Screen Sharing TCC (`kTCCServiceScreenCapture` + `kTCCServicePostEvent` for `com.apple.screensharing.agent`):** `launchctl` + `kickstart` bind TCP `:5900` (`RFB 003.889`) and set ARD `naprivs`, but macOS 12.1+/15/26 **refuses** to let `kickstart` grant `ScreenCapture` or `PostEvent`. Without toggling Screen Sharing in System Settings on the local console, VNC authenticates and immediately fails with *"Screen Sharing is not permitted... Disable and re-enable Screen Sharing or Remote Management in System Settings."*
3. **Remote Login Full Disk Access (`kTCCServiceSystemPolicyAllFiles` for `/usr/libexec/sshd-keygen-wrapper`):** Required for `systemsetup`, reading `TCC.db`, and avoiding FDA refusals over SSH. Granted only in System Settings on local console (or MDM PPPC).
4. **Local Network Privacy (macOS 27+, `/Library/Preferences/com.apple.networkextension.plist`):** User LaunchAgents sending multicast (`ff02::1`) fail with `EHOSTUNREACH` until approved in System Settings on console.

---

## Phase 0 — Unboxing & Setup Assistant (Physical: Local HDMI + Keyboard)

Power on the Mac and complete macOS Setup Assistant with these exact selections:

1. **Apple Account / iCloud:** Skip ("Set Up Later"). Do **not** sign into Find My / Activation Lock.
2. **Local Admin Account:** Create the node's local admin account `<ADMIN_USER>` (e.g. `v1`..`v12` or `mdot`) with a known password.
3. **FileVault Disk Encryption:** **OFF** (uncheck). With FileVault ON, every reboot stalls at pre-boot password entry and cannot reboot unattended.
4. **Siri / Analytics / Screen Time / Location Services:** Decline / OFF.
5. **Confirm FileVault & Activation Lock** in Terminal once at desktop:
   ```bash
   fdesetup status
   # Required: FileVault is Off.
   system_profiler SPHardwareDataType | grep -i "Activation Lock"
   # Required: Activation Lock Status: Disabled
   ```

---

## Phase 1 — One-Time RecoveryOS (`1TR`) (Physical: Hold Power Button)

Shut down cleanly (`sudo shutdown -h now`), then **press and hold the Power button** until *"Loading startup options"* appears → click **Options** → **Continue** → select `<ADMIN_USER>` and authenticate → top menu bar **Utilities → Terminal**.

Run **all four** commands in this single RecoveryOS session — do **not** omit `spctl kext-consent disable` or `bputil`/`csrutil`:

```bash
# 1. Lower boot security to Permissive, allow 3rd-party kexts, disable Kernel CTRR
#    (Select the macOS volume and enter <ADMIN_USER> password when prompted)
bputil -k -c -a

# 2. Disable SIP Kext Signing, Filesystem Protections, and Debugging Restrictions
csrutil enable --without kext --without fs --without debug

# 3. Permanently disable per-kext GUI User Consent prompts on this volume
#    (Eliminates System Settings click-to-Allow prompts for future AuxKC/RDMA/EL1 kext loads)
spctl kext-consent disable

# 4. Enable Thunderbolt RDMA subsystem (writes rdma-enable=1 to NVRAM; RecoveryOS-only)
rdma_ctl enable
```

**Verify all four inside 1TR BEFORE rebooting:**

```bash
bputil -d | grep -E "Security Mode|3rd Party Kexts|Kernel CTRR|smb0|smb1|smb2|sip2"
# Required: Permissive Security; 3rd Party Kexts Status: Enabled (smb2): 1; Kernel CTRR Status: Disabled (sip2): 1

csrutil status
# Required: Kext Signing: disabled; Filesystem Protections: disabled; Debugging Restrictions: disabled

spctl kext-consent status
# Required: Kernel Extension User Consent: DISABLED

rdma_ctl status
# Required: enabled
```

Reboot into macOS:

```bash
reboot
```

---

## Phase 2 — Local Console TCC & System Settings Grants (Physical: Desk Display + Keyboard)

Log into `<ADMIN_USER>` on the local display. Complete **both** toggles in System Settings **before** leaving the desk:

### 2.1 Remote Login + Full Disk Access for `sshd`
1. Open **System Settings → General → Sharing**.
2. Toggle **Remote Login** → **ON**.
3. Click **`(i)`** next to Remote Login.
4. Toggle **"Allow full disk access for remote users"** → **ON**.
5. Set *"Allow access for"* to **All users** (or Administrators).

### 2.2 Screen Sharing (Grants TCC `ScreenCapture` + `PostEvent`)
1. In **System Settings → General → Sharing**, toggle **Screen Sharing** → **ON** (if it already appears ON, toggle **OFF**, wait 2 seconds, then toggle **ON**).
2. Click **`(i)`** next to Screen Sharing → ensure **Allow access for: All users** (or `<ADMIN_USER>`), and enable *"Anyone may request permission to control screen"* / full control privileges.

### 2.3 Verify Both TCC Grants Immediately in Terminal (Hard Gate)

```bash
sudo /System/Library/CoreServices/RemoteManagement/ARDAgent.app/Contents/Support/tccstate
```

**Required exact output** (both keys MUST be `<true/>` — do NOT proceed if either is `<false/>`):

```xml
<dict>
	<key>postEvent</key>
	<true/>
	<key>screenCapture</key>
	<true/>
</dict>
```

Verify `sshd` Full Disk Access and Screen Sharing entries in `TCC.db`:

```bash
sudo sqlite3 '/Library/Application Support/com.apple.TCC/TCC.db' \
  "SELECT service, client, auth_value FROM access WHERE client IN ('/usr/libexec/sshd-keygen-wrapper', 'com.apple.screensharing.agent');"
```

**Required exact output** (all 3 rows with `auth_value = 2`):

```text
kTCCServiceSystemPolicyAllFiles|/usr/libexec/sshd-keygen-wrapper|2
kTCCServicePostEvent|com.apple.screensharing.agent|2
kTCCServiceScreenCapture|com.apple.screensharing.agent|2
```

---

## Phase 3 — Base Mesh Provisioning (`bootstrap.sh` → `install.sh`) (Desk Terminal)

Ensure temporary internet access (Ethernet or Wi-Fi) — or serve over Thunderbolt cable (`bin/mesh-serve-bootstrap.sh`) — and run:

```bash
curl -fsSL https://raw.githubusercontent.com/SQCU/mesh/main/bootstrap.sh | sudo bash
```

To bootstrap from a fork or named branch (never a commit hash — see [`AGENTS.md`](AGENTS.md)):

```bash
curl -fsSL https://raw.githubusercontent.com/<ORG>/mesh/<BRANCH>/bootstrap.sh | sudo MESH_REPO=<ORG>/mesh MESH_BRANCH=<BRANCH> bash
```

### Verbatim operations executed by `bootstrap.sh` + `install.sh`

1. **Lifeline first (`bootstrap.sh` + `install.sh`):**
   - `launchctl enable system/com.openssh.sshd`
   - `launchctl bootstrap system /System/Library/LaunchDaemons/ssh.plist`
   - Verifies `nc -z 127.0.0.1 22`.
2. **Source generation fetch (`bootstrap.sh`):**
   - Downloads `https://codeload.github.com/$MESH_REPO/tar.gz/$MESH_BRANCH` into `/usr/local/src/mesh/generations/source.XXXXXX`, atomically links `/usr/local/src/mesh/current`, prunes older generations, records `/usr/local/mesh/repo`, `/usr/local/mesh/branch`, `/usr/local/mesh/admin-user`.
3. **Layout, UV runtime, and tools (`install.sh` §1):**
   - Installs `/usr/local/mesh/{bin,etc,jobs,log,viz}`, `uv` managed runtime (`bin/mesh-runtime-install.sh`), `babeld-arm64`, `mesh-stat`, `mesh-bandwidth` (compiled with `xcrun clang`), `mesh-telemetry.py`, `viz/{serve.py,index.html}`, `/etc/newsyslog.d/io.mesh.conf`, symlinks in `/usr/local/bin/{mesh-status,mesh-peers,mesh-observe,mesh-top,mesh-python}`.
   - Removes retired daemons (`io.mesh.caffeinate`, `io.mesh.update`, `io.mesh.keeper`, `io.mesh.cartlane.*`).
4. **Power policy (`install.sh` §2):**
   - `pmset -a sleep 0 displaysleep 10 disksleep 0 standby 0 autopoweroff 0 hibernatemode 0 powernap 0 autorestart 1 womp 1 tcpkeepalive 1 ttyskeepawake 1 powermode 2`
   - (`displaysleep=10` is deliberate so `dasd` runs `aned` model-cache GC; never run `caffeinate -dimsu`.)
5. **Boot resilience & firewall (`install.sh` §3):**
   - `systemsetup -setrestartfreeze on`, `-setwaitforstartupafterpowerfailure 0`, `-setcomputersleep Never`, `-setusingnetworktime on`
   - `nvram auto-boot=true`
   - Screensaver `idleTime=0` for `<ADMIN_USER>`
   - `AutomaticallyInstallMacOSUpdates=false`, `AutoUpdateRestartRequired=false`
   - Application Firewall OFF (`socketfilterfw --setglobalstate off --setstealthmode off`)
6. **Remote access & TCC verification (`install.sh` §4):**
   - `launchctl enable/bootstrap system/com.apple.screensharing` + verifies `:5900`
   - ARD `kickstart -activate -configure -allowAccessFor -specifiedUsers` + `-configure -users <ADMIN_USER> -access -on -privs -all`
   - Runs `/System/Library/CoreServices/RemoteManagement/ARDAgent.app/Contents/Support/tccstate` and prints `OK` iff `screenCapture=true` AND `postEvent=true` (otherwise prints loud `FAIL`).
7. **SSH pubkey roster & passwordless sudo (`install.sh` §5, §5a):**
   - Merges (never truncates) `keys/authorized_keys` into `~<ADMIN_USER>/.ssh/authorized_keys` (`0600`).
   - Writes `visudo -cf`-validated `/etc/sudoers.d/mesh` (`<ADMIN_USER> ALL=(ALL) NOPASSWD: ALL`, `0440`).
8. **Command Line Tools SDK (`install.sh` §5b, `bin/mesh-devtools-init.sh`):**
   - If `infiniband/verbs.h` is missing: creates `/tmp/.com.apple.dt.CommandLineTools.installondemand.in-progress`, installs latest `Command Line Tools for Xcode` via `softwareupdate -i`, removes marker, switches `xcode-select`.
9. **Known Wi-Fi networks (`install.sh` §5c, `bin/mesh-networks.sh`):**
   - If `/usr/local/mesh/networks.conf` exists, installs credentials into `System.keychain` and adds all SSIDs to preferred wireless networks without dropping existing ones.
10. **Thunderbolt fabric & routing (`install.sh` §6, `bin/mesh-fabric-init.sh`):**
    - Disables `"Thunderbolt Bridge"` network service and destroys `bridge0` (`ifconfig bridge0 deletem ...` + `destroy`) to prevent unguarded STP broadcast storms and RDMA GID stripping.
    - Brings up every Thunderbolt port, assigns EUI-64 IPv6 link-local `fe80::...` matching RDMA GID, sets `net.inet6.ip6.forwarding=1`, `check_interface=0`, `select_src_strong_end=0`.
    - Orders `"Thunderbolt Bridge"` **last** in `networksetup -ordernetworkservices`.
11. **RDMA check (`install.sh` §7):** Verifies `rdma_ctl status` = `enabled`.
12. **Tailnet (`install.sh` §7a, `bin/mesh-tailscale-init.sh`):** Builds pinned `tailscale`/`tailscaled` (unless `/Applications/Tailscale.app` is present) and joins with hardware serial number hostname if `/usr/local/mesh/tailscale.key` is present.
13. **LaunchDaemons (`install.sh` §8):** Installs and loads `io.mesh.beacon`, `io.mesh.fabric`, `io.mesh.router`, `io.mesh.telemetry`, `io.mesh.observer`, `io.mesh.rdma-init`, `io.mesh.bridge-boot`, and `io.mesh.tailscale` (when no `Tailscale.app`). Writes `/usr/local/mesh/revision` and `/usr/local/mesh/install-status`.

**Check output before continuing:** Confirm `0 reported failures` (except `tailscaled` login if `tailscale.key` has not yet been pushed in Phase 5). If `FAIL screensharing TCC blocked` appears, repeat **Phase 2.2** immediately.

---

## Phase 4 — Unattended Auto-Login (Desk Terminal — Required for Session-Bound Workloads)

If the node must boot straight into `<ADMIN_USER>`'s GUI session after power loss or reboot:

```bash
sudo /usr/local/src/mesh/current/enable-autologin.sh "<ADMIN_USER>"
```

Enter `<ADMIN_USER>`'s password at the prompt. The script validates the password with `dscl . -authonly` before writing `/etc/kcpassword` (`0600 root:wheel`) and `defaults write /Library/Preferences/com.apple.loginwindow autoLoginUser -string "<ADMIN_USER>"`.

---

## Phase 5 — Gitignored Credentials, Tailnet Join, & Fleet Registration (From Controller)

From a controller machine that holds the gitignored `networks.conf` (tab-separated `SSID\tWPA2|WPA3\tPASSWORD`) and reusable `tailscale.key`:

```bash
NODE=<ADMIN_USER>@<NODE_LAN_OR_FABRIC_ADDR>

for f in networks.conf tailscale.key; do
  ssh "$NODE" "sudo sh -c 'umask 077; cat > /usr/local/mesh/$f'" < "$f"
done

ssh "$NODE" 'sudo /usr/local/mesh/bin/mesh-networks.sh && sudo /usr/local/mesh/bin/mesh-tailscale-init.sh'
```

Verify Tailnet IPv4 and hardware serial label:

```bash
ssh "$NODE" 'tailscale ip -4 2>/dev/null || /usr/local/mesh/bin/tailscale --socket=/var/run/tailscaled.socket ip -4'
ssh "$NODE" 'ioreg -a -rd1 -c IOPlatformExpertDevice | plutil -extract 0.IOPlatformUUID raw -o - -'
```

On the controller:
1. Add the SSH alias entry to `~/.ssh/config` pointing to the node's Tailscale IPv4.
2. Add the node to [`etc/fleet-ops-roster.json`](etc/fleet-ops-roster.json) and its `IOPlatformUUID` → human label mapping to [`etc/mesh-nodes.json`](etc/mesh-nodes.json).
3. Propagate the gitignored `NODE-STANDUPS.md` copy if recording standup observations (`ssh "$NODE" 'cat > ~/mesh/NODE-STANDUPS.md' < NODE-STANDUPS.md`).

---

## Phase 6 — User Checkout, Xcode/Metal Toolchain, Native Build, & Zero-NumPy Venv

Run from the controller (or directly in `<ADMIN_USER>`'s shell):

### 6.1 Clone repo at `main`
```bash
ssh <NODE> 'git clone -b main https://github.com/SQCU/mesh.git ~/mesh'
```

### 6.2 Install Xcode + MetalToolchain (for offline AIR compilation and EL1 kext builds)
```bash
# Copy Xcode bundle from controller over tailnet or Thunderbolt cable:
ditto -c --keepParent /Applications/Xcode-26.4.1.app - | ssh <NODE> 'sudo ditto -x - /Applications'

# Accept license, first launch, download MetalToolchain, and clear BOTH root & user xcrun caches:
ssh <NODE> '
  DEV=/Applications/Xcode-26.4.1.app/Contents/Developer
  sudo DEVELOPER_DIR="$DEV" xcodebuild -license accept
  sudo DEVELOPER_DIR="$DEV" xcodebuild -runFirstLaunch
  sudo DEVELOPER_DIR="$DEV" xcodebuild -downloadComponent MetalToolchain
  xcrun --kill-cache
  sudo xcrun --kill-cache
  DEVELOPER_DIR="$DEV" SDKROOT=macosx xcrun metal --version
'
```
*(If `-downloadComponent MetalToolchain` fails transiently with catalog fetch error, run the exact same command once more.)*

### 6.3 Build native RDMA substrate & Metal graph library
```bash
ssh <NODE> 'make -C ~/mesh/rdma all install && make -C ~/mesh/rdma graph'
```

### 6.4 Realize user `~/.venv-mesh-uv` + Zero-NumPy guard (`mesh_no_numpy.pth`)
```bash
ssh <NODE> '
  UV=$(command -v uv || echo /usr/local/mesh/bin/uv)
  "$UV" venv --python "$(cat ~/mesh/.python-version)" ~/.venv-mesh-uv
  "$UV" pip install --python ~/.venv-mesh-uv/bin/python -r ~/mesh/rdma/requirements.txt
  ~/.venv-mesh-uv/bin/python - <<'\''PY'\''
import pathlib, sysconfig
pth = pathlib.Path(sysconfig.get_paths()["purelib"]) / "mesh_no_numpy.pth"
pth.write_text(
    "import os, sys, importlib.util as _u; "
    "_f = os.path.expanduser(\"~/mesh/compiler/mesh_compiler/no_numpy_guard.py\"); "
    "_s = _u.spec_from_file_location(\"_mesh_no_numpy_guard\", _f) if os.path.exists(_f) else None; "
    "_m = _u.module_from_spec(_s) if _s else None; "
    "(_s.loader.exec_module(_m), _m.install_no_numpy_guard()) if _m else None\n"
)
print("wrote", pth)
PY
'
```

### 6.5 Set Thunderbolt-IP ports to MTU 9000 (for TB4-IP / hybrid links)
```bash
ssh <NODE> '
  for dev in $(networksetup -listallhardwareports | awk "/Thunderbolt/{f=1} /Bridge/{f=0} f && /Device:/{print \$2; f=0}"); do
    sudo ifconfig "$dev" up mtu 9000
  done
'
```

---

## Phase 7 — M6 (`Mac18,5`) Thunderbolt 4 RDMA Kext Enablement (M6 ONLY)

*(Skip on M4 Pro / M5 Max / M5 Ultra — TB5 RDMA is built into stock `BootKC`.)*

On `Mac18,5`, Apple's stock `BootKC` omits `IORDMAFamily.kext` and `AppleThunderboltRDMA.kext` and caps `IOThunderboltPort` below `SPEED_GEN4`.

### 7.1 Stage the 3 exact-OS-build kexts into `/Library/Extensions/`
1. Obtain the Apple Kernel Debug Kit matching the node's exact `sw_vers -buildVersion` (e.g. `KDK_27.2.1_26B131.dmg`).
2. Extract `IORDMAFamily.kext` and `AppleThunderboltRDMA.kext` from `/Library/Developer/KDKs/KDK_*.kdk/System/Library/Extensions/`.
   - In each bundle's `Contents/Info.plist`, set `OSBundleRequired` = `Auxiliary`.
   - Ad-hoc sign each bundle: `codesign -f -s - <bundle.kext>`.
3. Build `arm64e` `RDMAEnabler.kext` (`li.zhaofeng.RDMAEnabler`, setting `Supported Link Speed |= SPEED_GEN4` (`12 -> 14`) on every `IOThunderboltPort`) against the same KDK and ad-hoc sign (`codesign -f -s - RDMAEnabler.kext`).
4. Copy all three bundles to `/Library/Extensions/` on the target M6 node (or tar-pipe from an already-staged same-build M6 node such as `m6v3`):
   ```bash
   # Example copying from already-staged same-build M6 node m6v3:
   ssh m6v3 'tar -C /Library/Extensions -cf - IORDMAFamily.kext AppleThunderboltRDMA.kext RDMAEnabler.kext' \
     | ssh <NODE> 'sudo tar -C /Library/Extensions -xf - && sudo chown -R root:wheel /Library/Extensions/IORDMAFamily.kext /Library/Extensions/AppleThunderboltRDMA.kext /Library/Extensions/RDMAEnabler.kext'
   ```

### 7.2 Build `AuxKC` via `kmutil load` and Reboot
```bash
ssh <NODE> 'sudo kmutil load \
  -p /Library/Extensions/IORDMAFamily.kext \
  -p /Library/Extensions/AppleThunderboltRDMA.kext \
  -p /Library/Extensions/RDMAEnabler.kext'
```
- **If Phase 1 ran `spctl kext-consent disable`:** `kmutil` builds the `AuxKC` directly without requiring GUI approval. Reboot once: `ssh <NODE> 'sudo shutdown -r now'`.
- **If `spctl kext-consent` was NOT disabled in 1TR:** `kmutil` reports `User interaction required`. On the local display (or over VNC verified in Phase 2.2): open **System Settings → Privacy & Security → Allow** → enter `<ADMIN_USER>` password → click **Restart**.

### 7.3 Verify Live M6 RDMA Verbs After Reboot
```bash
ssh <NODE> 'kextstat | grep -E "IORDMAFamily|AppleThunderboltRDMA|RDMAEnabler"; echo "---"; ibv_devices'
```
**Required:** all 3 kexts listed in `kextstat`, AND 3 RDMA devices in `ibv_devices` (`rdma_en2`, `rdma_en3`, `rdma_en7`).

### 7.4 Optional: Stage EL1 Unikernel Probe (`MeshUKProbe.kext`, canary nodes only)
```bash
ssh <NODE> '
  make -C ~/mesh/rdma/el1 all
  sudo rm -rf /Library/Extensions/MeshUKProbe.kext
  sudo ditto ~/mesh/rdma/el1/build/MeshUKProbe.kext /Library/Extensions/MeshUKProbe.kext
  sudo chown -R root:wheel /Library/Extensions/MeshUKProbe.kext
  sudo install -m 755 -o root -g wheel ~/mesh/rdma/el1/build/mesh-uk-ctl /usr/local/bin/mesh-uk-ctl
  sudo kmutil load -p /Library/Extensions/MeshUKProbe.kext
'
# Reboot after AuxKC approval/build, then verify:
ssh <NODE> 'sudo /usr/local/bin/mesh-uk-ctl stage0 && sudo /usr/local/bin/mesh-uk-ctl events'
```

---

## Phase 8 — Resident Bridge Service & macOS 27+ Local Network Privacy

### 8.1 Install and start `io.mesh.bridge`
Every node requires an explicit bridge configuration file (there is no default; see [`etc/bridge/README.md`](etc/bridge/README.md)):

```bash
ssh <NODE> '~/mesh/bin/mesh-user.sh ~/mesh/etc/bridge/<NODE_CONFIG>.toml ~/mesh'
```

### 8.2 macOS 27+ Local Network Privacy Grant (macOS 27+ ONLY — On Console or VNC)
On macOS 27+, `io.mesh.bridge` (`mesh-heartbeat`) multicast hellos (`ff02::1`) fail with `EHOSTUNREACH` until permitted:
1. While logged in at the console (or VNC), click **Allow** when macOS prompts for `mesh-heartbeat` Local Network access — OR open **System Settings → Privacy & Security → Local Network** and toggle **`mesh-heartbeat`** → **ON**.
2. **Never** run `launchctl bootout gui/<uid>` while a Local Network prompt is pending; macOS records that as a permanent `DenyMulticast` in SIP-protected `/Library/Preferences/com.apple.networkextension.plist`.
3. After toggling ON, reload the bridge cleanly via `SIGHUP`:
   ```bash
   ssh <NODE> 'launchctl kill SIGHUP "user/$(id -u)/io.mesh.bridge"'
   ```

---

## Phase 9 — Hard Pre-Rack Verification Gate (MUST Pass 100% Before Racking)

Run this exact verification command on the node **while HDMI + keyboard are still connected** (or from the controller over SSH). Every single check must print **`PASS`**:

```bash
python3 - <<'PY'
import pathlib, plistlib, re, subprocess, sys

def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True)
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except OSError as exc:
        return -1, "", str(exc)

fails = 0
def check(name, ok, detail=""):
    global fails
    tag = "PASS" if ok else "FAIL"
    if not ok:
        fails += 1
    print(f"  [{tag}] {name:34s} {detail}")

_, model, _ = run(["sysctl", "-n", "hw.model"])
_, fv, _ = run(["fdesetup", "status"])
check("FileVault OFF", fv == "FileVault is Off.", fv)

_, bp, bpe = run(["sudo", "-n", "bputil", "-d"])
bpt = bp + "\n" + bpe
check("Boot policy Permissive", "Permissive" in bpt, "Permissive" if "Permissive" in bpt else "NOT Permissive")
check("3rd-party kexts enabled", bool(re.search(r"3rd Party Kexts Status:\s*Enabled|\(smb2\):\s*1", bpt)), "")
check("Kernel CTRR disabled", bool(re.search(r"Kernel CTRR Status:\s*Disabled|\(sip2\):\s*1", bpt)), "")

_, csr, csre = run(["csrutil", "status"])
csrt = csr + "\n" + csre
sip_all_off = "status: disabled" in csrt.lower()
check("SIP Kext Signing OFF", sip_all_off or bool(re.search(r"Kext Signing:\s*disabled", csrt, re.I)), "")
check("SIP Filesystem OFF", sip_all_off or bool(re.search(r"Filesystem Protections:\s*disabled", csrt, re.I)), "")

_, sp, spe = run(["spctl", "kext-consent", "status"])
check("spctl kext-consent DISABLED", "DISABLED" in (sp + spe).upper(), (sp + " " + spe).strip())

_, rdma, _ = run(["rdma_ctl", "status"])
check("rdma_ctl enabled", rdma.lower() == "enabled", rdma)

rc_ts, ts_out, _ = run(["sudo", "-n", "/System/Library/CoreServices/RemoteManagement/ARDAgent.app/Contents/Support/tccstate"])
sc = pe = False
if rc_ts == 0 and "<plist" in ts_out:
    pl = plistlib.loads(ts_out.encode())
    sc, pe = bool(pl.get("screenCapture")), bool(pl.get("postEvent"))
check("Screen Sharing TCC (tccstate)", sc and pe, f"screenCapture={sc} postEvent={pe}")

rc_fda, fda_out, fda_err = run([
    "sudo", "-n", "sqlite3", "/Library/Application Support/com.apple.TCC/TCC.db",
    "SELECT auth_value FROM access WHERE service='kTCCServiceSystemPolicyAllFiles' AND client='/usr/libexec/sshd-keygen-wrapper';"
])
check("sshd Full Disk Access (TCC.db)", rc_fda == 0 and "2" in fda_out.splitlines(), fda_out or fda_err[:60])

check("sshd listening :22", run(["nc", "-z", "127.0.0.1", "22"])[0] == 0, "")
check("screensharing listening :5900", run(["nc", "-z", "127.0.0.1", "5900"])[0] == 0, "")
check("passwordless sudo", run(["sudo", "-n", "true"])[0] == 0, "")

_, ifc, _ = run(["ifconfig"])
check("bridge0 destroyed", not bool(re.search(r"^bridge0:", ifc, re.M)), "")
check("IPv6 forwarding = 1", run(["sysctl", "-n", "net.inet6.ip6.forwarding"])[1] == "1", "")

_, ibv, _ = run(["ibv_devices"])
devs = [ln.strip().split()[0] for ln in ibv.splitlines() if ln.strip().startswith("rdma_")]
exp_devs = 6 if model == "Mac17,15" else 3
check(f"RDMA verbs devices ({exp_devs} on {model})", len(devs) >= exp_devs, f"{len(devs)}: {','.join(devs)}")

for lbl in ("io.mesh.beacon", "io.mesh.router", "io.mesh.telemetry", "io.mesh.observer"):
    _, lp, _ = run(["launchctl", "print", f"system/{lbl}"])
    check(f"daemon {lbl}", "state = running" in lp, "")

_, tsip, _ = run(["tailscale", "ip", "-4"])
if not tsip:
    _, tsip, _ = run(["/usr/local/mesh/bin/tailscale", "--socket=/var/run/tailscaled.socket", "ip", "-4"])
if not tsip:
    m_ts = re.search(r"inet (100\.\d+\.\d+\.\d+)", ifc)
    tsip = m_ts.group(1) if m_ts else ""
check("Tailscale IPv4", bool(tsip.strip()), tsip.splitlines()[0] if tsip else "none")

_, sdk, _ = run(["xcrun", "--show-sdk-path"])
check("SDK verbs.h present", bool(sdk) and pathlib.Path(sdk, "usr/include/infiniband/verbs.h").exists(), sdk)
check("~/mesh on main", run(["git", "-C", str(pathlib.Path.home() / "mesh"), "rev-parse", "--abbrev-ref", "HEAD"])[1] == "main", "")
venv = pathlib.Path.home() / ".venv-mesh-uv"
check("~/.venv-mesh-uv + no_numpy.pth",
      (venv / "bin/python").exists() and bool(list((venv / "lib").glob("python*/site-packages/mesh_no_numpy.pth"))),
      "")

print(f"\nRESULT: {'ALL PASSED — SAFE TO RACK' if fails == 0 else f'{fails} FAILED — DO NOT RACK YET'}")
sys.exit(1 if fails else 0)
PY
```

Also confirm on the controller dashboard (`python3 viz/fleet_ops.py --host 127.0.0.1 --port 8790` → `http://localhost:8790/`) that the node reads:
- State: **`READY`**
- Chips: **`Permissive`**, **`SIP-Kext:OFF`**, **`CTRR:OFF`**, **`3pKext:ON`**, **`rdma:enabled`**, **`consent:DISABLED`**, **`VNC:OK`**, **`sshd:FDA`**, **`no-bridge0`**, **`verbs:3`** (M4/M6) or **`verbs:6`** (M5 Ultra).

---

## Phase 10 — Drift Convergence, Operational Rules, & Remediation Matrix

### Re-converging an already-provisioned node (from branch head, never commit-pinned)
```bash
R=$(cat /usr/local/mesh/repo) B=$(cat /usr/local/mesh/branch)
curl -fsSL "https://raw.githubusercontent.com/$R/$B/bootstrap.sh" | sudo MESH_REPO="$R" MESH_BRANCH="$B" bash
```
Or update the user checkout and rebuild without touching a running bridge:
```bash
git -C ~/mesh fetch origin main && git -C ~/mesh checkout -B main origin/main && make -C ~/mesh/rdma graph
```

### Mandatory safety rules during standup & remediation (from [`AGENTS.md`](AGENTS.md))
- **Never `pkill` / `kill -9` a process holding open RDMA verbs (`mesh-flow`):** uncatchable kill wedges the protection domain/QPs in kernel sleep (`U` state), breaks `ibv_alloc_pd` node-wide, hangs `shutdown -r now`, and forces a physical power pull. Always stop via `SIGTERM` or `launchctl kill SIGTERM` and wait for clean teardown.
- **Never index version control by commit hash** in any provisioning script or command (`main` or a named branch only).
- **Never truncate `authorized_keys`, Wi-Fi preferred networks, or firewall/power settings** — merge only.

### Remediation matrix (if a pre-rack gate was missed)

| Missing gate | Symptom | Minimal intervention required |
|---|---|---|
| `bridge0`, MTU 9000, git drift, `venv`, daemons, `rdma` build | `NEEDS_SSH_SYNC` | **SSH only** (or batch action in `http://localhost:8790/`). |
| Staged M6/EL1 kexts unloaded, `VNC:OK` (`tccstate` true/true), `consent:ENABLED` | `NEEDS_VNC_ALLOW` | **VNC** (`open vnc://<tailscale-ip>`) → System Settings → Privacy & Security → Allow → Restart. |
| Staged M6/EL1 kexts unloaded, `VNC:TCC-BLOCKED` (`tccstate` false/false), `consent:ENABLED` | `NEEDS_LOCAL_CONSOLE` | **Local HDMI + USB keyboard (no deracking if KVM reaches):** Phase 2.1 + 2.2 (toggle Screen Sharing OFF→ON + sshd FDA) AND Allow kexts in System Settings (or enter 1TR once to run `spctl kext-consent disable`). |
| Boot policy `Reduced`/`Full`, SIP-Kext ON, CTRR ON, `rdma_ctl` disabled, or `spctl kext-consent ENABLED` | `NEEDS_1TR_PHYSICAL` | **Physical 1TR (hold Power button):** run **all four** Phase 1 commands in one visit. |
