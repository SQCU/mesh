#!/bin/bash
set -o pipefail

REPO="${MESH_REPO:-SQCU/mesh}"
BRANCH="${MESH_BRANCH:-main}"
DEST="${MESH_DEST:-/usr/local/src/mesh}"
MESH_ROOT=/usr/local/mesh
MODE=authorize
REMOTE_NODE=
BRIDGE_CFG="${MESH_BRIDGE_CONFIG:-}"
KEXT_SRC="${MESH_KEXT_SRC:-m6v3}"

while [ $# -gt 0 ]; do
  case "$1" in
    --check) MODE=check ;;
    --converge)
      if [ -n "${2:-}" ] && [ "${2#-}" = "$2" ]; then
        MODE=remote; shift; REMOTE_NODE="$1"
      else
        MODE=converge
      fi ;;
    --remote) MODE=remote; shift; REMOTE_NODE="${1:-}" ;;
    --bridge-config) shift; BRIDGE_CFG="${1:-}" ;;
    --kext-src) shift; KEXT_SRC="${1:-}" ;;
  esac
  shift
done

run_gate() {
  python3 - "$1" "$2" <<'PY'
import glob, os, pathlib, plistlib, re, subprocess, sys

admin_user = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else ""
gate_mode = sys.argv[2] if len(sys.argv) > 2 else "auth"

def run(cmd, env=None):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except OSError as exc:
        return -1, "", str(exc)

auth_fails = 0
conv_fails = 0

def acheck(name, ok, detail=""):
    global auth_fails
    if not ok:
        auth_fails += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:38s} {detail}")

def ccheck(name, ok, detail=""):
    global conv_fails
    if not ok:
        conv_fails += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:38s} {detail}")

_, model, _ = run(["sysctl", "-n", "hw.model"])
home = pathlib.Path(f"/Users/{admin_user}") if admin_user and pathlib.Path(f"/Users/{admin_user}").exists() else pathlib.Path.home()

print("-- Desk Authorization Gate (6/6 required before unplugging & racking) --")
_, fv, _ = run(["fdesetup", "status"])
acheck("1. FileVault OFF", fv == "FileVault is Off.", fv)

_, bp, bpe = run(["sudo", "-n", "bputil", "-d"])
bpt = bp + "\n" + bpe
_, csr, csre = run(["csrutil", "status"])
csrt = csr + "\n" + csre
bp_ok = (
    "Permissive" in bpt
    and bool(re.search(r"3rd Party Kexts Status:\s*Enabled|\(smb2\):\s*1", bpt))
    and bool(re.search(r"Kernel CTRR Status:\s*Disabled|\(sip2\):\s*1", bpt))
    and ("status: disabled" in csrt.lower() or bool(re.search(r"Kext Signing:\s*disabled", csrt, re.I)))
)
acheck("2. 1TR bputil -k -c -a (Permissive)", bp_ok, "Permissive+3pKext+CTRR-off+SIP-Kext-off" if bp_ok else "run bputil -k -c -a in 1TR")

_, sp, spe = run(["spctl", "kext-consent", "status"])
acheck("3. 1TR spctl kext-consent DISABLED", "DISABLED" in (sp + spe).upper(), (sp + " " + spe).strip())

_, rdma, _ = run(["rdma_ctl", "status"])
acheck("4. 1TR rdma_ctl enabled", rdma.lower() == "enabled", rdma)

rc_ts, ts_out, _ = run(["sudo", "-n", "/System/Library/CoreServices/RemoteManagement/ARDAgent.app/Contents/Support/tccstate"])
sc = pe = False
if rc_ts == 0 and "<plist" in ts_out:
    pl = plistlib.loads(ts_out.encode())
    sc, pe = bool(pl.get("screenCapture")), bool(pl.get("postEvent"))
acheck("5. Screen Sharing TCC (tccstate)", sc and pe, f"screenCapture={sc} postEvent={pe}")

ak = home / ".ssh" / "authorized_keys"
ssh_ok = (
    run(["nc", "-z", "127.0.0.1", "22"])[0] == 0
    and run(["sudo", "-n", "true"])[0] == 0
    and ak.exists()
    and ak.stat().st_size > 0
)
acheck("6. SSH + keys + passwordless sudo", ssh_ok, str(ak))

if gate_mode == "full":
    print("\n-- Remote Convergence State (converged over SSH via ./bootstrap.sh --converge <NODE>) --")
    _, ifc, _ = run(["ifconfig"])
    ccheck("bridge0 destroyed", not bool(re.search(r"^bridge0:", ifc, re.M)), "")
    ccheck("IPv6 forwarding = 1", run(["sysctl", "-n", "net.inet6.ip6.forwarding"])[1] == "1", "")

    _, ibv, _ = run(["ibv_devices"])
    devs = [ln.strip().split()[0] for ln in ibv.splitlines() if ln.strip().startswith("rdma_")]
    exp_devs = 6 if model == "Mac17,15" else 3
    ccheck(f"RDMA verbs ({exp_devs} on {model})", len(devs) >= exp_devs, f"{len(devs)}: {','.join(devs)}")

    for lbl in ("io.mesh.beacon", "io.mesh.router", "io.mesh.telemetry", "io.mesh.observer"):
        _, lp, _ = run(["launchctl", "print", f"system/{lbl}"])
        ccheck(f"daemon {lbl}", "state = running" in lp, "")

    _, tsip, _ = run(["tailscale", "ip", "-4"])
    if not tsip:
        _, tsip, _ = run(["/usr/local/mesh/bin/tailscale", "--socket=/var/run/tailscaled.socket", "ip", "-4"])
    if not tsip:
        m_ts = re.search(r"inet (100\.\d+\.\d+\.\d+)", ifc)
        tsip = m_ts.group(1) if m_ts else ""
    ccheck("Tailscale IPv4", bool(tsip.strip()), tsip.splitlines()[0] if tsip else "none")

    _, sdk, _ = run(["xcrun", "--show-sdk-path"])
    ccheck("SDK verbs.h present", bool(sdk) and pathlib.Path(sdk, "usr/include/infiniband/verbs.h").exists(), sdk)

    xcodes = sorted(glob.glob("/Applications/Xcode*.app/Contents/Developer"))
    metal_ok = False
    metal_ver = "Xcode missing"
    if xcodes:
        env = dict(os.environ, DEVELOPER_DIR=xcodes[0], SDKROOT="macosx")
        rc_m, m_out, m_err = run(["xcrun", "metal", "--version"], env=env)
        metal_ok = rc_m == 0 and "metal" in (m_out + m_err).lower()
        metal_ver = (m_out or m_err).splitlines()[0] if (m_out or m_err) else ""
    ccheck("Xcode + MetalToolchain", metal_ok, metal_ver)

    ccheck("~/mesh on main", run(["git", "-C", str(home / "mesh"), "rev-parse", "--abbrev-ref", "HEAD"])[1] == "main", str(home / "mesh"))
    venv = home / ".venv-mesh-uv"
    ccheck("~/.venv-mesh-uv + no_numpy.pth",
           (venv / "bin/python").exists() and bool(list((venv / "lib").glob("python*/site-packages/mesh_no_numpy.pth"))),
           str(venv))

print(f"\nAUTH GATE: {'6/6 PASSED — UNPLUG & RACK NOW' if auth_fails == 0 else f'{auth_fails} FAILED — DO NOT UNPLUG YET'}")
if gate_mode == "full":
    print(f"CONVERGED: {'ALL READY' if conv_fails == 0 else f'{conv_fails} PENDING (run ./bootstrap.sh --converge <NODE>)'}")
    sys.exit(1 if (auth_fails or conv_fails) else 0)
sys.exit(1 if auth_fails else 0)
PY
}

resolve_admin_user() {
  ADMIN_USER="$(cat "$MESH_ROOT/admin-user" 2>/dev/null)"
  id "$ADMIN_USER" >/dev/null 2>&1 || ADMIN_USER="${MESH_USER:-${SUDO_USER:-$(stat -f%Su /dev/console)}}"
  { [ "$ADMIN_USER" = root ] || ! id "$ADMIN_USER" >/dev/null 2>&1; } && ADMIN_USER=$(dscl . -read /Groups/admin GroupMembership \
    | tr ' ' '\n' | grep -v -E 'GroupMembership:|^root$|^_|^$' | head -1)
  ADMIN_HOME=$(eval echo "~$ADMIN_USER")
}

if [ "$MODE" = check ]; then
  resolve_admin_user
  run_gate "$ADMIN_USER" full
  exit $?
fi

if [ "$MODE" = remote ]; then
  [ -n "$REMOTE_NODE" ] || { echo "usage: $0 --converge <ssh-target> [--bridge-config PATH] [--kext-src HOST]" >&2; exit 2; }
  SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
  for f in networks.conf tailscale.key; do
    if [ -f "$SCRIPT_DIR/$f" ]; then
      ssh "$REMOTE_NODE" "sudo sh -c 'umask 077; mkdir -p /usr/local/mesh; cat > /usr/local/mesh/$f'" < "$SCRIPT_DIR/$f"
    fi
  done
  XCODE_APP=$(ls -d /Applications/Xcode*.app 2>/dev/null | head -1)
  if [ -n "$XCODE_APP" ]; then
    XCODE_BASE=$(basename "$XCODE_APP")
    if ! ssh "$REMOTE_NODE" "[ -d '/Applications/$XCODE_BASE' ]"; then
      ditto -c --keepParent "$XCODE_APP" - | ssh "$REMOTE_NODE" 'sudo ditto -x - /Applications'
    fi
  fi
  RMODEL=$(ssh "$REMOTE_NODE" 'sysctl -n hw.model' 2>/dev/null)
  if [ "$RMODEL" = Mac18,5 ]; then
    if ! ssh "$REMOTE_NODE" '[ -d /Library/Extensions/IORDMAFamily.kext ] && [ -d /Library/Extensions/AppleThunderboltRDMA.kext ] && [ -d /Library/Extensions/RDMAEnabler.kext ]'; then
      ssh "$KEXT_SRC" 'tar -C /Library/Extensions -cf - IORDMAFamily.kext AppleThunderboltRDMA.kext RDMAEnabler.kext' \
        | ssh "$REMOTE_NODE" 'sudo tar -C /Library/Extensions -xf - && sudo chown -R root:wheel /Library/Extensions/IORDMAFamily.kext /Library/Extensions/AppleThunderboltRDMA.kext /Library/Extensions/RDMAEnabler.kext'
    fi
  fi
  RARGS=(--converge)
  [ -n "$BRIDGE_CFG" ] && RARGS+=(--bridge-config "$BRIDGE_CFG")
  ssh "$REMOTE_NODE" "sudo MESH_REPO='$REPO' MESH_BRANCH='$BRANCH' bash -s -- ${RARGS[*]}" < "$0"
  RC=$?
  echo ""
  echo "== Node identity for etc/fleet-ops-roster.json & etc/mesh-nodes.json =="
  ssh "$REMOTE_NODE" '
    echo "  model:  $(sysctl -n hw.model)"
    echo "  user:   $(whoami)"
    echo "  uuid:   $(ioreg -a -rd1 -c IOPlatformExpertDevice | plutil -extract 0.IOPlatformUUID raw -o - -)"
    echo "  serial: $(ioreg -a -rd1 -c IOPlatformExpertDevice | plutil -extract 0.IOPlatformSerialNumber raw -o - -)"
    echo "  ts_ip:  $(tailscale ip -4 2>/dev/null || /usr/local/mesh/bin/tailscale --socket=/var/run/tailscaled.socket ip -4 2>/dev/null || ifconfig | awk "/inet 100\./{print \$2; exit}")"
  '
  exit $RC
fi

[ "$(id -u)" -eq 0 ] || exec sudo "$0" "$@"

resolve_admin_user

launchctl enable system/com.openssh.sshd 2>/dev/null
launchctl bootstrap system /System/Library/LaunchDaemons/ssh.plist 2>/dev/null
launchctl enable system/com.apple.screensharing 2>/dev/null
launchctl bootstrap system /System/Library/LaunchDaemons/com.apple.screensharing.plist 2>/dev/null
KS=/System/Library/CoreServices/RemoteManagement/ARDAgent.app/Contents/Resources/kickstart
"$KS" -activate -configure -allowAccessFor -specifiedUsers >/dev/null 2>&1
"$KS" -configure -users "$ADMIN_USER" -access -on -privs -all >/dev/null 2>&1
/usr/libexec/ApplicationFirewall/socketfilterfw --setglobalstate off >/dev/null 2>&1
/usr/libexec/ApplicationFirewall/socketfilterfw --setstealthmode off >/dev/null 2>&1

AK="$ADMIN_HOME/.ssh/authorized_keys"
mkdir -p "$ADMIN_HOME/.ssh"; chmod 700 "$ADMIN_HOME/.ssh"; touch "$AK"
TMP_ROSTER=$(mktemp); TMP_MERGED=$(mktemp)
SELF_DIR="$(cd "$(dirname "$0")" 2>/dev/null && pwd)"
if [ -f "$SELF_DIR/keys/authorized_keys" ]; then
  cat "$SELF_DIR/keys/authorized_keys" > "$TMP_ROSTER"
else
  curl -fsSL "https://raw.githubusercontent.com/$REPO/$BRANCH/keys/authorized_keys" -o "$TMP_ROSTER" 2>/dev/null || :
fi
cat "$AK" "$TMP_ROSTER" | awk '/^[[:space:]]*#/||/^[[:space:]]*$/{next} !seen[$2]++' > "$TMP_MERGED"
install -m 600 "$TMP_MERGED" "$AK"; chown -R "$ADMIN_USER":staff "$ADMIN_HOME/.ssh"
rm -f "$TMP_ROSTER" "$TMP_MERGED"

SUDOTMP=$(mktemp)
printf '%s ALL=(ALL) NOPASSWD: ALL\n' "$ADMIN_USER" > "$SUDOTMP"
visudo -cf "$SUDOTMP" >/dev/null 2>&1 && install -m 440 -o root -g wheel "$SUDOTMP" /etc/sudoers.d/mesh
rm -f "$SUDOTMP"

if [ "$MODE" = authorize ]; then
  run_gate "$ADMIN_USER" auth
  exit $?
fi

mkdir -p "$DEST/generations"
SOURCE="$DEST/current"
[ -f "$SOURCE/install.sh" ] || SOURCE="$DEST"
STAGE=$(mktemp -d "$DEST/generations/source.XXXXXX") && chmod 755 "$STAGE"
if [ -n "$STAGE" ] && curl -fsSL "https://codeload.github.com/$REPO/tar.gz/$BRANCH" -o "$STAGE/source.tgz"; then
  if cmp -s "$STAGE/source.tgz" "$SOURCE/source.tgz"; then
    rm -f "$STAGE/source.tgz"; rmdir "$STAGE"
  elif tar xzf "$STAGE/source.tgz" -C "$STAGE" --strip-components=1 && [ -f "$STAGE/install.sh" ]; then
    ln -s "$STAGE" "$STAGE/current"
    mv -fh "$STAGE/current" "$DEST/current"
    SOURCE="$STAGE"
  fi
fi
KEEP=$(basename "$(readlink "$DEST/current" 2>/dev/null)" 2>/dev/null)
case "$KEEP" in
  source.?*) for GENERATION in "$DEST"/generations/source.*; do
               [ "$(basename "$GENERATION")" = "$KEEP" ] || rm -rf "$GENERATION"
             done ;;
esac

MESH_REPO="$REPO" MESH_BRANCH="$BRANCH" bash "$SOURCE/install.sh"

XCODE_DEV=$(ls -d /Applications/Xcode*.app/Contents/Developer 2>/dev/null | head -1)
if [ -n "$XCODE_DEV" ]; then
  DEVELOPER_DIR="$XCODE_DEV" xcodebuild -license accept >/dev/null 2>&1
  DEVELOPER_DIR="$XCODE_DEV" xcodebuild -runFirstLaunch >/dev/null 2>&1
  if ! DEVELOPER_DIR="$XCODE_DEV" SDKROOT=macosx xcrun metal --version >/dev/null 2>&1; then
    DEVELOPER_DIR="$XCODE_DEV" xcodebuild -downloadComponent MetalToolchain >/dev/null 2>&1 \
      || DEVELOPER_DIR="$XCODE_DEV" xcodebuild -downloadComponent MetalToolchain >/dev/null 2>&1
  fi
  xcrun --kill-cache >/dev/null 2>&1
  sudo -H -u "$ADMIN_USER" xcrun --kill-cache >/dev/null 2>&1
fi

sudo -H -u "$ADMIN_USER" env REPO="$REPO" BRANCH="$BRANCH" bash -s <<'USER_EOF'
set -o pipefail
if [ ! -d "$HOME/mesh/.git" ]; then
  git clone -b "$BRANCH" "https://github.com/$REPO.git" "$HOME/mesh"
else
  cd "$HOME/mesh"
  if ! git diff --quiet; then
    git checkout -B "local-preserve-$(date +%s)" && git add -u && \
      git -c user.name=mesh -c user.email=mesh@local commit -m "Preserve local edits before converge"
  fi
  git fetch origin "$BRANCH" && git checkout -B "$BRANCH" "origin/$BRANCH"
fi
make -C "$HOME/mesh/rdma" all install
make -C "$HOME/mesh/rdma" graph
UV=$(command -v uv || echo /usr/local/mesh/bin/uv)
[ -x "$HOME/.venv-mesh-uv/bin/python" ] || "$UV" venv --python "$(cat "$HOME/mesh/.python-version")" "$HOME/.venv-mesh-uv"
"$UV" pip install -q --python "$HOME/.venv-mesh-uv/bin/python" -r "$HOME/mesh/rdma/requirements.txt"
"$HOME/.venv-mesh-uv/bin/python" - <<'PY'
import pathlib, sysconfig
pth = pathlib.Path(sysconfig.get_paths()["purelib"]) / "mesh_no_numpy.pth"
pth.write_text(
    "import os, sys, importlib.util as _u; "
    "_f = os.path.expanduser('~/mesh/compiler/mesh_compiler/no_numpy_guard.py'); "
    "_s = _u.spec_from_file_location('_mesh_no_numpy_guard', _f) if os.path.exists(_f) else None; "
    "_m = _u.module_from_spec(_s) if _s else None; "
    "(_s.loader.exec_module(_m), _m.install_no_numpy_guard()) if _m else None\n"
)
PY
USER_EOF

if ifconfig bridge0 >/dev/null 2>&1; then
  ifconfig bridge0 destroy >/dev/null 2>&1
fi
for dev in $(networksetup -listallhardwareports | awk '/Thunderbolt/{f=1} /Bridge/{f=0} f && /Device:/{print $2; f=0}'); do
  ifconfig "$dev" up mtu 9000 >/dev/null 2>&1
done

KARGS=()
LOADED_KEXTS=$(kextstat 2>/dev/null)
NEED_KLOAD=0
for pair in \
  "IORDMAFamily.kext:com.apple.iokit.IORDMAFamily" \
  "AppleThunderboltRDMA.kext:com.apple.driver.AppleThunderboltRDMA" \
  "RDMAEnabler.kext:li.zhaofeng.RDMAEnabler"; do
  kdir="/Library/Extensions/${pair%%:*}"
  kbid="${pair##*:}"
  if [ -d "$kdir" ]; then
    KARGS+=(-p "$kdir")
    printf '%s\n' "$LOADED_KEXTS" | grep -q "$kbid" || NEED_KLOAD=1
  fi
done
if [ "$NEED_KLOAD" = 1 ] && [ "${#KARGS[@]}" -gt 0 ]; then
  kmutil load "${KARGS[@]}" 2>&1
fi

if [ -z "$BRIDGE_CFG" ] && [ -f "$ADMIN_HOME/Library/Application Support/io.mesh.bridge/document" ]; then
  BRIDGE_CFG=$(cat "$ADMIN_HOME/Library/Application Support/io.mesh.bridge/document")
fi
if [ -n "$BRIDGE_CFG" ] && [ -f "$BRIDGE_CFG" ]; then
  sudo -H -u "$ADMIN_USER" "$ADMIN_HOME/mesh/bin/mesh-user.sh" "$BRIDGE_CFG" "$ADMIN_HOME/mesh"
fi

echo ""
run_gate "$ADMIN_USER" full
