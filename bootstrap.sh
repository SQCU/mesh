#!/bin/bash
set -o pipefail

REPO="${MESH_REPO:-SQCU/mesh}"
BRANCH="${MESH_BRANCH:-main}"
DEST="${MESH_DEST:-/usr/local/src/mesh}"
MESH_ROOT=/usr/local/mesh
MODE=local
REMOTE_NODE=
BRIDGE_CFG="${MESH_BRIDGE_CONFIG:-}"
KEXT_SRC="${MESH_KEXT_SRC:-m6v3}"

while [ $# -gt 0 ]; do
  case "$1" in
    --check) MODE=check ;;
    --remote) MODE=remote; shift; REMOTE_NODE="${1:-}" ;;
    --bridge-config) shift; BRIDGE_CFG="${1:-}" ;;
    --kext-src) shift; KEXT_SRC="${1:-}" ;;
  esac
  shift
done

run_check() {
  python3 - "$1" <<'PY'
import glob, os, pathlib, plistlib, re, subprocess, sys

admin_user = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else ""

def run(cmd, env=None):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except OSError as exc:
        return -1, "", str(exc)

fails = 0
def check(name, ok, detail=""):
    global fails
    if not ok:
        fails += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:34s} {detail}")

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

_, al_user, _ = run(["defaults", "read", "/Library/Preferences/com.apple.loginwindow", "autoLoginUser"])
kc_exists = run(["sudo", "-n", "test", "-s", "/etc/kcpassword"])[0] == 0
check("Auto-login (kcpassword)", bool(al_user) and "does not exist" not in al_user.lower() and kc_exists, al_user or "unset")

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

xcodes = sorted(glob.glob("/Applications/Xcode*.app/Contents/Developer"))
metal_ok = False
metal_ver = "Xcode missing"
if xcodes:
    env = dict(os.environ, DEVELOPER_DIR=xcodes[0], SDKROOT="macosx")
    rc_m, m_out, m_err = run(["xcrun", "metal", "--version"], env=env)
    metal_ok = rc_m == 0 and "metal" in (m_out + m_err).lower()
    metal_ver = (m_out or m_err).splitlines()[0] if (m_out or m_err) else ""
check("Xcode + MetalToolchain", metal_ok, metal_ver)

home = pathlib.Path(f"/Users/{admin_user}") if admin_user and pathlib.Path(f"/Users/{admin_user}").exists() else pathlib.Path.home()
check("~/mesh on main", run(["git", "-C", str(home / "mesh"), "rev-parse", "--abbrev-ref", "HEAD"])[1] == "main", str(home / "mesh"))
venv = home / ".venv-mesh-uv"
check("~/.venv-mesh-uv + no_numpy.pth",
      (venv / "bin/python").exists() and bool(list((venv / "lib").glob("python*/site-packages/mesh_no_numpy.pth"))),
      str(venv))

print(f"\nRESULT: {'ALL PASSED — SAFE TO RACK' if fails == 0 else f'{fails} FAILED — DO NOT RACK YET'}")
sys.exit(1 if fails else 0)
PY
}

if [ "$MODE" = check ]; then
  ADMIN_USER="$(cat "$MESH_ROOT/admin-user" 2>/dev/null || whoami)"
  run_check "$ADMIN_USER"
  exit $?
fi

if [ "$MODE" = remote ]; then
  [ -n "$REMOTE_NODE" ] || { echo "usage: $0 --remote <ssh-target> [--bridge-config PATH] [--kext-src HOST]" >&2; exit 2; }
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
  RARGS=()
  [ -n "$BRIDGE_CFG" ] && RARGS+=(--bridge-config "$BRIDGE_CFG")
  ssh "$REMOTE_NODE" "sudo MESH_REPO='$REPO' MESH_BRANCH='$BRANCH' MESH_AUTOLOGIN_PW='${MESH_AUTOLOGIN_PW:-}' bash -s -- ${RARGS[*]}" < "$0"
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

echo "==> 1/4  opening the lifeline"
launchctl enable system/com.openssh.sshd 2>/dev/null
launchctl bootstrap system /System/Library/LaunchDaemons/ssh.plist 2>/dev/null
nc -z 127.0.0.1 22 >/dev/null 2>&1 \
  && echo "    sshd listening on :22" \
  || echo "    WARNING sshd did not come up, do not walk away yet"

echo "==> 2/4  fetching $REPO@$BRANCH"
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
  else
    echo "    extraction failed; retaining $SOURCE"
  fi
elif [ -n "$STAGE" ]; then
  echo "    fetch failed; retaining $SOURCE"
fi
KEEP=$(basename "$(readlink "$DEST/current" 2>/dev/null)" 2>/dev/null)
case "$KEEP" in
  source.?*) for GENERATION in "$DEST"/generations/source.*; do
               [ "$(basename "$GENERATION")" = "$KEEP" ] || rm -rf "$GENERATION"
             done ;;
esac

echo "==> 3/4  provisioning"
MESH_REPO="$REPO" MESH_BRANCH="$BRANCH" bash "$SOURCE/install.sh"

ADMIN_USER="$(cat "$MESH_ROOT/admin-user" 2>/dev/null)"
id "$ADMIN_USER" >/dev/null 2>&1 || ADMIN_USER="${MESH_USER:-${SUDO_USER:-$(stat -f%Su /dev/console)}}"
{ [ "$ADMIN_USER" = root ] || ! id "$ADMIN_USER" >/dev/null 2>&1; } && ADMIN_USER=$(dscl . -read /Groups/admin GroupMembership \
  | tr ' ' '\n' | grep -v -E 'GroupMembership:|^root$|^_|^$' | head -1)
ADMIN_HOME=$(eval echo "~$ADMIN_USER")

CUR_AL=$(defaults read /Library/Preferences/com.apple.loginwindow autoLoginUser 2>/dev/null)
if [ -z "$CUR_AL" ] || [ ! -s /etc/kcpassword ]; then
  if [ -n "${MESH_AUTOLOGIN_PW:-}" ] || [ -r /dev/tty ]; then
    [ -x "$SOURCE/enable-autologin.sh" ] && "$SOURCE/enable-autologin.sh" "$ADMIN_USER"
  fi
fi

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
      git -c user.name=mesh -c user.email=mesh@local commit -m "Preserve local edits before bootstrap sync"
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
echo "==> 4/4  pre-rack hard verification gate"
run_check "$ADMIN_USER"
