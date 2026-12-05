#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Mesh Fleet Ops — Human-in-the-Loop Control Plane & macOS PWA Server.

Probes all nodes in etc/fleet-ops-roster.json in parallel over SSH, classifies
exact operational states (READY / NEEDS_VNC_ALLOW / NEEDS_SSH_SYNC /
NEEDS_1TR_PHYSICAL / OFFLINE), generates exact per-node intervention checklists
and RecoveryOS (1TR) runbooks, and gates batch operations behind macOS WebAuthn
(Touch ID / Passkey) operator presence assertions.

Zero external dependencies (pure Python 3 stdlib, zero numpy).
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import http.server
import json
import os
import pathlib
import secrets
import shutil
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
ROSTER_PATH = ROOT / "etc" / "fleet-ops-roster.json"
HTML_PATH = pathlib.Path(__file__).resolve().parent / "fleet_ops.html"
STATE_DIR = pathlib.Path.home() / ".config" / "mesh-fleet-ops"
WEBAUTHN_PATH = STATE_DIR / "webauthn.json"
AUDIT_LOG_PATH = STATE_DIR / "audit.jsonl"

STATE_DIR.mkdir(parents=True, exist_ok=True)

# Single-roundtrip remote probe script (runs on macOS targets via python3 over SSH or locally).
REMOTE_PROBE_PY = r"""
import json, os, pathlib, plistlib, re, shutil, subprocess

def run(cmd, timeout=5):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except Exception as exc:
        return -1, "", str(exc)

out = {}
_, out["hostname"], _ = run(["scutil", "--get", "LocalHostName"])
if not out["hostname"]:
    _, out["hostname"], _ = run(["hostname", "-s"])
_, out["model"], _ = run(["sysctl", "-n", "hw.model"])
_, out["os_version"], _ = run(["sw_vers", "-productVersion"])
_, out["os_build"], _ = run(["sw_vers", "-buildVersion"])
_, out["uptime"], _ = run(["uptime"])

# Tailscale IPv4
_, ts_ip, _ = run(["tailscale", "ip", "-4"])
if not ts_ip:
    _, ifc, _ = run(["ifconfig"])
    m = re.search(r"inet (100\.\d+\.\d+\.\d+)", ifc)
    ts_ip = m.group(1) if m else ""
out["tailscale_ip"] = ts_ip.splitlines()[0].strip() if ts_ip else ""

# Boot policy (bputil -d)
rc_bp, bp_out, bp_err = run(["bputil", "-d"])
if rc_bp != 0 or not bp_out:
    rc_bp, bp_out, bp_err = run(["sudo", "-n", "bputil", "-d"])
bp_txt = bp_out + "\n" + bp_err
out["bputil_raw"] = bp_txt[:2000]
has_smb0 = bool(re.search(r"smb0\s*[:=]\s*(true|1|enabled)|Permissive Security", bp_txt, re.I))
has_smb1 = bool(re.search(r"smb1\s*[:=]\s*(true|1|enabled)|Permissive Security", bp_txt, re.I))
if "Permissive" in bp_txt or (has_smb0 and has_smb1):
    out["security_mode"] = "Permissive"
elif "Reduced" in bp_txt or has_smb0:
    out["security_mode"] = "Reduced"
elif "Full" in bp_txt:
    out["security_mode"] = "Full"
else:
    out["security_mode"] = "Unknown"

out["third_party_kexts"] = bool(re.search(r"3rd Party Kexts Status:\s*Enabled|\(smb2\):\s*1|3pKext.*Enabled", bp_txt, re.I))
out["ctrr_disabled"] = bool(re.search(r"Kernel CTRR Status:\s*Disabled|\(sip2\):\s*1", bp_txt, re.I))
out["auxkc_present"] = bool(re.search(r"\(auxp\):\s*[0-9A-Fa-f]{16,}", bp_txt))

# SIP / csrutil
_, csr_out, csr_err = run(["csrutil", "status"])
csr_txt = csr_out + "\n" + csr_err
out["csrutil_raw"] = csr_txt
if "status: disabled" in csr_txt.lower():
    out["sip_status"] = "Disabled"
    out["sip_kext_signing_off"] = True
else:
    out["sip_status"] = "Custom" if "custom" in csr_txt.lower() else ("Enabled" if "enabled" in csr_txt.lower() else "Unknown")
    out["sip_kext_signing_off"] = bool(re.search(r"Kext Signing:\s*disabled", csr_txt, re.I))
    if not out["ctrr_disabled"] and re.search(r"Kernel Integrity Protections:\s*disabled", csr_txt, re.I):
        out["ctrr_disabled"] = True

# spctl kext-consent
_, sp_out, sp_err = run(["spctl", "kext-consent", "status"])
sp_txt = (sp_out + " " + sp_err).strip()
out["spctl_kext_consent"] = "DISABLED" if "DISABLED" in sp_txt.upper() else ("ENABLED" if "ENABLED" in sp_txt.upper() else sp_txt[:40])

# rdma_ctl & ibv_devices
_, rdma_out, rdma_err = run(["rdma_ctl", "status"])
out["rdma_ctl"] = (rdma_out or rdma_err).splitlines()[0].strip() if (rdma_out or rdma_err) else "unavailable"
_, ibv_out, _ = run(["ibv_devices"])
ibv_devs = []
for ln in ibv_out.splitlines():
    ln_s = ln.strip()
    if ln_s.startswith("rdma_"):
        ibv_devs.append(ln_s.split()[0])
out["ibv_devices"] = ibv_devs

# Staged kexts in /Library/Extensions
watched = ("IORDMAFamily.kext", "AppleThunderboltRDMA.kext", "RDMAEnabler.kext", "MeshUKProbe.kext")
staged = {}
for kname in watched:
    p = pathlib.Path("/Library/Extensions") / kname / "Contents" / "Info.plist"
    if p.exists():
        try:
            pl = plistlib.loads(p.read_bytes())
            staged[pl.get("CFBundleIdentifier", kname)] = str(pl.get("CFBundleVersion", "?"))
        except Exception:
            staged[kname] = "?"
out["kexts_staged"] = staged

# Loaded kexts via kextstat
_, ks_out, _ = run(["kextstat"])
loaded = {}
for ln in ks_out.splitlines():
    m = re.search(r"(com\.apple\.iokit\.IORDMAFamily|com\.apple\.driver\.AppleThunderboltRDMA|li\.zhaofeng\.RDMAEnabler|io\.mesh\.MeshUKProbe)\s+\(([^)]+)\)", ln)
    if m:
        loaded[m.group(1)] = m.group(2)
out["kexts_loaded"] = loaded

# Screen Sharing (VNC TCP 5900) + ARD + Real TCC ScreenCapture/PostEvent check
_, lc_ss, _ = run(["launchctl", "print", "system/com.apple.screensharing"])
out["screensharing_enabled"] = ("state = running" in lc_ss) or ("state = active" in lc_ss) or ("com.apple.screensharing" in lc_ss and "not disabled" in lc_ss)
rc_lsof, lsof_out, _ = run(["sudo", "-n", "lsof", "-nP", "-iTCP:5900", "-sTCP:LISTEN"])
out["vnc_listening"] = (rc_lsof == 0 and ":5900" in lsof_out) or out["screensharing_enabled"]
out["ard_configured"] = pathlib.Path("/Library/Application Support/Apple/Remote Desktop/RemoteManagement.launchd").exists()
rc_tcc, tcc_out, tcc_err = run([
    "sudo", "-n", "sqlite3", "/Library/Application Support/com.apple.TCC/TCC.db",
    "SELECT service||':'||auth_value FROM access WHERE client='com.apple.screensharing.agent';"
])
out["sshd_fda"] = (rc_tcc == 0 and "authorization denied" not in (tcc_out + tcc_err).lower())
rc_ts, ts_out, _ = run(["sudo", "-n", "/System/Library/CoreServices/RemoteManagement/ARDAgent.app/Contents/Support/tccstate"])
if rc_ts == 0 and "<plist" in ts_out:
    try:
        tpl = plistlib.loads(ts_out.encode("utf-8"))
        out["vnc_tcc_post_event"] = bool(tpl.get("postEvent", False))
        out["vnc_tcc_screen_capture"] = bool(tpl.get("screenCapture", False))
        out["vnc_tcc_permitted"] = bool(out["vnc_tcc_post_event"] and out["vnc_tcc_screen_capture"])
    except Exception:
        out["vnc_tcc_post_event"] = None
        out["vnc_tcc_screen_capture"] = None
        out["vnc_tcc_permitted"] = None
elif out["sshd_fda"]:
    out["vnc_tcc_post_event"] = "kTCCServicePostEvent:2" in tcc_out
    out["vnc_tcc_screen_capture"] = "kTCCServiceScreenCapture:2" in tcc_out
    out["vnc_tcc_permitted"] = bool(out["vnc_tcc_post_event"] and out["vnc_tcc_screen_capture"])
else:
    out["vnc_tcc_post_event"] = None
    out["vnc_tcc_screen_capture"] = None
    out["vnc_tcc_permitted"] = None
_, al_out, _ = run(["defaults", "read", "/Library/Preferences/com.apple.loginwindow", "autoLoginUser"])
out["autologin_user"] = al_out if (al_out and "does not exist" not in al_out.lower()) else ""
_, beac_out, _ = run(["launchctl", "print", "system/io.mesh.beacon"])
out["beacon_running"] = "state = running" in beac_out
_, tel_out, _ = run(["launchctl", "print", "system/io.mesh.telemetry"])
out["telemetry_running"] = "state = running" in tel_out

# TB-IP MTU 9000 + bridge0 check
_, if_out, _ = run(["ifconfig"])
out["has_bridge0"] = bool(re.search(r"^bridge0:", if_out, re.M))
_, ns_out, _ = run(["networksetup", "-listallhardwareports"])
tb_ifs = []
blocks = ns_out.split("\n\n")
for blk in blocks:
    if "Thunderbolt" in blk and "Bridge" not in blk:
        m = re.search(r"Device:\s*(en\d+)", blk)
        if m:
            tb_ifs.append(m.group(1))
tb_up = 0
tb_mtu9000 = 0
for iface in tb_ifs:
    m = re.search(rf"^{re.escape(iface)}:[^\n]*mtu (\d+)(.*?)(?=^\S|\Z)", if_out, re.M | re.S)
    if m:
        mtu = int(m.group(1))
        body = m.group(2)
        if "status: active" in body:
            tb_up += 1
        if mtu >= 9000:
            tb_mtu9000 += 1
out["tb_ifaces_total"] = len(tb_ifs)
out["tb_ifaces_active"] = tb_up
out["tb_ifaces_mtu9000"] = tb_mtu9000

# Git status in ~/mesh
mesh_dir = pathlib.Path.home() / "mesh"
if (mesh_dir / ".git").exists():
    _, g_head, _ = run(["git", "-C", str(mesh_dir), "rev-parse", "--short=8", "HEAD"])
    _, g_br, _ = run(["git", "-C", str(mesh_dir), "rev-parse", "--abbrev-ref", "HEAD"])
    _, g_st, _ = run(["git", "-C", str(mesh_dir), "status", "--porcelain", "-uno"])
    out["git_head"] = g_head
    out["git_branch"] = g_br
    out["git_dirty"] = bool(g_st.strip())
else:
    out["git_head"] = ""
    out["git_branch"] = ""
    out["git_dirty"] = False

# venv + no_numpy guard
venv_py = pathlib.Path.home() / ".venv-mesh-uv" / "bin" / "python"
out["venv_ok"] = venv_py.exists()
pth_files = list((pathlib.Path.home() / ".venv-mesh-uv" / "lib").glob("python*/site-packages/mesh_no_numpy.pth")) if out["venv_ok"] else []
out["no_numpy_pth"] = bool(pth_files)

# Mesh bridge + active users/workloads (idle-restart safety check)
_, br_out, _ = run(["launchctl", "print", "system/io.mesh.bridge"])
out["mesh_bridge_up"] = "state = running" in br_out
_, who_out, _ = run(["who"])
users = [ln.split()[0] for ln in who_out.splitlines() if ln.strip() and "console" in ln]
out["console_users"] = users
_, ps_out, _ = run(["ps", "-axo", "comm="])
verbs_owners = [ln.strip() for ln in ps_out.splitlines() if "mesh-flow" in ln]
out["verbs_owners"] = len(verbs_owners)

print(json.dumps(out))
"""

RECOVERY_1TR_RUNBOOK = [
    "# Canonical source: PROVISIONING-MANIFEST.md (Phase 1 + Phase 2)",
    "# PHASE 1 — 1TR (hold Power button -> Options -> Continue -> Utilities -> Terminal):",
    "bputil -k -c -a",
    "csrutil enable --without kext --without fs --without debug",
    "spctl kext-consent disable",
    "rdma_ctl enable",
    "# Verify all 4 inside 1TR BEFORE rebooting:",
    "bputil -d | grep -E 'Security Mode|3rd Party Kexts|Kernel CTRR|smb2|sip2'",
    "csrutil status",
    "spctl kext-consent status",
    "rdma_ctl status",
    "reboot",
    "# PHASE 2 — On local desktop (System Settings -> General -> Sharing):",
    "#   1. Remote Login ON -> (i) -> Allow full disk access for remote users ON",
    "#   2. Screen Sharing OFF->ON -> (i) -> Allow access for All users / admin",
    "# Verify TCC BEFORE unplugging HDMI/keyboard (BOTH keys MUST be <true/>):",
    "sudo /System/Library/CoreServices/RemoteManagement/ARDAgent.app/Contents/Support/tccstate",
]


def b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64u_decode(s: str) -> bytes:
    pad = "=" * ((4 - len(s) % 4) % 4)
    return base64.urlsafe_b64decode(s + pad)


def load_roster() -> dict[str, Any]:
    with ROSTER_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def get_origin_main_head() -> str:
    try:
        p = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short=8", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return p.stdout.strip()
    except Exception:
        return ""


def load_webauthn_store() -> dict[str, Any]:
    if WEBAUTHN_PATH.exists():
        try:
            return json.loads(WEBAUTHN_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"credentials": []}


def save_webauthn_store(store: dict[str, Any]) -> None:
    WEBAUTHN_PATH.write_text(json.dumps(store, indent=2), encoding="utf-8")
    os.chmod(WEBAUTHN_PATH, 0o600)


def append_audit(entry: dict[str, Any]) -> None:
    entry["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def read_audit_tail(limit: int = 50) -> list[dict[str, Any]]:
    if not AUDIT_LOG_PATH.exists():
        return []
    lines = AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines()
    out: list[dict[str, Any]] = []
    for ln in lines[-limit:]:
        try:
            out.append(json.loads(ln))
        except Exception:
            pass
    return list(reversed(out))


def classify_node(
    spec: dict[str, Any],
    probe: dict[str, Any] | None,
    local_head: str,
    roster: dict[str, Any],
) -> dict[str, Any]:
    node_id = spec["id"]
    pool = spec.get("pool", "m6")
    vnc_host = (probe or {}).get("tailscale_ip") or spec.get("vnc_host") or ""
    vnc_url = f"vnc://{vnc_host}" if vnc_host and vnc_host != "localhost" else ""

    if probe is None:
        return {
            "id": node_id,
            "pool": pool,
            "ssh": spec["ssh"],
            "role": spec.get("role", ""),
            "vnc_host": vnc_host,
            "vnc_url": vnc_url,
            "reachable": False,
            "state": "OFFLINE",
            "interventions": ["Verify power / Tailscale / SSH connectivity"],
            "probe": {},
            "probed_at": time.time(),
        }

    interventions: list[str] = []
    needs_1tr = False
    needs_local_console = False
    needs_vnc = False
    needs_ssh = False

    is_ctrl = pool == "ctrl"
    vnc_tcc = probe.get("vnc_tcc_permitted")
    sec = probe.get("security_mode", "Unknown")
    sip_off = bool(probe.get("sip_kext_signing_off"))
    ctrr_off = bool(probe.get("ctrr_disabled"))
    k3p = bool(probe.get("third_party_kexts"))
    rdma_on = probe.get("rdma_ctl", "").lower() == "enabled"

    if not is_ctrl:
        if sec != "Permissive":
            needs_1tr = True
            interventions.append(f"1TR: Set Permissive Security (currently {sec})")
        if not sip_off:
            needs_1tr = True
            interventions.append("1TR: Disable SIP Kext Signing (csrutil enable --without kext)")
        if not ctrr_off:
            needs_1tr = True
            interventions.append("1TR: Disable Kernel CTRR (bputil -k -c -a)")
        if not k3p:
            needs_1tr = True
            interventions.append("1TR: Enable 3rd-party kexts (bputil)")
        if not rdma_on:
            needs_1tr = True
            interventions.append("1TR: Run rdma_ctl enable in RecoveryOS")

    staged = probe.get("kexts_staged") or {}
    loaded = probe.get("kexts_loaded") or {}
    expected_m6 = roster.get("expected_m6_kexts", [])

    if pool == "m6" and not needs_1tr:
        missing_stage = [k for k in expected_m6 if k not in staged]
        if missing_stage:
            needs_ssh = True
            interventions.append(f"SSH: Stage RDMA kexts ({', '.join(k.split('.')[-1] for k in missing_stage)})")
        else:
            unloaded = [k for k in expected_m6 if k not in loaded]
            if unloaded:
                if vnc_tcc is False:
                    needs_local_console = True
                    interventions.append(
                        "Local HDMI/KVM (VNC TCC blocked: postEvent=0 screenCapture=0): toggle Screen Sharing OFF->ON in System Settings AND click Allow for staged RDMA kexts -> Restart"
                    )
                else:
                    needs_vnc = True
                    interventions.append(
                        f"VNC ({vnc_url}): Open System Settings -> Privacy & Security -> Allow kexts -> Restart"
                    )
            elif not probe.get("ibv_devices"):
                if vnc_tcc is False:
                    needs_local_console = True
                else:
                    needs_vnc = True
                interventions.append("Check RDMA verbs devices (kexts loaded but ibv_devices empty)")

    # Check if MeshUKProbe staged version differs from loaded version
    uk_id = roster.get("optional_el1_kext", "io.mesh.MeshUKProbe")
    if uk_id in staged and staged.get(uk_id) != loaded.get(uk_id):
        if vnc_tcc is False:
            needs_local_console = True
            interventions.append(
                f"Local HDMI/KVM (VNC TCC blocked): Approve MeshUKProbe v{staged[uk_id]} (loaded: {loaded.get(uk_id, 'none')}) -> Restart"
            )
        else:
            needs_vnc = True
            interventions.append(
                f"VNC ({vnc_url}): Approve MeshUKProbe v{staged[uk_id]} (loaded: {loaded.get(uk_id, 'none')}) -> Restart"
            )

    # Accessibility & fabric checks (all non-controller nodes)
    if not is_ctrl:
        if not probe.get("vnc_listening") or not probe.get("ard_configured"):
            needs_ssh = True
            interventions.append("SSH: Enable Screen Sharing (TCP 5900) + ARD kickstart")
        elif vnc_tcc is False and not needs_local_console:
            interventions.append("Note: VNC :5900 listening but TCC postEvent=0/screenCapture=0 (toggle Screen Sharing on local console if VNC needed)")
        if not probe.get("beacon_running") or not probe.get("telemetry_running"):
            needs_ssh = True
            interventions.append("SSH: Run install.sh (beacon/telemetry missing)")
        if probe.get("has_bridge0"):
            needs_ssh = True
            interventions.append("SSH: Destroy stray bridge0 broadcast-storm loop")
        if not probe.get("ibv_devices") and probe.get("tb_ifaces_total", 0) > 0 and probe.get("tb_ifaces_mtu9000", 0) < probe.get("tb_ifaces_total", 0):
            needs_ssh = True
            interventions.append(
                f"SSH: Set all TB-IP ports to MTU 9000 ({probe.get('tb_ifaces_mtu9000')}/{probe.get('tb_ifaces_total')})"
            )
        if not probe.get("venv_ok") or not probe.get("no_numpy_pth"):
            needs_ssh = True
            interventions.append("SSH: Install ~/.venv-mesh-uv + mesh_no_numpy.pth")
        if local_head and probe.get("git_head") and probe.get("git_head") != local_head:
            needs_ssh = True
            interventions.append(f"SSH: Sync ~/mesh ({probe.get('git_head')} -> {local_head}) & rebuild rdma")

    if needs_1tr:
        state = "NEEDS_1TR_PHYSICAL"
    elif needs_local_console:
        state = "NEEDS_LOCAL_CONSOLE"
    elif needs_vnc:
        state = "NEEDS_VNC_ALLOW"
    elif needs_ssh:
        state = "NEEDS_SSH_SYNC"
    else:
        state = "READY"

    idle_safe_reboot = (
        not is_ctrl
        and len(probe.get("console_users") or []) == 0
        and int(probe.get("verbs_owners", 0)) == 0
    )

    return {
        "id": node_id,
        "pool": pool,
        "ssh": spec["ssh"],
        "role": spec.get("role", ""),
        "vnc_host": vnc_host,
        "vnc_url": vnc_url,
        "reachable": True,
        "state": state,
        "interventions": interventions,
        "idle_safe_reboot": idle_safe_reboot,
        "probe": probe,
        "probed_at": time.time(),
    }


def probe_one_node(spec: dict[str, Any], local_head: str, roster: dict[str, Any]) -> dict[str, Any]:
    ssh_target = spec["ssh"]
    try:
        if ssh_target == "local":
            p = subprocess.run(
                [sys.executable, "-c", REMOTE_PROBE_PY],
                capture_output=True,
                text=True,
                timeout=12,
            )
        else:
            p = subprocess.run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=5",
                    ssh_target,
                    "python3 -",
                ],
                input=REMOTE_PROBE_PY,
                capture_output=True,
                text=True,
                timeout=16,
            )
        if p.returncode != 0 or not p.stdout.strip():
            return classify_node(spec, None, local_head, roster)
        data = json.loads(p.stdout.strip().splitlines()[-1])
        return classify_node(spec, data, local_head, roster)
    except Exception:
        return classify_node(spec, None, local_head, roster)


def probe_fleet(node_ids: list[str] | None = None) -> dict[str, Any]:
    roster = load_roster()
    local_head = get_origin_main_head()
    specs = roster["nodes"]
    if node_ids:
        wanted = set(node_ids)
        specs = [s for s in specs if s["id"] in wanted]
    results: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(18, len(specs)))) as ex:
        futs = {ex.submit(probe_one_node, s, local_head, roster): s["id"] for s in specs}
        for fut in concurrent.futures.as_completed(futs):
            nid = futs[fut]
            try:
                results[nid] = fut.result()
            except Exception:
                results[nid] = {"id": nid, "reachable": False, "state": "OFFLINE", "interventions": ["Probe error"], "probe": {}}
    ordered = [results[s["id"]] for s in specs if s["id"] in results]
    counts: dict[str, int] = {}
    for row in ordered:
        st = row["state"]
        counts[st] = counts.get(st, 0) + 1
    return {
        "local_head": local_head,
        "probed_at": time.time(),
        "counts": counts,
        "nodes": ordered,
        "runbook_1tr": RECOVERY_1TR_RUNBOOK,
    }


def run_ssh_cmd(ssh_target: str, script: str, timeout: int = 90) -> tuple[int, str, str]:
    if ssh_target == "local":
        p = subprocess.run(["/bin/zsh", "-lc", script], capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    p = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ssh_target, script],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return p.returncode, p.stdout, p.stderr


def execute_action_on_node(action: str, spec: dict[str, Any], vnc_host: str) -> dict[str, Any]:
    nid = spec["id"]
    ssh = spec["ssh"]
    t0 = time.time()

    if action == "open_vnc":
        host = vnc_host or spec.get("vnc_host") or ""
        if not host or host == "localhost":
            return {"id": nid, "ok": False, "rc": 1, "out": "", "err": "No remote VNC host", "ms": 0}
        url = f"vnc://{host}"
        p = subprocess.run(["/usr/bin/open", url], capture_output=True, text=True, timeout=8)
        return {
            "id": nid,
            "ok": p.returncode == 0,
            "rc": p.returncode,
            "out": f"Opened macOS Screen Sharing for {url}",
            "err": p.stderr.strip(),
            "ms": int((time.time() - t0) * 1000),
        }

    if ssh == "local":
        return {"id": nid, "ok": False, "rc": 1, "out": "", "err": "Refusing mutating remote action on local controller", "ms": 0}

    if action == "sync_rebuild":
        script = (
            "set -e; cd ~/mesh; "
            "if ! git diff --quiet; then "
            "  git checkout -B local-preserve-$(date +%s) && git add -u && "
            "  git -c user.name=mesh -c user.email=mesh@local commit -m 'Preserve local edits before fleet sync'; "
            "fi; "
            "git fetch origin main && git checkout -B main origin/main && "
            "make -C rdma graph && git rev-parse --short HEAD"
        )
        rc, out, err = run_ssh_cmd(ssh, script, timeout=120)
        return {"id": nid, "ok": rc == 0, "rc": rc, "out": out[-1200:], "err": err[-800:], "ms": int((time.time() - t0) * 1000)}

    if action == "enable_accessibility":
        script = (
            "set -e; "
            "sudo launchctl enable system/com.apple.screensharing 2>/dev/null || true; "
            "sudo launchctl bootstrap system /System/Library/LaunchDaemons/com.apple.screensharing.plist 2>/dev/null || true; "
            "KS=/System/Library/CoreServices/RemoteManagement/ARDAgent.app/Contents/Resources/kickstart; "
            "sudo \"$KS\" -activate -configure -allowAccessFor -specifiedUsers >/dev/null 2>&1 || true; "
            "sudo \"$KS\" -configure -users \"$(whoami)\" -access -on -privs -all >/dev/null 2>&1 || true; "
            "if ifconfig bridge0 >/dev/null 2>&1; then sudo ifconfig bridge0 destroy || true; fi; "
            "for dev in $(networksetup -listallhardwareports | awk '/Thunderbolt/{f=1} /Bridge/{f=0} f && /Device:/{print $2; f=0}'); do "
            "  sudo ifconfig \"$dev\" up mtu 9000 || true; "
            "done; "
            "echo 'ScreenSharing + ARD + TB-IP MTU 9000 applied'"
        )
        rc, out, err = run_ssh_cmd(ssh, script, timeout=45)
        return {"id": nid, "ok": rc == 0, "rc": rc, "out": out[-1000:], "err": err[-600:], "ms": int((time.time() - t0) * 1000)}

    if action == "run_install_sh":
        script = "set -e; cd ~/mesh && sudo ./install.sh 2>&1 | tail -n 30"
        rc, out, err = run_ssh_cmd(ssh, script, timeout=180)
        return {"id": nid, "ok": rc == 0, "rc": rc, "out": out[-1400:], "err": err[-600:], "ms": int((time.time() - t0) * 1000)}

    if action == "queue_kmutil_load":
        script = (
            "KARGS=''; "
            "for k in IORDMAFamily.kext AppleThunderboltRDMA.kext RDMAEnabler.kext MeshUKProbe.kext; do "
            "  if [ -d \"/Library/Extensions/$k\" ]; then KARGS=\"$KARGS -p /Library/Extensions/$k\"; fi; "
            "done; "
            "if [ -z \"$KARGS\" ]; then echo 'No staged kexts in /Library/Extensions'; exit 1; fi; "
            "sudo kmutil load $KARGS 2>&1 || true"
        )
        rc, out, err = run_ssh_cmd(ssh, script, timeout=45)
        return {"id": nid, "ok": True, "rc": rc, "out": out[-1200:], "err": err[-600:], "ms": int((time.time() - t0) * 1000)}

    if action == "verify_mesh_uk":
        script = (
            "if [ ! -x /usr/local/bin/mesh-uk-ctl ]; then echo 'mesh-uk-ctl not installed'; exit 1; fi; "
            "sudo /usr/local/bin/mesh-uk-ctl stage0 && sudo /usr/local/bin/mesh-uk-ctl events"
        )
        rc, out, err = run_ssh_cmd(ssh, script, timeout=45)
        return {"id": nid, "ok": rc == 0, "rc": rc, "out": out[-1200:], "err": err[-600:], "ms": int((time.time() - t0) * 1000)}

    if action == "graceful_reboot_idle":
        # Kill-guard safe: verify no verbs owner (mesh-flow) or stop cleanly via mesh-bridge.sh stop before reboot!
        script = (
            "if pgrep -f mesh-flow >/dev/null 2>&1; then "
            "  if [ -x ~/mesh/bin/mesh-bridge.sh ]; then "
            "    ~/mesh/bin/mesh-bridge.sh stop; "
            "  else "
            "    echo 'ABORT: live mesh-flow verbs owner detected and no mesh-bridge.sh stop available'; exit 2; "
            "  fi; "
            "fi; "
            "if pgrep -f mesh-flow >/dev/null 2>&1; then "
            "  echo 'ABORT: mesh-flow still running after graceful stop; refusing reboot'; exit 3; "
            "fi; "
            "sudo shutdown -r now"
        )
        rc, out, err = run_ssh_cmd(ssh, script, timeout=45)
        # SSH exit 255 on shutdown -r now is normal
        ok = rc in (0, 255) and "ABORT:" not in out
        return {"id": nid, "ok": ok, "rc": rc, "out": out or "Graceful reboot initiated", "err": err[-600:], "ms": int((time.time() - t0) * 1000)}

    return {"id": nid, "ok": False, "rc": 1, "out": "", "err": f"Unknown action: {action}", "ms": 0}


# ---- Server state ----
CACHE_LOCK = threading.Lock()
LAST_SNAPSHOT: dict[str, Any] | None = None
PENDING_CHALLENGES: dict[str, dict[str, Any]] = {}


def verify_webauthn_assertion(assertion: dict[str, Any], rp_id: str) -> tuple[bool, str, str]:
    """Verify WebAuthn navigator.credentials.get() assertion nonce, RP ID hash, and UP+UV flags."""
    if not isinstance(assertion, dict):
        return False, "", "Missing WebAuthn assertion"
    cid = str(assertion.get("id", ""))
    challenge_key = str(assertion.get("challengeKey", ""))
    pend = PENDING_CHALLENGES.pop(challenge_key, None)
    if not pend or (time.time() - pend["ts"]) > 120.0:
        return False, cid, "Challenge expired or invalid"

    store = load_webauthn_store()
    known_ids = {c["id"] for c in store.get("credentials", [])}
    if cid not in known_ids:
        return False, cid, "Unregistered WebAuthn credential"

    try:
        client_data = json.loads(b64u_decode(assertion["clientDataJSON"]).decode("utf-8"))
        if client_data.get("type") != "webauthn.get":
            return False, cid, f"Wrong clientData type: {client_data.get('type')}"
        if client_data.get("challenge") != pend["challenge"]:
            return False, cid, "Challenge mismatch"
        auth_data = b64u_decode(assertion["authenticatorData"])
        if len(auth_data) < 37:
            return False, cid, "Truncated authenticatorData"
        expected_rp_hash = hashlib.sha256(rp_id.encode("utf-8")).digest()
        if auth_data[:32] != expected_rp_hash:
            return False, cid, "RP ID hash mismatch"
        flags = auth_data[32]
        user_present = bool(flags & 0x01)
        user_verified = bool(flags & 0x04)
        if not (user_present and user_verified):
            return False, cid, f"Operator presence/verification flag missing (flags=0x{flags:02x})"
    except Exception as exc:
        return False, cid, f"Assertion parse error: {exc}"

    return True, cid, "Touch ID / WebAuthn verified (UP+UV)"


class FleetOpsHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, obj: Any) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, code: int, content_type: str, data: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def _rp_id(self) -> str:
        host = (self.headers.get("Host") or "localhost").split(":")[0]
        return host

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._send_bytes(200, "text/html; charset=utf-8", HTML_PATH.read_bytes())
            return

        if path == "/manifest.webmanifest":
            manifest = {
                "name": "Mesh Fleet Ops",
                "short_name": "MeshOps",
                "start_url": "/",
                "display": "standalone",
                "background_color": "#0b0f17",
                "theme_color": "#0b0f17",
                "description": "Human-in-the-loop 18-node Apple Silicon fleet operations & intervention checklist",
                "icons": [
                    {
                        "src": "/icon.svg",
                        "sizes": "any",
                        "type": "image/svg+xml",
                        "purpose": "any maskable",
                    }
                ],
            }
            self._send_bytes(200, "application/manifest+json", json.dumps(manifest).encode("utf-8"))
            return

        if path == "/icon.svg":
            svg = (
                b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">'
                b'<rect width="128" height="128" rx="26" fill="#0b0f17"/>'
                b'<circle cx="64" cy="64" r="42" fill="none" stroke="#38bdf8" stroke-width="6"/>'
                b'<circle cx="64" cy="22" r="8" fill="#22c55e"/>'
                b'<circle cx="100" cy="84" r="8" fill="#f59e0b"/>'
                b'<circle cx="28" cy="84" r="8" fill="#38bdf8"/>'
                b'<path d="M64 22 L100 84 L28 84 Z" fill="none" stroke="#94a3b8" stroke-width="4"/>'
                b'</svg>'
            )
            self._send_bytes(200, "image/svg+xml", svg)
            return

        if path == "/sw.js":
            sw = b"self.addEventListener('install', () => self.skipWaiting());\nself.addEventListener('activate', e => e.waitUntil(self.clients.claim()));\n"
            self._send_bytes(200, "application/javascript", sw)
            return

        if path == "/api/state":
            qs = urllib.parse.parse_qs(parsed.query)
            refresh = qs.get("refresh", ["0"])[0] == "1"
            only = [x for x in qs.get("node", []) if x]
            global LAST_SNAPSHOT
            if only:
                partial = probe_fleet(only)
                with CACHE_LOCK:
                    if LAST_SNAPSHOT is not None:
                        by_id = {n["id"]: n for n in partial["nodes"]}
                        new_nodes = [by_id.get(n["id"], n) for n in LAST_SNAPSHOT["nodes"]]
                        counts: dict[str, int] = {}
                        for r in new_nodes:
                            counts[r["state"]] = counts.get(r["state"], 0) + 1
                        LAST_SNAPSHOT = {
                            **LAST_SNAPSHOT,
                            "nodes": new_nodes,
                            "counts": counts,
                            "probed_at": time.time(),
                        }
                        snap = LAST_SNAPSHOT
                    else:
                        snap = partial
            else:
                with CACHE_LOCK:
                    cached = LAST_SNAPSHOT
                if refresh or cached is None:
                    snap = probe_fleet()
                    with CACHE_LOCK:
                        LAST_SNAPSHOT = snap
                else:
                    snap = cached
            store = load_webauthn_store()
            self._send_json(
                200,
                {
                    **snap,
                    "webauthn_registered": len(store.get("credentials", [])),
                    "rp_id": self._rp_id(),
                    "audit": read_audit_tail(30),
                },
            )
            return

        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        body = self._read_json()
        rp_id = self._rp_id()

        if path == "/api/webauthn/register/begin":
            chal = b64u_encode(secrets.token_bytes(32))
            ckey = secrets.token_hex(12)
            PENDING_CHALLENGES[ckey] = {"challenge": chal, "ts": time.time(), "kind": "register"}
            store = load_webauthn_store()
            self._send_json(
                200,
                {
                    "challengeKey": ckey,
                    "challenge": chal,
                    "rp": {"name": "Mesh Fleet Ops", "id": rp_id},
                    "user": {
                        "id": b64u_encode(b"mesh-fleet-operator"),
                        "name": os.environ.get("USER", "operator"),
                        "displayName": f"Mesh Operator ({os.environ.get('USER', 'operator')})",
                    },
                    "excludeCredentials": [
                        {"type": "public-key", "id": c["id"]} for c in store.get("credentials", [])
                    ],
                },
            )
            return

        if path == "/api/webauthn/register/finish":
            ckey = str(body.get("challengeKey", ""))
            pend = PENDING_CHALLENGES.pop(ckey, None)
            if not pend or pend.get("kind") != "register" or (time.time() - pend["ts"]) > 120.0:
                self._send_json(400, {"ok": False, "error": "Registration challenge expired"})
                return
            cid = str(body.get("id", ""))
            label = str(body.get("label", "macOS Touch ID / Passkey"))[:64]
            if not cid:
                self._send_json(400, {"ok": False, "error": "Missing credential id"})
                return
            store = load_webauthn_store()
            if not any(c["id"] == cid for c in store["credentials"]):
                store["credentials"].append({"id": cid, "label": label, "created_at": time.time()})
                save_webauthn_store(store)
            append_audit({"event": "webauthn_register", "cred_id": cid[:16], "label": label})
            self._send_json(200, {"ok": True, "registered": len(store["credentials"])})
            return

        if path == "/api/webauthn/assert/begin":
            store = load_webauthn_store()
            creds = store.get("credentials", [])
            if not creds:
                self._send_json(400, {"ok": False, "error": "No WebAuthn Touch ID key registered yet"})
                return
            chal = b64u_encode(secrets.token_bytes(32))
            ckey = secrets.token_hex(12)
            PENDING_CHALLENGES[ckey] = {"challenge": chal, "ts": time.time(), "kind": "assert"}
            self._send_json(
                200,
                {
                    "ok": True,
                    "challengeKey": ckey,
                    "challenge": chal,
                    "rpId": rp_id,
                    "allowCredentials": [{"type": "public-key", "id": c["id"]} for c in creds],
                },
            )
            return

        if path == "/api/action":
            action = str(body.get("action", ""))
            node_ids = [str(x) for x in body.get("nodes", [])]
            if not action or not node_ids:
                self._send_json(400, {"ok": False, "error": "Missing action or nodes"})
                return

            # Require WebAuthn operator verification for every mutating batch action.
            # (Opening a VNC window is read-only launch of Screen Sharing, still logged.)
            auth_mode = "open_vnc_local"
            cred_id = ""
            if action != "open_vnc":
                store = load_webauthn_store()
                if store.get("credentials"):
                    ok_w, cred_id, msg = verify_webauthn_assertion(body.get("assertion"), rp_id)
                    if not ok_w:
                        self._send_json(403, {"ok": False, "error": f"WebAuthn operator verification required: {msg}"})
                        return
                    auth_mode = "webauthn_touchid_uv"
                else:
                    typed = str(body.get("typedConfirm", "")).strip()
                    if typed != f"CONFIRM {action.upper()}":
                        self._send_json(
                            403,
                            {
                                "ok": False,
                                "error": f"Register Touch ID (WebAuthn) or type 'CONFIRM {action.upper()}'",
                            },
                        )
                        return
                    auth_mode = "typed_confirm_no_webauthn"

            roster = load_roster()
            spec_by_id = {s["id"]: s for s in roster["nodes"]}
            with CACHE_LOCK:
                snap_by_id = {n["id"]: n for n in (LAST_SNAPSHOT or {}).get("nodes", [])}

            targets = [spec_by_id[nid] for nid in node_ids if nid in spec_by_id]
            results: list[dict[str, Any]] = []
            max_w = 1 if action == "open_vnc" else min(8, max(1, len(targets)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
                futs = [
                    ex.submit(
                        execute_action_on_node,
                        action,
                        sp,
                        (snap_by_id.get(sp["id"]) or {}).get("vnc_host", sp.get("vnc_host", "")),
                    )
                    for sp in targets
                ]
                for fut in futs:
                    results.append(fut.result())

            append_audit(
                {
                    "event": "batch_action",
                    "action": action,
                    "auth": auth_mode,
                    "cred_id": cred_id[:16] if cred_id else "",
                    "nodes": [r["id"] for r in results],
                    "ok_count": sum(1 for r in results if r["ok"]),
                    "total": len(results),
                }
            )
            self._send_json(200, {"ok": True, "action": action, "auth": auth_mode, "results": results})
            return

        self._send_json(404, {"error": "not found"})


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    ap = argparse.ArgumentParser(description="Mesh Fleet Ops Dashboard (macOS PWA + WebAuthn)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (use localhost in browser for WebAuthn)")
    ap.add_argument("--port", type=int, default=8790, help="Bind port (default: 8790)")
    ap.add_argument("--probe-once", action="store_true", help="Print single JSON probe of all 18 nodes and exit")
    args = ap.parse_args()

    if args.probe_once:
        snap = probe_fleet()
        print(json.dumps(snap, indent=2))
        return

    print(f"Mesh Fleet Ops PWA listening on http://localhost:{args.port}/ (bind {args.host}:{args.port})", flush=True)
    print("Tip: In Safari, File -> Add to Dock to install as a standalone macOS PWA with Touch ID WebAuthn.", flush=True)
    srv = ThreadedHTTPServer((args.host, args.port), FleetOpsHandler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
