# SPDX-License-Identifier: Apache-2.0
"""Compact Apple Silicon AIR64 target capability & toolchain descriptor."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .hardware_model import NodeArch

DEFAULT_CAPABILITIES_PATH = Path(__file__).resolve().parents[2] / "etc" / "air-capabilities.json"


@dataclass(frozen=True)
class AirToolchain:
    developer_dir: str
    tool_dir: str
    air_as: str
    air_opt: str
    metallib: str
    air_validate: str | None

    @property
    def toolchain_hash(self) -> str:
        h = hashlib.sha256()
        for p in (self.air_as, self.air_opt, self.metallib, self.air_validate or ""):
            h.update(p.encode("utf-8"))
            try:
                st = os.stat(p)
                h.update(f":{st.st_size}:{st.st_mtime_ns}".encode("ascii"))
            except OSError:
                pass
            h.update(b"\x00")
        return h.hexdigest()[:16]


@dataclass(frozen=True)
class AirCapability:
    key: str
    os_product_version: str
    os_build_version: str
    apple_silicon_capability: str
    gpu_arch: str
    gpu_cores: int
    abi_version: int
    air_version: tuple[int, int, int]
    metal_language_version: tuple[int, int, int]
    sdk_version: tuple[int, int]
    target_triple: str
    datalayout: str
    dtype_codes: dict[str, int]
    tensor_dtype_codes: dict[str, int]
    features: dict[str, bool]
    sme_units: int = 2
    ane_cores: int = 16

    def has_feature(self, name: str) -> bool:
        return bool(self.features.get(name, False))

    @property
    def as4_ridgeline_rates(self) -> dict[str, float]:
        s = max(1.0, float(self.ane_cores) / 16.0)
        return {"gpu_i8": max(1.0, self.gpu_cores * 0.365), "gpu_bf16": max(1.0, self.gpu_cores * 0.385), "sme_i8": max(1.0, self.sme_units * 3.45), "sme_bf16": max(1.0, self.sme_units * 2.15), "ane_i8": 11.0 * s, "ane_i4": 14.0 * s, "ane_bf16": 8.0 * s}


def _cmd_out(cmd: list[str], *, timeout: float = 2.0, env: dict[str, str] | None = None) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=timeout, env=env).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


@lru_cache(maxsize=1)
def _host_p_cores() -> int:
    raw = _cmd_out(["sysctl", "-n", "hw.perflevel0.physicalcpu"])
    return int(raw) if raw.isdigit() else 0


@lru_cache(maxsize=1)
def _sp_displays() -> str:
    return _cmd_out(["system_profiler", "SPDisplaysDataType"], timeout=5.0)


@lru_cache(maxsize=1)
def detect_host_sme_units() -> int:
    p = _host_p_cores()
    return max(1, p // 4) if p > 0 else 0


@lru_cache(maxsize=1)
def detect_host_ane_cores() -> int:
    p = _host_p_cores()
    return 32 if p >= 16 else (16 if p > 0 else 0)


@lru_cache(maxsize=1)
def detect_host_gpu_cores() -> int:
    m = re.search(r"Total Number of Cores:\s*(\d+)", _sp_displays())
    return int(m.group(1)) if m else 0


def query_host_wired_headroom_bytes(resident_weight_bytes: int, *, mesh0_arena_bytes: int = 2 * 1024**3, safety_margin_bytes: int = 0) -> int | None:
    if sys.platform != "darwin":
        return None
    for key, extra in (("iogpu.wired_lwm_mb", int(safety_margin_bytes)), ("iogpu.wired_limit_mb", int(safety_margin_bytes) + 2 * 1024**3)):
        raw = _cmd_out(["sysctl", "-n", key], timeout=1.0)
        if raw.isdigit() and int(raw) > 0:
            return max(0, int(raw) * 1024 * 1024 - int(resident_weight_bytes) - int(mesh0_arena_bytes) - extra)
    return None


@lru_cache(maxsize=1)
def detect_host_identity() -> tuple[str, str, str]:
    m = re.search(r"Chipset Model:\s*(.+)", _sp_displays())
    return _cmd_out(["sw_vers", "-productVersion"]), _cmd_out(["sw_vers", "-buildVersion"]), (m.group(1).strip() if m else "")


def load_capabilities_db(path: Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_CAPABILITIES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_air_capability(
    key: str,
    rec: dict[str, Any],
    *,
    gpu_cores: int | None = None,
    sme_units: int | None = None,
    ane_cores: int | None = None,
) -> AirCapability:
    abi = rec["tensorops_abi"]
    av, mv, sv = rec["air_version"], rec["metal_language_version"], rec["sdk_version"]
    return AirCapability(
        key,
        str(rec["os_product_version"]),
        str(rec["os_build_version"]),
        str(rec["apple_silicon_capability"]),
        str(rec["gpu_arch"]),
        int(gpu_cores) if gpu_cores is not None else int(rec.get("gpu_cores", 80)),
        int(abi.get("version", 2)),
        (int(av[0]), int(av[1]), int(av[2])),
        (int(mv[0]), int(mv[1]), int(mv[2])),
        (int(sv[0]), int(sv[1])),
        str(rec["target_triple"]),
        str(rec["datalayout"]),
        {str(k): int(v) for k, v in abi["dtype_codes"].items()},
        {str(k): int(v) for k, v in abi["tensor_dtype_codes"].items()},
        {str(k): bool(v) for k, v in abi["features"].items()},
        int(sme_units) if sme_units is not None else int(rec.get("sme_units", 2)),
        int(ane_cores) if ane_cores is not None else int(rec.get("ane_cores", 16)),
    )


def air_capability_for_node(node: NodeArch, *, config_path: Path | None = None) -> AirCapability:
    """Deterministically derive ``AirCapability`` from ``node: NodeArch`` without probing the host."""
    backend = str(node.backend).strip().lower()
    if not backend.startswith(("as", "metal", "apple")):
        raise ValueError(
            f"air_capability_for_node requires an Apple Silicon NodeArch, got backend={node.backend!r} sku_id={node.sku_id!r}"
        )
    db = load_capabilities_db(config_path)
    aliases: dict[str, str] = db.get("silicon_aliases", {})
    caps: dict[str, dict[str, Any]] = db.get("capabilities", {})
    raw_sku = str(node.sku_id).strip().lower().replace("-", "_")
    norm_sku = str(aliases.get(node.sku_id, raw_sku)).strip().lower().replace("-", "_")
    cand_names = (norm_sku, f"apple_{norm_sku}", norm_sku.removeprefix("apple_"))

    matched_key: str | None = None
    matched_rec: dict[str, Any] | None = None
    for ck, crec in caps.items():
        cap_sil = str(crec.get("apple_silicon_capability", "")).strip().lower()
        if cap_sil in cand_names or cap_sil.removeprefix("apple_") in cand_names:
            matched_key, matched_rec = ck, crec
            break
    if matched_rec is None:
        sil_gen = norm_sku.removeprefix("apple_").split("_")[0]
        for ck, crec in caps.items():
            cap_gen = str(crec.get("apple_silicon_capability", "")).strip().lower().removeprefix("apple_").split("_")[0]
            if sil_gen and cap_gen == sil_gen:
                matched_key, matched_rec = ck, crec
                break
    if matched_rec is None or matched_key is None:
        raise ValueError(f"No AirCapability entry for Apple Silicon NodeArch sku_id={node.sku_id!r}")

    node_cores = max(1, int(node.total_cus))
    key = matched_key if node_cores == int(matched_rec.get("gpu_cores", 0)) else f"{matched_key}@{norm_sku}:{node_cores}cu"
    return _build_air_capability(key, matched_rec, gpu_cores=node_cores)


def resolve_air_capability(*, os_product_version: str | None = None, os_build_version: str | None = None, silicon_capability: str | None = None, config_path: Path | None = None) -> AirCapability | None:
    db = load_capabilities_db(config_path)
    aliases, caps = db.get("silicon_aliases", {}), db.get("capabilities", {})
    if os_product_version is None or os_build_version is None or silicon_capability is None:
        dv, dbld, dgpu = detect_host_identity()
        os_product_version, os_build_version = os_product_version or dv, os_build_version or dbld
        silicon_capability = silicon_capability or aliases.get(dgpu, dgpu.lower().replace(" ", "_"))
    else:
        silicon_capability = aliases.get(silicon_capability, silicon_capability)
    key = f"{os_product_version}:{os_build_version}:{silicon_capability}"
    rec, live_cores = caps.get(key), 0
    if rec is None:
        os_maj, sil_gen = (os_product_version or "").split(".")[0], "_".join((silicon_capability or "").split("_")[:2])
        for ck, crec in caps.items():
            if os_maj and str(crec.get("os_product_version", "")).split(".")[0] == os_maj and sil_gen and "_".join(str(crec.get("apple_silicon_capability", "")).split("_")[:2]) == sil_gen:
                rec, key, live_cores = crec, f"{key}~{ck}", detect_host_gpu_cores()
                break
    if rec is None:
        return None
    return _build_air_capability(
        key,
        rec,
        gpu_cores=live_cores or int(rec.get("gpu_cores", 80)),
        sme_units=(detect_host_sme_units() if live_cores else 0) or int(rec.get("sme_units", 2)),
        ane_cores=(detect_host_ane_cores() if live_cores else 0) or int(rec.get("ane_cores", 16)),
    )


@lru_cache(maxsize=4)
def find_air_toolchain(developer_dir: str | None = None) -> AirToolchain | None:
    env_dd = os.environ.get("MESH_AIR_DEVELOPER_DIR") or os.environ.get("DEVELOPER_DIR")
    for dd in dict.fromkeys(d for d in (developer_dir, env_dd, *sorted(glob.glob("/Applications/Xcode*.app/Contents/Developer"), reverse=True), "") if d is not None):
        env = os.environ.copy()
        if dd:
            env["DEVELOPER_DIR"] = dd
        else:
            env.pop("DEVELOPER_DIR", None)
        mp = _cmd_out(["xcrun", "--find", "metal"], timeout=5.0, env=env)
        if not mp:
            continue
        tdir = os.path.dirname(mp)
        tools = tuple(os.path.join(tdir, t) for t in ("air-as", "air-opt", "metallib", "air-validate"))
        if all(os.path.isfile(t) for t in tools[:3]):
            return AirToolchain(dd, tdir, tools[0], tools[1], tools[2], tools[3] if os.path.isfile(tools[3]) else None)
    return None


def air_toolchain_hash(tc: AirToolchain | None = None) -> str:
    resolved = tc or find_air_toolchain()
    return resolved.toolchain_hash if resolved is not None else "no-air-toolchain"


__all__ = [
    "AirCapability", "AirToolchain", "DEFAULT_CAPABILITIES_PATH", "air_capability_for_node", "air_toolchain_hash",
    "detect_host_ane_cores", "detect_host_gpu_cores", "detect_host_identity", "detect_host_sme_units",
    "find_air_toolchain", "load_capabilities_db", "query_host_wired_headroom_bytes",
    "resolve_air_capability",
]
