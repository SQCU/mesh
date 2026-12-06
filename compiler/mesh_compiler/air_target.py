# SPDX-License-Identifier: Apache-2.0
"""Compact Apple Silicon AIR64 target capability & toolchain descriptor."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

DEFAULT_CAPABILITIES_PATH = Path(__file__).resolve().parents[2] / "etc" / "air-capabilities.json"


@dataclass(frozen=True)
class LoweringPolicy:
    default_backend: str
    dominant_substitute_for: tuple[str, ...]
    prefer_air_in_all_contexts: bool
    env_override: str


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
    tile_policy: dict[str, list[dict[str, int]]] = field(default_factory=dict)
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


def get_lowering_policy(config_path: Path | None = None) -> LoweringPolicy:
    pol = load_capabilities_db(config_path).get("lowering_policy", {})
    return LoweringPolicy(str(pol.get("default_backend", "air")).lower(), tuple(str(x).lower() for x in pol.get("dominant_substitute_for", ("mps", "msl"))), bool(pol.get("prefer_air_in_all_contexts", True)), str(pol.get("env_override", "MESH_LOWERING_BACKEND")))


def resolve_lowering_backend(requested: str | None = None, *, config_path: Path | None = None) -> str:
    pol = get_lowering_policy(config_path)
    val = str((requested if requested is not None else os.environ.get(pol.env_override)) or "").strip().lower()
    return "air" if val in ("air", "direct_air", "direct-air", "auto") else ("msl" if val in ("msl", "mps", "legacy") else pol.default_backend)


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
    abi = rec["tensorops_abi"]
    return AirCapability(
        key, rec["os_product_version"], rec["os_build_version"], rec["apple_silicon_capability"], rec["gpu_arch"],
        live_cores or int(rec.get("gpu_cores", 80)), int(abi.get("version", 2)),
        tuple(rec["air_version"]), tuple(rec["metal_language_version"]), tuple(rec["sdk_version"]),
        rec["target_triple"], rec["datalayout"], dict(abi["dtype_codes"]), dict(abi["tensor_dtype_codes"]),
        dict(abi["features"]), dict(rec.get("tile_policy", {})),
        (detect_host_sme_units() if live_cores else 0) or int(rec.get("sme_units", 2)),
        (detect_host_ane_cores() if live_cores else 0) or int(rec.get("ane_cores", 16)),
    )


def solve_air_tile_from_caps(cap: AirCapability | None, M: int, N: int, K: int, bpe: float = 2.0) -> Any:
    from .hardware_model import M4_PRO_NODE, M5_MAX_NODE, M5_ULTRA_NODE, solve_tile_plan

    sil = str(cap.apple_silicon_capability or "").lower() if cap is not None else ""
    base = M5_ULTRA_NODE if (not sil or "m5_ultra" in sil) else (M5_MAX_NODE if ("m5" in sil or "m6" in sil) else (M4_PRO_NODE if "m4" in sil else M5_ULTRA_NODE))
    if cap is not None and max(1, int(cap.gpu_cores)) != base.total_cus:
        n_dies, tc = max(1, base.num_dies), max(1, int(cap.gpu_cores))
        per, rem = max(1, tc // n_dies), max(0, tc % n_dies)
        base = replace(base, sku_id=sil or base.sku_id, dies=tuple(replace(d, cus_per_die=per + (1 if i < rem else 0)) for i, d in enumerate(base.dies)))
    return solve_tile_plan(base, M, N, K, bpe=bpe)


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
    "AirCapability", "AirToolchain", "DEFAULT_CAPABILITIES_PATH", "LoweringPolicy", "air_toolchain_hash",
    "detect_host_ane_cores", "detect_host_gpu_cores", "detect_host_identity", "detect_host_sme_units",
    "find_air_toolchain", "get_lowering_policy", "load_capabilities_db", "query_host_wired_headroom_bytes",
    "resolve_air_capability", "resolve_lowering_backend", "solve_air_tile_from_caps",
]
