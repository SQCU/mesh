"""OS-version & Apple-Silicon capability resolver for dominant direct AIR lowering.

Resolves the fleet lowering policy and exact compute capability record from
``etc/air-capabilities.json`` keyed by ``(os_product_version, os_build_version,
apple_silicon_capability)``.

Direct Apple AIR lowering is configured as the dominant substitute for MPS/MSL
lowering across all contexts (``lowering_policy.default_backend = "air"``),
while preserving an explicit configuration override (``MESH_LOWERING_BACKEND``).
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_CAPABILITIES_PATH = (
    Path(__file__).resolve().parents[2] / "etc" / "air-capabilities.json"
)


@dataclass(frozen=True)
class LoweringPolicy:
    default_backend: str
    dominant_substitute_for: Tuple[str, ...]
    prefer_air_in_all_contexts: bool
    env_override: str


@dataclass(frozen=True)
class AirToolchain:
    developer_dir: str
    tool_dir: str
    air_as: str
    air_opt: str
    metallib: str
    air_validate: Optional[str]


@dataclass(frozen=True)
class AirCapability:
    key: str
    os_product_version: str
    os_build_version: str
    apple_silicon_capability: str
    gpu_arch: str
    gpu_cores: int
    abi_version: int
    air_version: Tuple[int, int, int]
    metal_language_version: Tuple[int, int, int]
    sdk_version: Tuple[int, int]
    target_triple: str
    datalayout: str
    dtype_codes: Dict[str, int]
    tensor_dtype_codes: Dict[str, int]
    features: Dict[str, bool]
    tile_policy: Dict[str, List[Dict[str, int]]]
    sme_units: int = 2
    ane_cores: int = 16

    def has_feature(self, name: str) -> bool:
        return bool(self.features.get(name, False))

    @property
    def as4_ridgeline_rates(self) -> Dict[str, float]:
        """Hardware-derived sustained per-engine compute rates (T/s) for any M4-family die
        (M4 10c/1-SME/16c-ANE, M4 Pro 16-20c/2-SME/16c-ANE, M4 Max 32-40c/2-SME/16c-ANE,
        or hypothetical M4 Ultra 64-80c/4-SME/32c-ANE).
        """
        ane_scale = max(1.0, float(self.ane_cores) / 16.0)
        return {
            "gpu_i8": max(1.0, float(self.gpu_cores) * 0.365),
            "gpu_bf16": max(1.0, float(self.gpu_cores) * 0.385),
            "sme_i8": max(1.0, float(self.sme_units) * 3.45),
            "sme_bf16": max(1.0, float(self.sme_units) * 2.15),
            "ane_i8": 11.0 * ane_scale,
            "ane_i4": 14.0 * ane_scale,
            "ane_bf16": 8.0 * ane_scale,
        }

    @property
    def ks4_tgs64_threshold(self) -> int:
        if not self.has_feature("nax_i8_2x") and self.gpu_cores <= 24:
            return max(8, self.gpu_cores // 2)
        return max(32, int(round(2.5 * self.gpu_cores)))

    def select_tile(self, weight_kind: str, M: int, N: int) -> Tuple[int, int, int]:
        """Pick empirically optimal (BM, BN, nsg) for (weight_kind, M, N).

        Balances tile arithmetic intensity (128x64 / 64x64) against GPU core
        saturation (32x64 / 32x32) scaled by ``self.gpu_cores`` and architecture
        features (``allow_128x64_tile``).
        """
        sat_tgs = max(32, 2 * self.gpu_cores)
        allow_128 = self.has_feature("allow_128x64_tile") or (self.gpu_cores >= 32)
        if weight_kind in ("i8", "i4_hw", "bf16"):
            # On G17X (40-core M5 Max, ABI v1): 128x64 wins at high TG counts (>=16*cores,
            # hitting 117.7 TF INT8 / 60.3 TF BF16 at 2048x3840), while 32x64 nsg=2 beats
            # 64x64/128x64 for 64<=M<=1024 (110.8 TF INT8 / 61.4 TF BF16 at 1024x4096 and
            # 319 GB/s at 64x4096) and 32x32 nsg=1 saturates all 40 cores for M<=32.
            if self.gpu_arch == "applegpu_g17x":
                tgs_128 = (M // 128) * (N // 64)
                if (
                    allow_128
                    and M >= 1536
                    and (M % 128) == 0
                    and (N % 64) == 0
                    and tgs_128 >= max(sat_tgs, 16 * self.gpu_cores)
                ):
                    return 128, 64, 4
                tgs_32x64 = ((M + 31) // 32) * (N // 64)
                if M >= 64 and (N % 64) == 0 and tgs_32x64 >= max(sat_tgs, 3 * self.gpu_cores):
                    return 32, 64, 2
                if (M % 32) == 0 and (N % 32) == 0:
                    return 32, 32, 1
                if (N % 64) == 0 and tgs_32x64 >= sat_tgs:
                    return 32, 64, 2
                return 32, 32, 1
            if allow_128 and M >= 512 and (M % 128) == 0 and (N % 64) == 0 and ((M // 128) * (N // 64)) >= sat_tgs:
                return 128, 64, 4
            if not allow_128:
                # On AS4 (16-core G16S), 32x64 (5.97 T/s) and 32x32 (5.92 T/s) match
                # 64x64 (5.99 T/s) while eliminating tail waste on unaligned M and
                # preserving occupancy on narrow MoE projections.
                if (M % 64) != 0 or N <= 1024:
                    if (N % 64) == 0 and ((M + 31) // 32) * (N // 64) >= sat_tgs:
                        return 32, 64, 2
                    return 32, 32, 1
            if (M % 64) == 0 and (N % 64) == 0 and ((M // 64) * (N // 64)) >= sat_tgs:
                return 64, 64, 4
            if (M % 32) == 0 and (N % 64) == 0 and ((M // 32) * (N // 64)) >= sat_tgs:
                return 32, 64, 2
            if (M % 32) == 0 and (N % 32) == 0:
                return 32, 32, 1
            if allow_128 and M >= 512:
                return 128, 64, 4
            if M >= 64 and (M % 64) == 0:
                return 64, 64, 4
            if (N % 64) == 0 and ((M + 31) // 32) * (N // 64) >= sat_tgs:
                return 32, 64, 2
            return 32, 32, 1
        entries = self.tile_policy.get(weight_kind, [])
        for entry in entries:
            bm, bn, nsg = int(entry["bm"]), int(entry["bn"]), int(entry["nsg"])
            if M <= int(entry["max_m"]) and (M % bm == 0) and (N % bn == 0):
                return bm, bn, nsg
        for entry in entries:
            bm, bn, nsg = int(entry["bm"]), int(entry["bn"]), int(entry["nsg"])
            if (M % bm == 0) and (N % bn == 0):
                return bm, bn, nsg
        return 64, 64, 4


@lru_cache(maxsize=1)
def detect_host_sme_units() -> int:
    """Estimate Apple Silicon SME2 units from P-core count (1 unit per 4 P-cores)."""
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).strip()
        p_cores = int(out)
        if p_cores > 0:
            return max(1, p_cores // 4)
    except Exception:
        pass
    return 0


@lru_cache(maxsize=1)
def detect_host_ane_cores() -> int:
    """Return live ANE core count (16 on single-die M4/Pro/Max, 32 on dual-die Ultra)."""
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).strip()
        p_cores = int(out)
        if p_cores >= 16:
            return 32
        if p_cores > 0:
            return 16
    except Exception:
        pass
    return 0


@lru_cache(maxsize=1)
def detect_host_gpu_cores() -> int:
    """Return GPU core count from system_profiler (0 if unknown)."""
    try:
        out = subprocess.check_output(
            ["system_profiler", "SPDisplaysDataType"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        m = re.search(r"Total Number of Cores:\s*(\d+)", out)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return 0


@lru_cache(maxsize=1)
def detect_host_identity() -> Tuple[str, str, str]:
    """Return (os_product_version, os_build_version, gpu_chipset_name)."""
    prod_ver = ""
    build_ver = ""
    try:
        prod_ver = subprocess.check_output(
            ["sw_vers", "-productVersion"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        build_ver = subprocess.check_output(
            ["sw_vers", "-buildVersion"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        pass

    gpu_name = ""
    try:
        out = subprocess.check_output(
            ["system_profiler", "SPDisplaysDataType"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        m = re.search(r"Chipset Model:\s*(.+)", out)
        if m:
            gpu_name = m.group(1).strip()
    except Exception:
        pass
    return prod_ver, build_ver, gpu_name


def load_capabilities_db(path: Optional[Path] = None) -> Dict[str, Any]:
    cfg_path = path or DEFAULT_CAPABILITIES_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_lowering_policy(config_path: Optional[Path] = None) -> LoweringPolicy:
    """Return the configured lowering policy from etc/air-capabilities.json."""
    db = load_capabilities_db(config_path)
    pol = db.get("lowering_policy", {})
    return LoweringPolicy(
        default_backend=str(pol.get("default_backend", "air")).lower(),
        dominant_substitute_for=tuple(
            str(x).lower() for x in pol.get("dominant_substitute_for", ["mps", "msl"])
        ),
        prefer_air_in_all_contexts=bool(pol.get("prefer_air_in_all_contexts", True)),
        env_override=str(pol.get("env_override", "MESH_LOWERING_BACKEND")),
    )


def resolve_lowering_backend(
    requested: Optional[str] = None,
    *,
    config_path: Optional[Path] = None,
) -> str:
    """Resolve effective lowering backend ('air' or 'msl').

    Precedence: explicit ``requested`` arg -> ``MESH_LOWERING_BACKEND`` env var
    -> ``etc/air-capabilities.json`` ``lowering_policy.default_backend`` ('air').
    """
    pol = get_lowering_policy(config_path)
    raw = requested if requested is not None else os.environ.get(pol.env_override)
    if raw is None or not str(raw).strip():
        return pol.default_backend
    val = str(raw).strip().lower()
    if val in ("air", "direct_air", "direct-air", "auto"):
        return "air"
    if val in ("msl", "mps", "legacy"):
        return "msl"
    return pol.default_backend


def resolve_air_capability(
    *,
    os_product_version: Optional[str] = None,
    os_build_version: Optional[str] = None,
    silicon_capability: Optional[str] = None,
    config_path: Optional[Path] = None,
) -> Optional[AirCapability]:
    """Resolve an exact AIR capability entry from etc/air-capabilities.json.

    If arguments are omitted, auto-detects the local host OS & Apple Silicon GPU.
    Returns ``None`` if no exact entry is registered (caller falls back to MSL).
    """
    db = load_capabilities_db(config_path)
    aliases: Dict[str, str] = db.get("silicon_aliases", {})
    caps: Dict[str, Any] = db.get("capabilities", {})

    if os_product_version is None or os_build_version is None or silicon_capability is None:
        det_ver, det_build, det_gpu = detect_host_identity()
        os_product_version = os_product_version or det_ver
        os_build_version = os_build_version or det_build
        if silicon_capability is None:
            silicon_capability = aliases.get(det_gpu, det_gpu.lower().replace(" ", "_"))
    else:
        silicon_capability = aliases.get(silicon_capability, silicon_capability)

    key = f"{os_product_version}:{os_build_version}:{silicon_capability}"
    rec = caps.get(key)
    live_cores = 0
    if rec is None:
        # Safe same-family fallback: match same macOS major version + same silicon generation
        os_maj = (os_product_version or "").split(".")[0]
        sil_gen = "_".join((silicon_capability or "").split("_")[:2])  # e.g. apple_m5 / apple_m4
        for ck, crec in caps.items():
            c_maj = str(crec.get("os_product_version", "")).split(".")[0]
            c_gen = "_".join(str(crec.get("apple_silicon_capability", "")).split("_")[:2])
            if os_maj and c_maj == os_maj and sil_gen and c_gen == sil_gen:
                rec = crec
                key = f"{os_product_version}:{os_build_version}:{silicon_capability}~{ck}"
                live_cores = detect_host_gpu_cores()
                break
    if rec is None:
        return None

    abi = rec["tensorops_abi"]
    gpu_cores = live_cores if live_cores > 0 else int(rec.get("gpu_cores", 64))
    live_sme = detect_host_sme_units() if live_cores > 0 else 0
    live_ane = detect_host_ane_cores() if live_cores > 0 else 0
    sme_units = live_sme if live_sme > 0 else int(rec.get("sme_units", 2))
    ane_cores = live_ane if live_ane > 0 else int(rec.get("ane_cores", 16))
    return AirCapability(
        key=key,
        os_product_version=rec["os_product_version"],
        os_build_version=rec["os_build_version"],
        apple_silicon_capability=rec["apple_silicon_capability"],
        gpu_arch=rec["gpu_arch"],
        gpu_cores=gpu_cores,
        abi_version=int(abi.get("version", 2)),
        air_version=tuple(rec["air_version"]),
        metal_language_version=tuple(rec["metal_language_version"]),
        sdk_version=tuple(rec["sdk_version"]),
        target_triple=rec["target_triple"],
        datalayout=rec["datalayout"],
        dtype_codes=dict(abi["dtype_codes"]),
        tensor_dtype_codes=dict(abi["tensor_dtype_codes"]),
        features=dict(abi["features"]),
        tile_policy=dict(rec["tile_policy"]),
        sme_units=sme_units,
        ane_cores=ane_cores,
    )


@lru_cache(maxsize=4)
def find_air_toolchain(developer_dir: Optional[str] = None) -> Optional[AirToolchain]:
    """Locate Apple's air-as, air-opt, metallib, and air-validate binaries."""
    candidates: List[str] = []
    if developer_dir:
        candidates.append(developer_dir)
    env_dd = os.environ.get("MESH_AIR_DEVELOPER_DIR") or os.environ.get("DEVELOPER_DIR")
    if env_dd:
        candidates.append(env_dd)
    candidates.extend(sorted(glob.glob("/Applications/Xcode*.app/Contents/Developer"), reverse=True))
    candidates.append("")

    seen = set()
    for dd in candidates:
        if dd in seen:
            continue
        seen.add(dd)
        env = os.environ.copy()
        if dd:
            env["DEVELOPER_DIR"] = dd
        else:
            env.pop("DEVELOPER_DIR", None)
        try:
            metal_path = subprocess.check_output(
                ["xcrun", "--find", "metal"],
                env=env,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            continue
        tdir = os.path.dirname(metal_path)
        air_as = os.path.join(tdir, "air-as")
        air_opt = os.path.join(tdir, "air-opt")
        metallib = os.path.join(tdir, "metallib")
        air_validate = os.path.join(tdir, "air-validate")
        if os.path.isfile(air_as) and os.path.isfile(air_opt) and os.path.isfile(metallib):
            return AirToolchain(
                developer_dir=dd,
                tool_dir=tdir,
                air_as=air_as,
                air_opt=air_opt,
                metallib=metallib,
                air_validate=air_validate if os.path.isfile(air_validate) else None,
            )
    return None
