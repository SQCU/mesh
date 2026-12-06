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
import sys
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .numerics_ir import (
    air_bf16_db64_kernel_name,
    air_concat_2d_bf16_name,
    air_ew_kernel_name,
    air_gemm_kernel_name,
    air_rmsnorm_bf16_name,
    air_rmsnorm_fwht_qi8_name,
    air_rot_quant_x_i8_name,
    air_rot_x_bf16_name,
    air_swiglu_fwht_qi8_name,
)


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
    tile_policy: Dict[str, List[Dict[str, int]]] = field(default_factory=dict)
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
    except (OSError, subprocess.SubprocessError, ValueError):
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
    except (OSError, subprocess.SubprocessError, ValueError):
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
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return 0


def query_host_wired_headroom_bytes(
    resident_weight_bytes: int,
    *,
    mesh0_arena_bytes: int = 2 * 1024 * 1024 * 1024,
    safety_margin_bytes: int = 0,
) -> Optional[int]:
    """Query Apple Silicon Metal non-eviction watermark (`iogpu.wired_lwm_mb`) minus resident bytes.

    Empirical measurement on 96 GiB M5 Ultra shows `iogpu.wired_lwm_mb` (86.0 GiB) is the exact
    physical cliff where macOS Metal begins paging GPU buffers even below `iogpu.wired_limit_mb`.
    Used by the closed-form codec solver to derive `max_bpe` automatically with zero hand-tuning.
    """
    if sys.platform != "darwin":
        return None
    for key, extra_margin in (
        ("iogpu.wired_lwm_mb", int(safety_margin_bytes)),
        ("iogpu.wired_limit_mb", int(safety_margin_bytes) + 2 * 1024 * 1024 * 1024),
    ):
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", key],
                stderr=subprocess.DEVNULL,
                timeout=1.0,
            ).decode().strip()
            mb = int(out)
            if mb > 0:
                limit_bytes = mb * 1024 * 1024
                return max(0, limit_bytes - int(resident_weight_bytes) - int(mesh0_arena_bytes) - extra_margin)
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
    return None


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
    except (OSError, subprocess.SubprocessError):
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
    except (OSError, subprocess.SubprocessError):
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
    gpu_cores = live_cores if live_cores > 0 else int(rec.get("gpu_cores", 80))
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
        tile_policy=dict(rec.get("tile_policy", {})),
        sme_units=sme_units,
        ane_cores=ane_cores,
    )


def _node_arch_for_air_cap(cap: Optional[AirCapability]) -> Any:
    """Map an ``AirCapability`` record onto a declarative ``NodeArch`` without imperative tables."""
    from .hardware_model import M4_PRO_NODE, M5_MAX_NODE, M5_ULTRA_NODE

    if cap is None:
        return M5_ULTRA_NODE
    sil = str(cap.apple_silicon_capability or "").lower()
    if "m5_ultra" in sil:
        base = M5_ULTRA_NODE
    elif "m5" in sil or "m6" in sil:
        base = M5_MAX_NODE
    elif "m4" in sil:
        base = M4_PRO_NODE
    else:
        base = M5_ULTRA_NODE

    target_cores = max(1, int(cap.gpu_cores))
    if target_cores == base.total_cus:
        return base
    n_dies = max(1, base.num_dies)
    per_die = max(1, target_cores // n_dies)
    rem = max(0, target_cores - per_die * n_dies)
    dies = tuple(
        replace(d, cus_per_die=per_die + (1 if idx < rem else 0))
        for idx, d in enumerate(base.dies)
    )
    return replace(base, sku_id=sil or base.sku_id, dies=dies)


def solve_air_tile_from_caps(
    cap: Optional[AirCapability],
    M: int,
    N: int,
    K: int,
    bpe: float = 2.0,
) -> Any:
    """Solve optimal NAX tile geometry directly from ``AirCapability`` via ``solve_tile_plan``.

    Replaces imperative JSON ``tile_policy`` ``max_m`` tables with closed-form DP over ``NodeArch``.
    """
    from .hardware_model import solve_tile_plan

    node = _node_arch_for_air_cap(cap)
    return solve_tile_plan(node, M, N, K, bpe=bpe)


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
        except (OSError, subprocess.SubprocessError):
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
