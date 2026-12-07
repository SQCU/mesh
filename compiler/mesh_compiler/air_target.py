# SPDX-License-Identifier: Apache-2.0
"""Compatibility re-export shim; AIR capability & toolchain live in ``hardware_model``."""

from __future__ import annotations

from .hardware_model import (
    DEFAULT_CAPABILITIES_PATH, AirCapability, AirToolchain, air_capability_for_node,
    air_toolchain_hash, detect_host_ane_cores, detect_host_gpu_cores, detect_host_identity,
    detect_host_sme_units, find_air_toolchain, load_capabilities_db,
    query_host_wired_headroom_bytes, resolve_air_capability,
)

__all__ = [
    "AirCapability", "AirToolchain", "DEFAULT_CAPABILITIES_PATH", "air_capability_for_node",
    "air_toolchain_hash", "detect_host_ane_cores", "detect_host_gpu_cores", "detect_host_identity",
    "detect_host_sme_units", "find_air_toolchain", "load_capabilities_db",
    "query_host_wired_headroom_bytes", "resolve_air_capability",
]
