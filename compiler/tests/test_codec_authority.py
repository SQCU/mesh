# SPDX-License-Identifier: Apache-2.0
"""Unit tests for canonical 3-record codec authority, 4-table ABI maps, and units."""

from __future__ import annotations

import math
from pathlib import Path
from types import MappingProxyType

import pytest
from mesh_compiler.codec import (
    CODEC_HAD_INT6_PK,
    CODEC_HAD_INT8,
    M5_CODEC_TABLE,
    codec_time_us,
)
from mesh_compiler.codec_registry import (
    ABI_NAMESPACES,
    CODEC_DEFINITIONS,
    IDENTITY_BASIS,
    IMPLEMENTATION_PROFILES,
    RAD_FWHT64_BASIS,
    CodecDefinition,
    DataDomain,
    ExecCodomain,
    NoFeasiblePlanError,
    WorkloadContract,
    admit_codec_pair,
    admit_storage_codec_pair,
    from_abi_id,
    resolve_abi_id,
    validate_abi_tables,
)
from mesh_compiler.numerics_ir import (
    AS5_M5_ULTRA_REGISTRY,
    SM120_RTX5090_REGISTRY,
    StorageCodec,
    resolve_exec_codomain_checked,
    select_as5_codec,
    solve_as5_block_split,
)


def test_canonical_18_codecs_and_4_table_abi_disambiguation() -> None:
    validate_abi_tables()
    expected_ids = {
        "bf16",
        "had_int4_w34b64_v1",
        "sel2_had_int4_w40b64_v1",
        "had_int6_w50b64_v1",
        "had_int8_w66b64_v1",
        "nvfp4_w_v1",
        "nvfp4_2term_w_v1",
        "lut_27b_w_v1",
        "mxfp8_w_v1",
        "keqv_had6_v1",
        "keqv_bs46_v1",
        "had_int8_wire_v1",
        "had_int6_wire_v1",
        "had_int4_wire_v1",
        "sel_top2_had_int6_wire_v1",
        "sel_top2_had_int4_wire_v1",
        "router_subspace_5b_v1",
        "router_subspace_7b_v1",
    }
    assert expected_ids.issubset(set(CODEC_DEFINITIONS.keys()))

    # Explicit cross-table ID=2 verification across all 4 ABI namespaces!
    assert from_abi_id(2, "sm120_wcodec_cu").canonical_id == "had_int6_w50b64_v1"
    assert from_abi_id(2, "mesh_wcodec_h").canonical_id == "sel2_had_int4_w40b64_v1"
    assert from_abi_id(2, "sm120_pareto_h").canonical_id == "had_int6_wire_v1"
    assert from_abi_id(2, "sm120_wcodec_wire_cu").canonical_id == "had_int6_wire_v1"

    # Full roundtrip across every namespace & entry.
    for ns in ABI_NAMESPACES:
        seen_ids: set[int] = set()
        for cid, defn in CODEC_DEFINITIONS.items():
            if ns in defn.abi_ids:
                abi_id = resolve_abi_id(cid, ns)
                assert abi_id not in seen_ids
                seen_ids.add(abi_id)
                assert from_abi_id(abi_id, ns).canonical_id == cid


def test_validate_abi_tables_fails_closed_on_duplicates_and_unknowns() -> None:
    bad = {
        "a": CodecDefinition(
            canonical_id="a",
            family="weight",
            avg_bpe_payload=4.25,
            block_elems=64,
            block_bytes=34,
            k_align=64,
            basis=RAD_FWHT64_BASIS,
            abi_ids=MappingProxyType({"sm120_wcodec_cu": 2}),
        ),
        "b": CodecDefinition(
            canonical_id="b",
            family="weight",
            avg_bpe_payload=6.25,
            block_elems=64,
            block_bytes=50,
            k_align=64,
            basis=RAD_FWHT64_BASIS,
            abi_ids=MappingProxyType({"sm120_wcodec_cu": 2}),
        ),
    }
    with pytest.raises(ValueError, match="Duplicate ABI id"):
        validate_abi_tables(bad)

    with pytest.raises(ValueError, match="Unknown ABI id"):
        from_abi_id(999, "sm120_pareto_h")

    with pytest.raises(ValueError, match="no ABI ID"):
        resolve_abi_id("had_int4_wire_v1", "sm120_wcodec_cu")


def test_sm120_fp32_native_and_sel2_s8_admission() -> None:
    assert IMPLEMENTATION_PROFILES["sm120_tc_wcodec_gemm_s8_v1"].fp32_native is False
    assert IMPLEMENTATION_PROFILES["sm120_tc_wcodec_gemm_bf16_v1"].fp32_native is False
    assert IMPLEMENTATION_PROFILES["sm120_tc_fwht64_nvfp4_f32_v1"].fp32_native is True

    # Expanded SM120_RTX5090_REGISTRY keeps BF16 & marks wcodec fp32_native=False
    by_codec = {s.codec: s for s in SM120_RTX5090_REGISTRY}
    assert StorageCodec.BF16 in by_codec
    assert StorageCodec.HAD_INT6 in by_codec
    assert by_codec[StorageCodec.HAD_INT6].fp32_native is False
    assert by_codec[StorageCodec.NVFP4].fp32_native is True

    # (SEL2_HAD_INT4, MPP_I8) MUST be rejected fail-closed!
    with pytest.raises(NoFeasiblePlanError):
        admit_codec_pair(
            "sel2_had_int4_w40b64_v1",
            ExecCodomain.MPP_I8,
            target="sm120_rtx5090",
        )

    with pytest.raises(NoFeasiblePlanError):
        admit_storage_codec_pair(
            StorageCodec.SEL2_HAD_INT4,
            ExecCodomain.MPP_I8,
            target="sm120_rtx5090",
        )

    with pytest.raises(NoFeasiblePlanError):
        resolve_exec_codomain_checked(
            StorageCodec.SEL2_HAD_INT4,
            ExecCodomain.MPP_I8,
            m=128,
            target="sm120_rtx5090",
        )

    # Admitted pairs succeed
    prof = admit_codec_pair(
        "had_int6_w50b64_v1", ExecCodomain.MPP_I8, target="sm120_rtx5090"
    )
    assert prof.recipe_id == "sm120_tc_wcodec_gemm_s8_v1"
    assert IDENTITY_BASIS != RAD_FWHT64_BASIS


def test_fail_closed_selectors_raise_no_feasible_plan() -> None:
    # Backwards-compatible default still falls back to BF16
    sel_compat = select_as5_codec(
        DataDomain.WEIGHT, (1, 1024, 1024), max_kl=-1.0, registry=AS5_M5_ULTRA_REGISTRY
    )
    assert sel_compat.codec == StorageCodec.BF16

    # Strict / WorkloadContract fails closed with NoFeasiblePlanError
    with pytest.raises(NoFeasiblePlanError):
        select_as5_codec(
            DataDomain.WEIGHT,
            (1, 1024, 1024),
            max_kl=-1.0,
            registry=AS5_M5_ULTRA_REGISTRY,
            fail_closed=True,
        )

    strict_contract = WorkloadContract(
        mandatory_features=("fp32_native",),
        allow_bf16_auto=False,
        allow_degraded_fallback=False,
    )
    with pytest.raises(NoFeasiblePlanError):
        select_as5_codec(
            DataDomain.KV_COLD,
            (1, 1, 512, 16, 4, 128),
            max_kl=0.0001,
            registry=SM120_RTX5090_REGISTRY,
            contract=strict_contract,
        )

    # BlockSplit fail-closed when min_snr_db exceeds HP codec SNR
    with pytest.raises(NoFeasiblePlanError):
        solve_as5_block_split(
            None,
            1024,
            min_snr_db=90.0,
            registry=AS5_M5_ULTRA_REGISTRY,
            fail_closed=True,
        )


def test_wire_time_link_gbps_vs_bw_gBps_consistency() -> None:
    # Verify codec.py and AS5KernelSpec.comm_time_us agree on 8x bits/bytes conversion.
    # For 1 MiB BF16 (524,288 elems -> 1,048,576 B) over 80 Gbps (= 10 GB/s):
    # Raw BF16 wire time = 1,048,576 / (80e9 / 8) * 1e6 = 104.8576 us.
    n_elems = 524288
    link_gbps = 80.0
    spec_ir = next(s for s in SM120_RTX5090_REGISTRY if s.codec == StorageCodec.BF16)
    t_ir = spec_ir.comm_time_us(n_elems, link_gbps)
    t_codec = codec_time_us(M5_CODEC_TABLE[0], n_elems * 2, link_gbps)
    assert math.isclose(t_ir, 104.8576, rel_tol=1e-6)
    assert math.isclose(t_codec, 104.8576, rel_tol=1e-6)

    # Verify had_int8 / had_int6_pk wire bpe & kl_act sync with sm120_pareto_codec.h
    by_id = {c.codec_id: c for c in M5_CODEC_TABLE}
    assert by_id[CODEC_HAD_INT8].bpe_inf == 8.50
    assert by_id[CODEC_HAD_INT8].kl_act == 0.00103
    assert by_id[CODEC_HAD_INT6_PK].bpe_inf == 6.50
    assert by_id[CODEC_HAD_INT6_PK].kl_act == 0.00420

    # Cross-check sm120_fabric.kv_codec.SM120CodecSpec.time_us if available
    kv_codec_path = Path("/Users/mdot/sm120-chudlets/src/sm120_fabric/kv_codec.py")
    if kv_codec_path.is_file():
        import importlib.util

        spec = importlib.util.spec_from_file_location("_kv_codec_chk", kv_codec_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        import sys
        sys.modules["_kv_codec_chk"] = mod
        spec.loader.exec_module(mod)
        bf16_kv = mod.SM120_CODEC_TABLE[0]
        t_kv = bf16_kv.time_us(n_tok=512, hidden_dim=1024, link_gbps=link_gbps)
        assert math.isclose(t_kv, 104.8576, rel_tol=1e-6)
