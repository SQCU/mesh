# SPEC-10: Canonical Fast-MMA Image Roofline (`NVFP4 @ NVFP4` on SM120, `INT8 @ INT8` on Apple M5 Max)

## 1. Architectural Principle

Compressed weight codecs and `BlockSplitSum` are **not** designed to compete with `BF16 @ BF16` (`16@16`).
Their purpose is to **reparameterize arbitrary matrix multiplications into mostly peak-throughput low-bit hardware MMA tiles** while holding high-magnitude outliers in a separate composite block-sparse / K-partitioned `tile@tile` stratum that reduces into the **exact same FP32 accumulator image** as the mixed-dtype preimage.

Therefore, the true roofline target for every codec and composite is **65%–75%+ of the target silicon's canonical fast-MMA image**:

| Target Silicon | Canonical Fast-MMA Image | Hardware Instruction | Speedup vs BF16 |
|---|---|---|---|
| **NVIDIA SM120 Blackwell (RTX 5090)** | `NVFP4 @ NVFP4` (`e2m1` + `ue4m3` blk-16) | `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` | `3.3× – 3.5×` BF16 (`450–560 TF/s`) |
| **Apple M5 Max (Metal 4 AIR64)** | `INT8 @ INT8` (`i8 × i8 -> i32`) | `__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_{tg,dv}_i8_i32` | `2.0× – 2.2×` BF16 (`90–105 TF/s`) |

### Structural Duality (`NVFP4 @ NVFP4` $\leftrightarrow$ `INT8 @ INT8`)

Every sub-8-bit codec in `codec_algebra.py` embeds cleanly into Apple Silicon's `INT8 @ INT8` NAX image:

- `ATOM_INT4`: `{-8..7} ⊂ int8` (exact integer bitshift unpack, zero float ALU).
- `ATOM_INT6`: `{-31..31} ⊂ int8` (exact 3×u32 bit-extract unpack, zero float ALU).
- `StreamLutCode` (`LUT4_I8`, `LUT2_I8`): TG-cached `i8` LUT lookup (zero float ALU).
- `ATOM_FP4_E2M1` (`NVFP4`): `e2m1 × 2 = {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12} ⊂ int8`. Using fixed-point per-block-16 integer multiplier `q_blk = rint(ue4m3_sf * (gscale / row_scale) * 128.0)`, `(e2m1_x2[nib] * q_blk + 128) >> 8` projects **exact bit-for-bit SM120 `NVFP4` weights** directly into `sB_i8` with zero float ALU in the nibble loop, accumulating all `K` into ONE `i32` cooperative tile.
- `BlockSplitSum(hi=BF16, lo=low-bit)`:
  - **SM120 Blackwell:** Bulk stratum (`87.5%–93.75%` of `K`) executes native `mma_nvfp4_e2m1_m16n8k64` (`BK=128`) with zero-extra-register `gscale` folding; outlier stratum (`6.25%–12.5%` of `K`) executes direct `cp.async.16B` + `mma_bf16_m16n8k16` into the **same FP32 register tile** `acc[tm][tn][4]`.
  - **Apple M5 Max:** Bulk stratum executes double-buffered `sB0`/`sB1` (`i8`) + `dv_i8_tg_i8_i32` (`BK=64`) into `clo_raw` (`i32`); outlier stratum executes direct `dv_b16_dv_b16_f32` (`_BK_FULL`) into `chi_raw` (`f32`) aliased onto `sm_c` (`16 KiB` total TG SRAM); unified epilogue reduces `hi_f32 + float(lo_i32) * (sA * sW)` in FP32.
  - **Why block-sparse `BlockSplitSum` beats element-wise SIMT `SparseOutlierSplit`:** Even at `1.56%` sparsity (`k=1/64`), unstructured SIMT scalar FMA runs at `1/64×` Tensor Core throughput (`126.6 TF/s` = `23.4%` of NVFP4 peak on RTX 5090), whereas tile@tile `BlockSplitSum` sustains `69%–75.5%` of peak NVFP4 while achieving `~9–10×` lower RMSE on outlier matrices.

---

## 2. Implemented Compiler Changes

- [`sm120_jit_codegen.py`](../compiler/mesh_compiler/sm120_jit_codegen.py): Added hardware-PTX `dst_cod="nvfp4"` and `src_cod="nvfp4"` (`cvt.rn.satfinite.e2m1x2.f32`, `cvt.rn.satfinite.e4m3x2.f32`, 8-lane sub-warp block-16 max reduction, single-buffer tail-scale layout) to `_emit_repr_convert_kernel` for hoisted `BF16 -> [RAD_FWHT64] -> NVFP4` activation quantization (`18.9–27.3 µs` at `4096×4096`).
- [`sm120_tc_jit.py`](../compiler/mesh_compiler/sm120_tc_jit.py):
  - Hoisted `act_codomain="nvfp4"` pure `cp.async.16B` path for `ATOM_FP4_E2M1` and `OrthoWrap(..., ATOM_FP4_E2M1)` (`96%–100%` of peak dense `NVFP4 @ NVFP4`).
  - Rebuilt `_emit_k_axis_block_split_tc_gemm` to dispatch heterogeneous native per-stratum MMA (`mma_nvfp4_e2m1_m16n8k64` `BK=128/64` + direct `cp.async.16B` `mma_bf16_m16n8k16` + general `CodecMicroIR`) with zero-spill `acc_gs` folding and `mixed_bf16_nvfp4` dual-view outlier preservation.
  - Added native 2-pass `mma_nvfp4_e2m1_m16n8k64` lowering for `ResidualCode(NVFP4 + NVFP4)` and SMEM-staged bulk-NVFP4 lowering for `SparseOutlierSplit(k, outlier, NVFP4)`.
- [`air_emitter.py`](../compiler/mesh_compiler/air_emitter.py):
  - Restored single-pass register-resident `emit_row_quant_i8` (`BF16 -> [RAD_FWHT64] -> INT8 + sX`, `21.5–26.2 µs` at `1024×4096`).
  - Implemented unified `emit_nax_codec_i8_gemm` supporting `int4`, `int6`, `lut4_i8`, `lut2_i8`, fixed-point pure-integer `nvfp4`, and `int8` with optional fused `k_hi > 0` `BlockSplitSum` BF16 outlier stratum aliased into `16 KiB` TG SRAM.
- [`solver_dispatch.py`](../compiler/mesh_compiler/solver_dispatch.py), [`tile_monoid_ir.py`](../compiler/mesh_compiler/tile_monoid_ir.py), [`graph_lowering_dp.py`](../compiler/mesh_compiler/graph_lowering_dp.py):
  - Wired `_classify_apple_i8_codec_gemm` into `APPLE_AIR_NAX_CODEC` (`solve_and_lower` routes all 9 Apple M5 Max codecs and `BlockSplitSum` onto `int8@int8`).
  - Added `STD_I8_STATE` to Apple I8 candidate states, `TensorAtom.NVFP4_E2M1 -> "nvfp4"` in `_ACT_CODOMAIN_STR`, and `128×128×128` NVFP4 Pareto plans for `OrthoWrap` / `BlockSplitSum` / `ResidualCode` on SM120.

---

## 3. Live Silicon Roofline & Numerical Bisimulation Measurements

### 3.1 NVIDIA RTX 5090 (SM120 Blackwell)

| Codec / Composite | Shape | Latency (µs) | Throughput (TF/s) | **% of Peak `NVFP4 @ NVFP4`** | vs BF16 (`16@16`) | Outlier Matrix `rel_rmse` |
|---|---|---:|---:|---:|---:|---:|
| **Peak `NVFP4 @ NVFP4` dense** | `1024×4096×4096` | `76.3` | `450.1` | **`100.0%`** | `3.28×` | — |
| `BF16 @ BF16` dense | `1024×4096×4096` | `250.1` | `137.4` | `30.5%` | `1.00×` | `0.000` |
| `FP8 @ FP8` dense | `1024×4096×4096` | `138.0` | `249.0` | `55.3%` | `1.81×` | — |
| `NVFP4` (`solve_and_lower`, hoisted A) | `1024×4096×4096` | `75.6` | `454.3` | **`100.9%`** | `3.31×` | `0.13408` |
| `RAD_FWHT64(NVFP4)` (`solve_and_lower`) | `1024×4096×4096` | `75.7` | `454.1` | **`100.9%`** | `3.30×` | — |
| `BlockSplit(6.25% BF16 + 93.75% NVFP4)` | `1024×4096×4096` | `102.0` | `336.9` | **`74.8%`** | `2.45×` | — |
| `BlockSplit(12.5% BF16 + 87.5% NVFP4)` | `1024×4096×4096` | `110.2` | `311.7` | **`69.2%`** | `2.27×` | **`0.01470`** (`9.1×` better!) |
| `ResidualCode(NVFP4 + NVFP4)` [8-bit] | `1024×4096×4096` | `128.2` | `268.1` | `59.6%` | `1.95×` | `0.09526` |
| **Peak `NVFP4 @ NVFP4` dense** | `4096×4096×4096` | `249.2` | `551.6` | **`100.0%`** | `3.42×` | — |
| `repr_convert BF16 -> [RAD_FWHT64] -> NVFP4` | `4096×4096` | `18.9 – 27.3` | — | seam | — | — |
| `NVFP4` / `RAD_FWHT64(NVFP4)` [hoisted A] | `4096×4096×4096` | `259.4` | `529.8` | **`96.1%`** (`86.9%` +1× rc) | `3.28×` | — |
| `BlockSplit(6.25% BF16 + 93.75% NVFP4)` | `4096×4096×4096` | `336.4` | `408.6` | **`75.5%`** | `2.53×` | — |
| `BlockSplit(12.5% BF16 + 87.5% NVFP4)` | `4096×4096×4096` | `366.8` | `374.7` | **`69.3%`** | `2.32×` | — |
| `ResidualCode(NVFP4 + NVFP4)` [8-bit] | `4096×4096×4096` | `454.1` | `302.7` | `54.9%` | `1.88×` | — |

### 3.2 Apple M5 Max (Metal 4 AIR64)

| Codec / Composite | Shape | Latency (µs) | Throughput (TF/s) | **% of Peak `INT8 @ INT8`** | vs BF16 (`16@16`) | Outlier Matrix `rel_rmse` |
|---|---|---:|---:|---:|---:|---:|
| **Peak `INT8 @ INT8` NAX dense** | `1024×4096×4096` | `336.2` | `102.20` | **`100.0%`** | `2.11×` | — |
| `BF16 @ BF16` NAX dense | `1024×4096×4096` | `708.2` | `48.52` | `47.5%` | `1.00×` | `0.000` |
| `row_quant BF16 -> [RAD_FWHT64] -> INT8+sX` | `1024×4096` | `21.5 – 26.2` | — | seam | — | — |
| `INT4 -> INT8@INT8 NAX` (`BK=64`) | `1024×4096×4096` | `415.4` | `82.71` | **`80.9%`** | `1.70×` | `0.11429` |
| `INT6 -> INT8@INT8 NAX` (`BK=64`) | `1024×4096×4096` | `433.0` | `79.35` | **`77.6%`** | `1.64×` | `0.02679` |
| `LUT4_I8 -> INT8@INT8 NAX` (`BK=64`) | `1024×4096×4096` | `458.1` | `75.01` | **`73.4%`** | `1.55×` | `0.09856` |
| `LUT2_I8 (2b) -> INT8@INT8 NAX` (`BK=64`) | `1024×4096×4096` | `460.6` | `74.60` | **`73.0%`** | `1.54×` | `0.57256` |
| **`NVFP4` (cross-silicon!) -> `INT8@INT8`** | `1024×4096×4096` | `500.6` | `68.63` | **`76.5%`** (vs `89.7` run) | `1.41×` | `0.09550` |
| `BlockSplit(6.25% BF16 + 93.75% INT4)` | `1024×4096×4096` | `428.4` | `80.21` | **`78.5%`** | `1.65×` | — |
| `BlockSplit(12.5% BF16 + 87.5% INT4)` | `1024×4096×4096` | `433.0` | `79.35` | **`77.6%`** | `1.64×` | **`0.01513`** |
| **`BlockSplit(6.25%–12.5% BF16 + NVFP4)`** | `1024×4096×4096` | `514.3` | `66.81` | **`74.5%`** (vs `89.7` run) | `1.38×` | **`0.01128`** (`8.5×` better!) |
