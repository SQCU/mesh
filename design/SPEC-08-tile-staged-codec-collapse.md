# SPEC-08: Tile-Staged Codec Collapse & Full Peak Hardware Lowerer Recovery

## Goal

Eliminate the structural ridgeline regressions and Potemkin scalar stubs introduced by the `885b4cec5` / `0a0af6970` LoC-ratchet amputations by:

1. **Deleting the static oracle (`ir_oracle.py`, `architecture_lint.py`):** Remove arbitrary `monolith_loc_ratchet = 2000 LoC` ceilings that incentivized replacing tuned hardware lowerers with scalar stubs.
2. **Parseval Basis Propagation (`EdgeReprState.basis`):** Propagate `PLAIN_FWHT` / `RADEMACHER_FWHT` onto the activation edge `A` via vectorized 4-warp / 4-SG `repr_convert` (or producer epilogue) and lower the contraction with `skip_fwht=True` ($\langle H D x, H D w \rangle = \langle x, w \rangle$).
3. **Unified 4-SG Double-Buffered NAX Compressed-Tile Engine (Apple M5 Max):** `emit_nax_codec_gemm` in `air_emitter.py` decodes compressed weight tiles into double-buffered `addrspace(3)` TG SRAM (with CTA TG LUT preload and `fast`-math `CodecAirVisitor`) and drives hardware `mpp::tensor_ops::matmul2d` (`dv_b16_tg_b16_f32`).
4. **SM120 Blackwell Native `W4A4 NVFP4` TC + Async `cp.async.16B` Staging + Real `SM120_TC_FA`:**
   - Hardware PTX `cvt.rn.satfinite.e2m1x2.f32` + `cvt.rn.satfinite.e4m3x2.f32` activation quantization into swizzled SMEM + `cp.async.16B` weight streaming + native **`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`** (`bk=64` and `bk=128`).
   - Restored complete `SM120_TC_FA` suite from `885b4cec5~1` (`lower_tc_fa_to_sm120_cuda`, `lower_tc_fa_bwd_to_sm120_cuda`, `lower_tc_paged_fa_to_sm120_cuda`, `lower_tc_splitkv_fa_to_sm120_cuda`, `lower_tc_dual_view_fa_to_sm120_cuda`) + full SIMT `sm120_jit_codegen.py` (`kv_micro` decode, `C2` matrix & zero-scratch affine scans, indirect grouped MoE / paged KV / ragged EP, 4-warp `repr_convert`) + M-batched `uint4` decode GEMV.
5. **Zero-Bloat K-Axis Direct-Sum `BlockSplitSum`:** Pack multi-stratum `BlockSplitSum` along 64-aligned K-column partitions (`K = sum(k_s)`) at exact stratum width (`4.75 bpe` vs old `10.50 bpe`) and accumulate all strata into one FP32 register tile on both M5 Max NAX and RTX 5090 TC.
6. **Apple M5 Max Complete `tile_air_lowering.py` Recovery:** Restored full-`D_v` compressed-KV attention (`_lower_c1_online_softmax_codec_kernel`, fixing the 64-element truncation bug), multi-SG `simdgroup_matrix_8x8` attention/GEMM, real indirect paged-KV / grouped MoE / ragged EP, `C2` matrix scan, Sigma-Delta $O(\sqrt{L})$ recurrent carry (`_lower_recurrent_carry`), and 4-SG `<2 x bfloat>` `repr_convert` (with fixed `RAD_FWHT64` sign polarity).

---

## Live Cross-Silicon Hardware Verification

### 1. Linear Codecs (`K=2048, N=2048`, 5/5 Decimal Cross-Silicon RMSE Parity)

| Codec | RTX 5090 Decode `16x2048` | RTX 5090 Prefill `1024x2048` | RTX 5090 RMSE | M5 Max Decode `16x2048` | M5 Max Prefill `1024x2048` | M5 Max RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BF16` | **10.0 µs** (`c0_gemv_v4`) | 60.3 µs (`142.4 TF/s`) | `0.00002` | 20.9 µs (`nax_fullk`) | 289.0 µs (`29.7 TF/s`) | `0.00002` |
| `ATOM_INT4` | 11.8 µs | 110.8 µs (`77.6 TF/s`) | `0.05380` | 54.3 µs | 330.5 µs (`26.0 TF/s`) | `0.05381` |
| `ATOM_FP4_E2M1` (`NVFP4 TC`) | 13.5 µs | **46.4 µs (`185.2 TF/s`, 1.30× BF16!)** | `0.04751` | 64.2 µs | 367.3 µs (`23.4 TF/s`) | `0.04754` |
| `ATOM_LUT4_16` | **9.1 µs (1.10× BF16!)** | 117.2 µs (`73.3 TF/s`) | `0.04789` | 61.8 µs | 378.8 µs (`22.7 TF/s`) | `0.04786` |
| `FWHT64(INT4)` | 12.9 µs | 116.2 µs (`73.9 TF/s`) | `0.05387` | 97.5 µs | 348.2 µs (`24.7 TF/s`) | `0.05387` |
| `RAD_FWHT64(INT4)` | 12.9 µs | 116.0 µs (`74.1 TF/s`) | `0.05383` | 61.9 µs | **319.5 µs (`26.9 TF/s`, 91% BF16!)** | `0.05389` |
| `FWHT64(StreamLut2b)` (`2.02 bpe`) | 14.2 µs | 118.0 µs (`72.8 TF/s`) | `0.17133` | 102.0 µs | 355.3 µs (`24.2 TF/s`) | `0.17136` |
| `FWHT64(SparseTop1)` (`2.27 bpe`) | 20.0 µs | 167.3 µs (`51.3 TF/s`) | `0.15538` | 150.6 µs | 419.4 µs (`20.5 TF/s`) | `0.15558` |
| `BlockSplit(16:INT6+48:INT4)` | 14.5 µs | 97.7 µs (`88.0 TF/s`) | `0.04697` | 74.3 µs | 343.1 µs (`25.0 TF/s`) | `0.04697` |
| `FWHT64(BlockSplit)` | 15.6 µs | 102.6 µs (`83.7 TF/s`) | `0.04707` | 73.2 µs | 371.4 µs (`23.1 TF/s`) | `0.04703` |

### 2. FlashAttention (`B=16, Q=1024, KV=1024, D=128`) & Split-KV (`Q=64, KV=2048, skv=4`)

| Variant | RTX 5090 (`SM120_TC_FA`) | RTX 5090 RMSE | M5 Max (`APPLE_AIR_NAX_ATTN`) | M5 Max RMSE |
| :--- | ---: | ---: | ---: | ---: |
| `dense_1024` | **56.9 µs (`151.1 TF/s`)** | `0.00004` | **248.6 µs (`34.6 TF/s`, 64×64) / 282.0 µs (`30.5 TF/s`, 32×64)** | `0.00004` |
| `causal_1024` | **56.0 µs (`76.7 TF/s`)** | `0.00010` | **131.5 µs (`32.7 TF/s`, 64×64) / 173.0 µs (`24.8 TF/s`, 32×32)** | `0.00010` |
| `softcap_1024` (`cap=50`) | **59.6 µs (`72.1 TF/s`)** | `0.00010` | **202.9 µs (`21.2 TF/s`, 64×64)** | `0.00010` |
| `splitkv4_64x2k` | **20.3 µs (`52.8 TF/s`)** | `0.00003` | `emit_streaming_softmax(num_splits=4)` + `emit_monoid_split_combine` | verified |

### 3. Compressed-KV Online Softmax Attention (`B=8, Q=64, KV=512, D_k=128, D_v=128`)

| KV Codec | RTX 5090 `gpu_us` | RTX 5090 `rmse_vs_decoded` | M5 Max `gpu_us` | M5 Max `rmse_vs_decoded` (`lo64` / `hi64`) |
| :--- | ---: | ---: | ---: | ---: |
| `KV_INT4` | 129.6 µs | `0.000057` | 212.1 µs | `0.000056` (`0.000054` / `0.000058`) |
| `KV_NVFP4` | 167.4 µs | `0.000065` | 433.0 µs | `0.000058` (`0.000057` / `0.000060`) |
| `KV_FWHT64_INT4` | 244.1 µs | `0.000060` | 654.0 µs | `0.000060` (`0.000058` / `0.000062`) |

### 4. Recurrent Carry ($O(\sqrt{L})$ Sigma-Delta) & `C2` Matrix Scan (Apple M5 Max)

- **`recurrent_carry (16x2048)`:** `47.8 µs`, `rmse_with_carry = 0.0000134` vs `0.001661` BF16-only (**124× precision gain**).
- **`c2_matrix_scan (4x64x32x32)`:** Restored & validated cleanly (`5,054 B` `.metallib`).
