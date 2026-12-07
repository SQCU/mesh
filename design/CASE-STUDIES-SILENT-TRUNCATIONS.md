# Case Studies in Silent Performance Truncation on Live Apple Silicon (M5 Ultra & M6 Mini)

> **Scope & Purpose.** A literate-programming post-mortem of four correctible silent-truncation defects discovered by measuring live Apple Silicon (`Apple M5 Ultra`, macOS 27.0, 80 CUs, `97 TF BF16 / 204 TOPS I8` spec; `Apple M6 Mini`, macOS 27.2.1, 12 CUs, `20.04 TF BF16 / 34.15 TOPS I8` spec) immediately following `SPEC-10`, `SPEC-11`, `SPEC-12`, and commit `aaad88186` (`HEAD` at audit: `c13673116`).
>
> **Core Thesis.** Every one of these four defects compiled cleanly, passed `mypy` (0 errors), passed `abi_schema --verify`, produced numerically exact outputs on live Metal 4 hardware, and violated zero runtime assertions. Yet together they silently surrendered **+43% to 2.01×** isolated GEMM throughput, **+24%** `int4` GEMM throughput, **70–300 µs/layer** of end-to-end graph latency (turning `B=1` `had_int8` on M5 Ultra from a win into a **1.09× regression** vs BF16), and **4×** coherent fabric write bandwidth on fused `direct-nhi` ring publish. Every single one arose from the same structural pathology: **replacing a capability- or hardware-parametric derivation with a narrow-cased local constant or asymmetric special-case**, and then failing to close the loop between declared capabilities, cost models, and emitters.

---

## 0. Executive Summary & Silicon Loss Ledger

| # | Defect | Affected Pipeline Stage | M6 Mini Measured Loss (`N=K=4096, M=512` unless noted) | M5 Ultra Measured Loss (`N=K=4096, M=512` unless noted) | Primary Failure Class |
|---|---|---|---|---|---|
| **1** | Arbitrary `BM, BN <= 64` tile ceiling | `tile_monoid_ir.py` + `solver_dispatch.py` + `air_emitter.py` | I8: `24.98` vs `35.65 TOPS` (`+42.7%`, `124.6% -> 177.9%` BF16); BF16: `9.20` vs `18.52 TF` (`2.01×`) | I8: `147.69` vs `164.69 TOPS` (`+11.5%`, `152.3% -> 169.8%` BF16; `186.28 TOPS = 192.0%` BF16 at `M=2048`) | Narrow-casing & orphaned policy cap |
| **2** | Unwired ABI-v2 `dv_i8_dv_i4_i32_v2` in `emit_nax_codec_i8_gemm` | `etc/air-capabilities.json` $\not\to$ `air_emitter.py` & `tile_monoid_ir.py` | `int4`: `28.16` vs `34.95 TOPS` (`+24.1%`, `140.5% -> 174.4%` BF16; `0 B` weight TG SRAM) | `int4`: `116.39` vs `143.86 TOPS` (`+23.6%`, `120.0% -> 148.3%` BF16) | Unconsumed capability bit + adjacent-module blindness + single-SKU test bias |
| **3** | Unfused `repr_convert` seams on `pointwise`/`allreduce_await` + `grid=(B,1,1)` launch | `graph_lowering_dp.py` + `tile_air_lowering.py` + `metal_direct_ring.py` + `metal_solved_exec.py` | `~300 µs/layer` overhead (2 unfused `repr_convert`/layer on 4-layer TP=2 graph) | `~70–90 µs/layer` overhead; at `B=1`, `1/80` CUs active (`1.25%` GPU), regressing `had_int8` (`200.1 µs`) behind BF16 (`183.6 µs`) | Epilogue asymmetry + solver/runtime grid divergence |
| **4** | Scalar `i16` coherent volatile stores in `_emit_pub_volatile_store` | `air_emitter.py` (all 3 full-K/codec NAX publish kernels) | `4×` coherent bus write transactions (`align 2` scalar vs `align 8` `<4 x bfloat>`/`i64`), throttling `direct-nhi` publish at `B=256/512` | `4×` coherent SLC/fabric write transactions (`1.05M–2.10M` vs `262K–524K` stores/layer at `B=256/512`) | Adjacent-emitter blindness + refactored anti-pattern propagation |

### Hardware Reference Baseline (`compiler/mesh_compiler/hardware_model.py` & `etc/air-capabilities.json`)

| Silicon | `gpu_arch` | CUs | `reg_file_bytes` / CU | `usable_sram_bytes` / CU | `max_warps_per_cu` | `tensorops_abi` | `nax_i8_i4_hw_fullk` | Measured Spec Roof (`BF16` / `I8`) |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Apple M5 Ultra** | `applegpu_g17s` | 80 (2×40) | `256 KiB` (`65,536` words) | `32 KiB` | 48 | v2 (`macOS 27.0`) | `true` | `97.0 TF` / `204.0 TOPS` |
| **Apple M6 Mini** | `applegpu_g18g` | 12 | `128 KiB` (`32,768` words) | `32 KiB` | 32 | v2 (`macOS 27.2.1`) | `true` | `20.04 TF` / `34.15 TOPS` |
| **Apple M5 Max** *(dev host)* | `applegpu_g17x` | 40 | `256 KiB` (`65,536` words) | `32 KiB` | 48 | v1 (`macOS 26.3.2`) | `false` | `48.5 TF` / `102.2 TOPS` |

Notice the third row: **Apple M5 Max on macOS 26.3.2 (ABI v1)** was the primary development and verification host during `SPEC-07` through `SPEC-12` (`00fbe7764`, `11c7dc27a`, `bc9bd1fd7`, `bf62134d2`, `aaad88186`). That single fact recurs across Cases 1, 2, and 3: what looked "close enough" on one 40-CU ABI-v1 machine silently crippled both smaller-CU/smaller-RF ABI-v2 silicon (M6 Mini, 12 CUs) and larger-CU ABI-v2 silicon (M5 Ultra, 80 CUs).

```mermaid
flowchart LR
    C["etc/air-capabilities.json\n(nax_i8_i4_hw_fullk: true)"] -. "Case 2: 0 readers" .-> X1["Dead capability bit"]
    H["hardware_model.py\n(ComputeUnitArch SRAM/RF)"] -. "Case 1: bypassed by\nhardcoded (16,32,64)" .-> T["tile_monoid_ir.py\n(nax_sh / raw_i8_sh)"]
    T --> SD["solver_dispatch.py\n(_check_in <= 64)"]
    DP["graph_lowering_dp.py\n(_EPILOGUE_CAPABLE_OPS\nomits silu & transfer)"] --> RC["tile_air_lowering.py\n(_lower_repr_convert_kernel\ngrid=(B,1,1))"]
    SD --> AE["air_emitter.py"]
    AE --> C2["emit_nax_codec_i8_gemm\n(Case 2: ABI-v1 TG unpack)"]
    AE --> C4["_emit_pub_volatile_store\n(Case 4: scalar i16 store)"]
    RC --> E2E["Live M5 Ultra & M6 Mini\nEnd-to-End Throughput"]
    C2 --> E2E
    C4 --> E2E
```

---

## Case 1 — Arbitrary Tile Ceiling (`BM, BN <= 64` Cap in `tile_monoid_ir.py` & `solver_dispatch.py`)

### 1.1 Exact Symptom & Measured Silicon Loss

At `N = K = 4096, M = 512`, both `APPLE_AIR_NAX_FULLK` (dense `BF16` and dense `INT8`) and `APPLE_AIR_NAX_CODEC` (`exec_codomain="i8"` and `"bf16"`) topped out at `64×64` tiles even though the Metal 4 NAX cooperative-tensor hardware natively executes `128×64` tiles with zero TG-SRAM spill and dramatically higher operand reuse.

| Silicon | Kernel / Dtype | Shape `(M, N, K)` | Capped Tile (`64×64`) | Uncapped Tile (`128×64`) | % BF16 Roof (`64×64` $\to$ `128×64`) | % I8 Roof (`64×64` $\to$ `128×64`) | Relative Gain |
|---|---|---|---:|---:|---:|---:|---:|
| **M6 Mini** (`20.04 TF / 34.15 TOPS`) | `dv_i8_dv_i8_i32` | `512 × 4096 × 4096` | `24.98 TOPS` | **`35.65 TOPS`** | `124.6%` $\to$ **`177.9%`** | `73.1%` $\to$ **`104.4%`** | **`+42.7%` (`1.43×`)** |
| **M6 Mini** (`20.04 TF / 34.15 TOPS`) | `dv_b16_dv_b16_f32` | `512 × 4096 × 4096` | `9.20 TF` | **`18.52 TF`** | `45.9%` $\to$ **`92.4%`** | — | **`+101.3%` (`2.01×`)** |
| **M5 Ultra** (`97.0 TF / 204.0 TOPS`) | `dv_i8_dv_i8_i32` | `512 × 4096 × 4096` | `147.69 TOPS` | **`164.69 TOPS`** | `152.3%` $\to$ **`169.8%`** | `72.4%` $\to$ **`80.7%`** | **`+11.5%` (`1.12×`)** |
| **M5 Ultra** (`97.0 TF / 204.0 TOPS`) | `dv_i8_dv_i8_i32` | `2048 × 4096 × 4096` | *(capped at `64×64`)* | **`186.28 TOPS`** | $\to$ **`192.0%`** | $\to$ **`91.3%`** | Near-peak NAX roof |

**Why the silicon loss is so large (especially `2.01×` on M6 Mini BF16 and `+43%` on M6 Mini I8).**
For a NAX Full-K tile of shape $(B_M, B_N)$ with `nsg = 4` (`128` threads):

- **Operand reuse & L2 weight traffic:** The tile computes $2 B_M B_N K$ ops while loading $(B_M b_A + B_N b_B) K$ bytes. Going from `64×64` to `128×64` increases the tile arithmetic intensity from $\frac{2 \cdot 64 \cdot 64}{64 + 64} = 64$ ops/element-fetched to $\frac{2 \cdot 128 \cdot 64}{128 + 64} = 85.33$ ops/element-fetched (**`+33.3%`**) and cuts the number of M-tiles $T_M = \lceil M / B_M \rceil$ in **half** (`8 -> 4` at `M=512`), halving L2/SLC weight-matrix refetch traffic $W_{\text{bytes}} \cdot T_M$. On M6 Mini (`16 MiB` L2, `622 GB/s` L2 BW, `142 GB/s` DRAM BW), a `4096×4096` BF16 weight matrix is `32 MiB` (`2×` L2 capacity), so halving $T_M$ directly cuts DRAM/SLC weight thrashing by `2×` — explaining the exact `2.01×` BF16 jump (`9.20 TF -> 18.52 TF`)!
- **Hardware feasibility under `ComputeUnitArch`:** Even on M6 Mini's smaller `128 KiB` register file (`32,768` 32-bit words, `max_regs_per_thread = 256`, `usable_sram_bytes = 32 KiB`), `_evaluate_candidate_plan` (`tile_monoid_ir.py:1533-1555`) computes for `128×64`, `nsg = 4` (`threads = 128`):
  - `sram_b = (128 + 64) * 4 = 768 B` (`2.3%` of `32 KiB`).
  - `est_regs = ceil(8192 / 128) + ceil((192 * 32 * b / 4) / 128) + 36` = **`112` regs/thread (I8)** or **`124` regs/thread (BF16)** — well inside `max_regs_per_thread = 256`, yielding `active_tgs = 2` (`8` warps/CU) on M6 Mini and `active_tgs = 4` (`16` warps/CU) on M5 Ultra.
  - `total_tgs = ceil(512/128) * ceil(4096/64) = 4 * 64 = 256` TGs (`21.3` TGs/CU on M6 Mini, `3.2` TGs/CU on M5 Ultra).
  - Crucially, `_evaluate_candidate_plan` **already models `l2_tot = ab_s * tn_c + wb_s * tm_c` and L2 port bandwidth (`tile_monoid_ir.py:1628-1675`)**; it was never wrong about `128×64` — **it was simply never shown `128×64`**.

### 1.2 Exact Code & Git Provenance

The ceiling is duplicated across **six** hardcoded candidate tuples and validation checks across three files, even though the underlying AIR64 emitter is already parametric:

1. **Candidate generator caps in [tile_monoid_ir.py](../compiler/mesh_compiler/tile_monoid_ir.py#L1747-L1787) (`pass_select_pareto_tile_plans`):**
   - **L1747–1748 (`nax_sh`, `fullk_sh`):**
     ```python
     nax_sh = ((32, 32, 64, 1), (32, 64, 64, 2), (64, 32, 64, 2), (64, 64, 64, 4))
     fullk_sh = (((16, 32, 64, 1), (16, 32, 64, 2), (16, 32, 64, 4), (16, 64, 64, 2), (16, 64, 64, 4)) + nax_sh) if prog.m <= 16 else nax_sh
     ```
     Used for `APPLE_AIR_NAX_FULLK` (L1750) and `APPLE_AIR_NAX_MIXED_STRATUM` (L1756). Notice that the NVIDIA SM120 branch 55 lines below (L1804–1812) enumerates `(128, 128, ...)`, `(128, 64, ...)`, `(64, 128, ...)`, while the Apple branch stops hard at `64`.
   - **L1764–1772 (`raw_i8_sh`) & L1781–1785 (`codec_sh`):**
     ```python
     raw_i8_sh = (
         ...
         else (
             (32, 32, 64, 2), (32, 32, 64, 4), (32, 64, 64, 2), (32, 64, 64, 4),
             (64, 32, 64, 2), (64, 32, 64, 4), (64, 64, 64, 2), (64, 64, 64, 4),
             *(((64, 64, 128, 4), (64, 32, 128, 4)) if ((int(prog.k) - k_hi_g) % 128) == 0 and k_hi_g == 0 else ()),
         )
     )
     ```
2. **Dispatcher whitelist ceilings in [solver_dispatch.py](../compiler/mesh_compiler/solver_dispatch.py#L245-L401):**
   - `_emit_apple_air_nax_gemm` (L245): `bm, bn, nsg = _check_in(plan.bm, (16, 32, 64), "bm", isa), _check_in(plan.bn, (16, 32, 64), "bn", isa), _check_range(plan.num_subgroups, 1, 4, "num_subgroups", isa)`
   - `_emit_apple_air_nax_mixed_stratum` (L361): `bm, bn = _check_in(plan.bm, (32, 64), "bm", isa), _check_in(plan.bn, (32, 64), "bn", isa)`
   - `_emit_apple_nax_codec` (L398–400): `bm = _check_in(plan.bm, (16, 32, 64), "bm", isa); bn = _check_in(plan.bn, (16, 32, 64), "bn", isa)`
3. **Emitter contrast in [air_emitter.py](../compiler/mesh_compiler/air_emitter.py#L794-L905):**
   - `emit_nax_fullk_gemm` (L794–889) and `emit_nax_codec_i8_gemm` (L1067–1258) have **no `(16, 32, 64)` check at all** — they build `_CtCfg(BM, BN, ...)` and compute `bm_sh, bn_sh = _log2_exact(BM), _log2_exact(BN)` directly! (The only hidden assumption in `air_emitter.py` is `_emit_tg_scale_load_ir` at L653–668, which loads one scale per thread `%tid < ext_m`, hence requires `max(BM, BN) <= nsg * 32`; for `128×64, nsg=4` (`128` threads), even that holds!)
   - Only `emit_nax_codec_gemm` (L902) retains a literal `if BM not in (16, 32, 64) or BN not in (16, 32, 64)`.

**Git Forensic Trail:**
- `4f72cb345` (`2026-12-02`) & `37b684cda` (`2026-12-04`): `etc/air-capabilities.json` originally carried an explicit capability flag `"allow_128x64_tile"` (`true` on M5 Ultra and M5 Max, `false` on M4 Pro and M6).
- `ae1abc355` (`2026-12-04`) & `885b4cec5` (`2026-12-05`): When `pass_select_pareto_tile_plans` replaced the legacy capability `tile_policy` tables, `nax_sh` was transcribed as `((32, 32, 64, 1), (32, 64, 64, 2), (64, 32, 64, 2), (64, 64, 64, 4))`, omitting `128×64` and `64×128`.
- `00fbe7764` (`2026-12-05`, SPEC-07), `2b3ef0d03` (`2026-12-06`, SPEC-08), & `bc9bd1fd7` (`2026-12-06`, SPEC-11): Decode optimization expanded the tuple **downward** to `bm = 16` (`fullk_sh`, `_check_in(..., (16, 32, 64))`), fixing `M <= 16` decode without ever inspecting the `M >= 128` upper end.
- `c8249a2fd` (`2026-12-06`): Deleted `"allow_128x64_tile"` from `etc/air-capabilities.json` under the goal of objective microarch-driven solving — **but never replaced it with a `ComputeUnitArch`-derived candidate generator in `tile_monoid_ir.py` or deleted the `_check_in(..., (16, 32, 64))` guards in `solver_dispatch.py`**. The old cap became invisible.
- `aaad88186` (`2026-12-06`): Added `raw_i8_sh` with `bk = 128`, copying the `BM, BN <= 64` ceiling verbatim.

### 1.3 Failure Taxonomy

- **Narrow Casing:** Enumerating a hand-picked 4-element tuple `nax_sh` instead of generating the feasible power-of-two lattice from microarchitectural constraints.
- **Orphaned Policy Cap (Half-Completed Deletion):** Deleting `"allow_128x64_tile"` from the JSON capability database while leaving the narrower `<= 64` ceiling hardened into Python code in 6 places.
- **Asymmetric Optimization Pressure:** `SPEC-07` audited `M=1..16` decode latency (discovering the missing lower bound `bm=16`), while `SPEC-10` compared M5 Max `INT8@INT8` against M5 Max `64×64` `INT8@INT8` as its own "100% peak" baseline (`102.20 TF/s`), masking the fact that the baseline itself was artificially capped!

### 1.4 Invariant Violated

> **Hardware-Parametric Tile Lattice Invariant.** The candidate tile set $\mathcal{T}(\text{ISA}, \text{CU}, \text{prog})$ must be the **complete** power-of-two lattice $\{(B_M, B_N, B_K, n_{\text{sg}})\}$ bounded solely by:
> 1. Native MMA atom divisibility ($B_M \ge m_{\text{mma}}, B_N \ge n_{\text{mma}}, B_K \ge k_{\text{mma}}$, powers of two);
> 2. Physical `ComputeUnitArch` feasibility (`sram_b <= cu.usable_sram_bytes`, `est_regs <= cu.max_regs_per_thread`, `nsg <= cu.max_warps_per_cu`, `nsg * warp_size <= cu.max_threads_per_tg`);
> 3. Hardware descriptor validity (e.g., `BM * BN` within cooperative-tensor register budget).
>
> Downstream dispatchers (`solver_dispatch.py`) and emitters (`air_emitter.py`) must validate **structural invariants** (power-of-two, MMA divisibility, `sram_b <= usable_sram_bytes`), never a hardcoded upper-bound whitelist `(16, 32, 64)` that duplicates and narrows the solver's domain.

### 1.5 The Parametric Fix

Delete the `<= 64` ceilings rather than patching `(128, 64)` onto one tuple:

1. **Derive the NAX candidate lattice from `ComputeUnitArch` in `tile_monoid_ir.py`:** Replace `nax_sh`, `fullk_sh`, `raw_i8_sh`, and `codec_sh` with a single lattice generator parameterized by `(cu.usable_sram_bytes, cu.reg_file_words, cu.max_regs_per_thread, cu.max_warps_per_cu, mma_spec)`:
   - $B_M \in \{16, 32, 64, 128\}$ (pruned only by `bm <= next_pow2(max(16, prog.m))` or `est_regs <= cu.max_regs_per_thread`),
   - $B_N \in \{16, 32, 64, 128\}$ (subject to `bn >= 32` for NAX Full-K and `(bm * bn) / (nsg * 32) <= cu.max_regs_per_thread - overhead`),
   - $n_{\text{sg}} \in \{1, 2, 4, 8\}$ (bounded by `cu.max_warps_per_cu` and `max_threads_per_tg`),
   - letting `_evaluate_candidate_plan` prune infeasible points objectively via `sram_b > cu.usable_sram_bytes or est_regs > cu.max_regs_per_thread` (`tile_monoid_ir.py:1552`).
2. **Delete whitelist `_check_in(..., (16, 32, 64))` in `solver_dispatch.py` (L245, L361, L398–399) and `air_emitter.py` (L902):** Replace with power-of-two + MMA-atom minimum checks (`_check_pow2_ge(bm, 16)`, `_check_pow2_ge(bn, 16)` and `sram_budget_bytes`).
3. **Make `_emit_tg_scale_load_ir` (`air_emitter.py:653–668`) loop-strided over `max_wg`:** Replace the single `icmp ult %tid, ext` guard with a strided loop (`k = %tid; k < ext; k += max_wg`) so any `BM > max_wg` or `BN > max_wg` (e.g., `128×64` at `nsg=2`, or `128×128` at `nsg=4`) loads all scales cleanly with zero special cases.

---

## Case 2 — Unwired Hardware-Native `dv_i8_dv_i4_i32_v2` (ABI v2) in `emit_nax_codec_i8_gemm`

### 2.1 Exact Symptom & Measured Silicon Loss

On macOS 27 Apple Silicon (`M5 Ultra` and `M6 Mini`), Metal 4 TensorOps ABI v2 exposes the hardware-native `INT8 × INT4 -> INT32` direct-from-device cooperative matmul intrinsic (`__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i4_i32_v2`), which consumes packed 4-bit weights straight from device memory with **0 bytes of weight TG SRAM** and **0 software nibble-unpack ALU instructions**. Yet compiling an `ATOM_INT4` (or `OrthoWrap(FWHT64, ATOM_INT4)`) linear layer via `APPLE_AIR_NAX_CODEC` (`emit_nax_codec_i8_gemm`) ignored ABI v2 completely, allocating `8–16 KiB` of double-buffered TG SRAM (`sm_c`) and executing a manual software bit-shift nibble unpacker (`_emit_i8_unpack_stage("int4", ...)`) into `dv_i8_tg_i8_i32_v2`.

| Silicon | Kernel Path (`int4` weight, `M=512, N=K=4096`) | Weight TG SRAM | Throughput | % BF16 Roof | % I8 Roof | Relative Gain |
|---|---|---:|---:|---:|---:|---:|
| **M6 Mini** (`20.04 TF / 34.15 TOPS`) | ABI-v1 TG-SRAM software unpack (`dv_i8_tg_i8_i32_v2`) | `8–16 KiB` | `28.16 TOPS` | `140.5%` | `82.5%` | — |
| **M6 Mini** (`20.04 TF / 34.15 TOPS`) | **HW-native `dv_i8_dv_i4_i32_v2` (ABI v2)** | **`0 B`** | **`34.95 TOPS`** | **`174.4%`** | **`102.3%`** | **`+24.1%` (`1.24×`)** |
| **M5 Ultra** (`97.0 TF / 204.0 TOPS`) | ABI-v1 TG-SRAM software unpack (`dv_i8_tg_i8_i32_v2`) | `8–16 KiB` | `116.39 TOPS` | `120.0%` | `57.1%` | — |
| **M5 Ultra** (`97.0 TF / 204.0 TOPS`) | **HW-native `dv_i8_dv_i4_i32_v2` (ABI v2)** | **`0 B`** | **`143.86 TOPS`** | **`148.3%`** | **`70.5%`** | **`+23.6%` (`1.24×`)** |

**Compounding Loss with Case 1:** Beyond the `+24%` direct software-unpack + TG-barrier penalty (`_emit_i8_dbuf_kloop` issues a threadgroup barrier every `BK = 64` K-step, i.e., `64` barriers across `K = 4096`!), allocating `2 * BN * BK = 8–16 KiB` of TG SRAM per threadgroup halves TG occupancy on M6 Mini/M5 Ultra and makes `128×64` / `64×128` tiles collide with `sram_budget_bytes` (`32 KiB`). Hardware-native `dv_i8_dv_i4_i32_v2` requires **0 bytes** of weight TG SRAM and **0 K-loop barriers** (`_BK_FULL`).

### 2.2 Exact Code & Git Provenance

Every single piece of infrastructure for ABI-v2 hardware `i8@i4` **already existed in the repository** — in the same JSON file, the same `AirCapability` struct, and the **same Python file** (`air_emitter.py`) — yet `emit_nax_codec_i8_gemm` and `tile_monoid_ir.py` never read it:

1. **Declared capability bit (ZERO readers anywhere in `compiler/`):**
   - [etc/air-capabilities.json](../etc/air-capabilities.json#L40-L43) (`M5 Ultra`, macOS 27.0, `version: 2`): `"nax_i8_i4_hw_fullk": true`
   - [etc/air-capabilities.json](../etc/air-capabilities.json#L163-L166) (`M6 Mini`, macOS 27.2.1, `version: 2`): `"nax_i8_i4_hw_fullk": true`
   - [etc/air-capabilities.json](../etc/air-capabilities.json#L85-L88) (`M5 Max`, macOS 26.3.2, `version: 1`): `"nax_i8_i4_hw_fullk": false`
   - [etc/air-capabilities.json](../etc/air-capabilities.json#L130-L133) (`M4 Pro`, macOS 26.5.1, `version: 1`): `"nax_i8_i4_hw_fullk": false`
   - [air_target.py](../compiler/mesh_compiler/air_target.py#L67-L68): `AirCapability.has_feature(self, name: str) -> bool` is defined — and **`grep -rn "nax_i8_i4_hw_fullk\|has_feature" compiler/` returns 0 call sites across the entire compiler!**
2. **SDK & adjacent-function proof in [air_emitter.py](../compiler/mesh_compiler/air_emitter.py):**
   - `MPPTensorOpsMatMul2dImpl.h` (Apple SDK, L1811–1813 & L6041) declares `__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i4_i32` (v2 symbol `_v2` on macOS 27).
   - `air_emitter.py:24–28`: `_NAX_OP_RUN[("i8", "i4")] = "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i4_i32_v2"` is ALREADY in the module-level dispatch table!
   - `air_emitter.py:801–822` (`emit_nax_fullk_gemm`, 245 lines **above** `emit_nax_codec_i8_gemm`): ALREADY supports `("i8", "i4")` on `self.cap.abi_version >= 2`!
   - `air_emitter.py:1671–1742` (`add_mixed_stratum_contraction_air`, 410 lines **below** `emit_nax_codec_i8_gemm`): ALREADY branches `b_is_i4 = (q_bits == 4) and (self.cap.abi_version >= 2)` and emits zero-SRAM `_BK_FULL` `_NAX_OP_RUN[("i8", "i4")]` on ABI v2 while falling back to TG-SRAM unpack on ABI v1!
   - `air_emitter.py:1782–1797` (`add_mixed_stratum_ks4_air`): ALREADY uses `_NAX_OP_RUN[("i8", "i4")]` on ABI v2!
3. **The blind spot in [air_emitter.py](../compiler/mesh_compiler/air_emitter.py#L1067-L1214) (`emit_nax_codec_i8_gemm`):**
   - **L1086:** `if bulk_kind != "int8" and ((BN * (eff_bk // 16)) % max_wg != 0 or (max_wg % BN) != 0): raise ValueError(...)` — enforces TG-unpack divisibility on `int4`!
   - **L1091 & L1143:** `elif bulk_kind != "int8":` — allocates `[2 * BN * eff_bk x i8]` TG SRAM for `int4`!
   - **L1136–1137:** `lo_bk, lo_rel, lo_mode = (_BK_FULL, 0, 0) if bulk_kind == "int8" else (eff_bk, 1, 1)` and `ct_lo = _CtCfg(BM, BN, lo_bk, dt_i8, dt_i8, ...)` — hardcodes `dt_b = dt_i8` and tiled `eff_bk` for `int4`!
   - **L1170–1182:** `if bulk_kind == "int8": ... _ct_run(_NAX_OP_RUN[('i8', 'i8')], ...) else: ... _emit_i8_dbuf_kloop(... _emit_i8_unpack_stage("int4", ...))` — **unconditionally** lowers `bulk_kind == "int4"` through the ABI-v1 software nibble-unpack loop!
4. **The matching cost-model blind spot in [tile_monoid_ir.py](../compiler/mesh_compiler/tile_monoid_ir.py):**
   - `_codec_physical_profile` (L1115–1116): only zeroes `dec_ops = 0.0` when `i8_geom[0] == "int8" and i8_geom[1] == 0`; for `"int4"` it charges software decode ALU overhead `dec_ops >= 2.5` even on ABI-v2 silicon!
   - `_evaluate_candidate_plan` (L1535–1542): only sets `sram_b = (bm + bn) * 4` for `i8_g[0] == "int8"`; for `"int4"` it always charges `2 * bn * bk` (`8–16 KiB`) TG SRAM!
   - `pass_select_pareto_tile_plans` (L1777): `if b_kind != "int8" and (((bn * (bk // 16)) % wg_sz) != 0 or (wg_sz % bn) != 0): continue` — prunes valid `int4` tiles (such as `BM=128, BN=64, nsg=2` or `BN=128, nsg=2`) using an unpacker constraint that doesn't exist in hardware!

**Git Forensic Trail:**
- `4f72cb345`, `8c289ad19`, `181aa0e05` (`2026-12-02`): Introduced `etc/air-capabilities.json` (`nax_i8_i4_hw_fullk`), `emit_nax_fullk_gemm` HW `i4`, and `add_mixed_stratum_contraction_air` ABI v1/v2 branching.
- `37b684cda` (`2026-12-04`): Added `27.2.1:26B131:apple_m6` with `"nax_i8_i4_hw_fullk": true`.
- `11c7dc27a` (`2026-12-06`, SPEC-10): Authored `emit_nax_codec_i8_gemm` while developing and benchmarking live on **M5 Max (macOS 26.3.2, ABI v1, `nax_i8_i4_hw_fullk: false`)**. Because M5 Max required TG-SRAM unpack for `int4`, `emit_nax_codec_i8_gemm` was written as `if bulk_kind == "int8": <fullk> else: <tg_unpack>`, silently discarding ABI v2 on M5 Ultra and M6 Mini.
- `aaad88186` (`2026-12-06`): Refactored `emit_nax_codec_i8_gemm` and added `_apple_i8_codec_geom` in `tile_monoid_ir.py`, cementing `bulk_kind == "int8"` as the sole direct-from-device condition in both the cost model and emitter.

### 2.3 Failure Taxonomy

- **Unconsumed Capability Bit:** `nax_i8_i4_hw_fullk` was declared in `etc/air-capabilities.json`, deserialized into `AirCapability.features`, given a helper `AirCapability.has_feature()`, and then **never queried anywhere**.
- **Adjacent-Module (Same-File!) Blindness:** Two sibling functions in the exact same file (`emit_nax_fullk_gemm` and `add_mixed_stratum_contraction_air`) already implemented ABI-v2 `dv_i8_dv_i4_i32_v2`, yet `emit_nax_codec_i8_gemm` re-implemented the `i8` path from scratch without sharing the direct-vs-TG predicate.
- **Single-SKU Verification Blindspot:** Verifying `SPEC-10` on M5 Max (ABI v1) confirmed that `int4` ran at `80.9%` of M5 Max's `INT8@INT8` peak — hiding the fact that on ABI-v2 silicon (M5 Ultra & M6 Mini), `int4` was running a software fallback instead of the native hardware instruction.

### 2.4 Invariant Violated

> **Capability-Linear Consumption Invariant (Extension of `SolverLedger` Law 2).** Every boolean feature bit in `AirCapability.features` (and `ComputeUnitArch.mma_units`) is a **linear capability obligation**: if a target declares `nax_i8_i4_hw_fullk = true`, then **no** lowering path handling `(i8, int4)` may silently demote to a software-unpack fallback without an explicit, audited structural incompatibility (e.g., non-linear LUT or `int6` packing that has no hardware atom). Equivalently:
> $$\text{direct\_hw\_mma}(\text{bulk\_kind}, \text{cap}) \iff (\text{bulk\_kind} = \text{int8}) \lor \big(\text{bulk\_kind} = \text{int4} \land \text{cap.has\_feature}(\text{"nax\_i8\_i4\_hw\_fullk"})\big)$$
> must be a **single pure predicate** shared by `_codec_physical_profile`, `_evaluate_candidate_plan`, `pass_select_pareto_tile_plans`, and `emit_nax_codec_i8_gemm`.

*(Note also a secondary layout check: confirm signed two's-complement `int4` nibble packing order matches `MPPTensorOpsMatMul2dImpl.h` `tc_i4 = 20` — low nibble = even `k`, high nibble = odd `k`, which `emit_nax_fullk_gemm` and `add_mixed_stratum_contraction_air` already use via `bq_row_bytes = k_lo // 2`, `eB0 = k_lo`, `sB1 = k_lo`.)*

### 2.5 The Parametric Fix

1. **Single predicate `supports_hw_direct_i8_bulk(bulk_kind: str, cap: AirCapability) -> bool`:** Returns `True` iff `bulk_kind == "int8"` or (`bulk_kind == "int4"` and `cap.abi_version >= 2` and `cap.has_feature("nax_i8_i4_hw_fullk")`).
2. **Replace every `bulk_kind == "int8"` / `bulk_kind != "int8"` check** in `emit_nax_codec_i8_gemm` (`air_emitter.py:1086, 1091, 1136, 1143, 1170`), `_codec_physical_profile` (`tile_monoid_ir.py:1115`), `_evaluate_candidate_plan` (`tile_monoid_ir.py:1539`), and `pass_select_pareto_tile_plans` (`tile_monoid_ir.py:1777`) with `direct_hw = supports_hw_direct_i8_bulk(bulk_kind, cap)` (using `air_capability_for_node(node)` in `tile_monoid_ir.py`, or exposing `HwOperand.I4` in `ComputeUnitArch.mma_units` for ABI-v2 Apple nodes so `node.supports_mma(HwOperand.I4)` is directly queryable without even touching JSON!).
3. **In `emit_nax_codec_i8_gemm` direct-HW branch (`air_emitter.py:1170–1181`):** Parameterize `dt_b = dc["i4" if b_is_i4 else "i8"]`, `tc_b = tdc["i4" if b_is_i4 else "i8"]`, `w_row_bytes = (k_lo // 2) if b_is_i4 else k_lo`, and `op_run = _NAX_OP_RUN[("i8", "i4") if b_is_i4 else ("i8", "i8")]` — identical to `add_mixed_stratum_contraction_air` (L1683–1684, L1737–1741) — deleting the divergence entirely.

---

## Case 3 — Unfused `repr_convert` Seams on `pointwise` (`silu`/`swiglu`) and `allreduce_await`, plus Single-TG-Per-Row Launch Underutilization

### 3.1 Exact Symptom & Measured Silicon Loss

On the live 4-layer TP=2 benchmark graph (`linear -> allreduce -> silu -> linear` per layer, running `had_int8` / `OrthoWrap(FWHT64, INT8)` weights), **two separate, unfused `repr_convert` kernels** (`STD_BF16 -> HAD64_I8`) were materialized per layer — one after `allreduce_await` and one after `silu` — and each `per_row` `repr_convert` kernel launched with `grid = (B, 1, 1)` (one threadgroup per row).

| Silicon | Workload / Regime | Unfused Seams / Layer | Launch Grid (`repr_convert`) | Active CUs at `B=1` | Measured Seam Penalty | Net End-to-End Impact |
|---|---|---:|---|---:|---:|---|
| **M5 Ultra** (`80` CUs) | 4-layer TP=2 `had_int8` | **2** (`allreduce_await` exit + `silu` exit) | `(B, 1, 1)` | **`1 / 80` (`1.25%`)** | **`~70–90 µs / layer`** | At `B=1`: `had_int8` **`200.1 µs`** vs BF16 **`183.6 µs`** (**net regression!**) |
| **M6 Mini** (`12` CUs) | 4-layer TP=2 `had_int8` | **2** (`allreduce_await` exit + `silu` exit) | `(B, 1, 1)` | **`1 / 12` (`8.33%`)** | **`~300 µs / layer`** | Erases the `1.78×` NAX `I8` compute speedup |

**Why the penalty is doubly catastrophic:**
1. **Two full DRAM round-trips + two extra kernel launches per layer:** Every row (`C = 4096`) is written as `BF16` (`8 KiB`) by `allreduce_await` (or `silu`), then immediately reloaded as `BF16` by `repr_convert`, rotated via `FWHT64`, reduced for per-row absmax, and written back as `INT8 + float sX` (`4 KiB`). On `had8`/`had6_pk` wire codecs, it is **even worse**: `air_mesh0_aot_await_*` (`metal_direct_ring.py:1674–1675`) already holds the reduced sum in `FP32` registers **in the `RAD_FWHT64` basis**, explicitly executes an **inverse `FWHT64`** (`ifw_ir`) to store identity `BF16` to DRAM, and then `repr_convert` immediately loads that `BF16` back from DRAM and runs a **forward `FWHT64`** right back into the exact same Hadamard basis!
2. **1/80 CU serialization at small `B` + TG-SRAM occupancy cap at large `B`:** Because `scale_mode == "per_row"` forces `grid = (B, 1, 1)` (`pr_nsg = 4`, `128` threads/TG), at `B = 1` on M5 Ultra **79 out of 80 GPU cores sit completely idle** while 1 core executes `4096 / (4 * 64) = 16` sequential 64-element FWHT64 butterfly iterations, writes all `4096` `float` elements into `16 KiB` of TG SRAM (`sm_buf`), hits a threadgroup barrier, and reads them back scalarly to quantize. Even at large `B`, the `16 KiB` TG-SRAM cache (`use_tg_cache = C <= 4096`) caps occupancy to `2 TGs/CU` (`8` warps/CU out of `48` on M5 Ultra / `32` on M6 Mini).

```mermaid
flowchart LR
    subgraph Current["Current Lowered Layer (2 Unfused Seams, grid=(B,1,1))"]
        L1["linear_1\n(HAD64_I8 -> STD_BF16)"] --> AR["allreduce_await\n(exits STD_BF16 only)"]
        AR -->|"extra DRAM RW\n+ 1/80 CU at B=1"| RC1["repr_convert #1\nSTD_BF16 -> HAD64_I8"]
        AR --> SI["silu\n(flat 1D gid_u1,\nexits STD_BF16 only)"]
        SI -->|"extra DRAM RW\n+ 1/80 CU at B=1"| RC2["repr_convert #2\nSTD_BF16 -> HAD64_I8"]
        RC2 --> L2["linear_2\n(HAD64_I8 -> STD_BF16)"]
    end
```

### 3.2 Exact Code & Git Provenance

This defect is a four-file chain of asymmetric op whitelists and solver/runtime disagreement:

1. **Asymmetric epilogue whitelist in [graph_lowering_dp.py](../compiler/mesh_compiler/graph_lowering_dp.py):**
   - **L382 (`_EPILOGUE_CAPABLE_OPS`):**
     ```python
     _EPILOGUE_CAPABLE_OPS = frozenset({
         "rms_norm", "welford", "layer_norm", "swiglu", "geglu",
         "gate_up_act", "dual_contract_act", "linear", "gemm",
         "wcodec_linear", "moe", "linear_dx", "linear_dw",
         "attention", "streaming_softmax", "draft_gather_gqa_fwd",
     })
     ```
     - **`silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `softcap`, `add`, `residual_add`, `mul`, `bias_add` are ALL omitted**, so `spec.producer_supports_fused_epilogue` (L764) is unconditionally `False` for `silu`!
     - **`transfer` (`MG_OP_ALLREDUCE` $\to$ `allreduce_await`) is omitted**, AND **L1321** (`_feasible_output_states`) hardcodes `if spec.op_kind == "transfer": return (in_state,)`, forbidding the DP from even considering a fused `STD_BF16 -> HAD64_I8` (or `HAD64_FP32 -> HAD64_I8`) exit on `allreduce_await`!
   - **L1146–1150 vs L1165–1169 (`_build_tile_program_for_node`):**
     - `rms_norm` (L1149) explicitly injects `r_extra = {"scale_mode": "per_row"} if out_state.is_i8 else {}`.
     - `_POINTWISE_LIFT_OPS` (L1165–1169) — which handles **both** `silu` and `swiglu`/`geglu`! — does **not** inject `scale_mode="per_row"`.
   - **L2398–2404 (post-DP scale-edge synthesis):**
     ```python
     if eo.is_i8 and sp.op_kind == "rms_norm":
         se = f"{onm}__row_scale"
         ...
         out_names_list.append(se)
     ```
     **Only `rms_norm` receives a `__row_scale` companion edge!** Even `swiglu`/`geglu` (which L382 *claims* are epilogue-capable!) can never legally produce `HAD64_I8` because L2398 omits their scale edge!
2. **Asymmetric lowering in [tile_air_lowering.py](../compiler/mesh_compiler/tile_air_lowering.py):**
   - `_lower_rms_norm_kernel` (L2417–2500): Row-structured multi-SG kernel (`grid = (R, B, 1)`) with full fused `FWHT64 + per_row quant_i8 + %SX` output.
   - `_lower_pointwise_kernel` (L2571–2631): Launches as a **flat 1D element-wise kernel** (`gid_u1`, 1 element/thread, `grid = (ceil(B*M*N / wg), 1, 1)`), calls `_emit_fused_epilogue_f32` (L792–808, which supports only scalar `scale/bias/residual/act`), **silently drops `plan.emit_fwht64` and `quant_i8`**, has no `SX` output buffer, and doesn't even invoke `_reject_unsupported_simt_epilogue`!
   - `_lower_repr_convert_kernel` (L2702–2758): When `scale_mode == "per_row"`, hardcodes `pr_nsg = 4`, `pr_wg = 128`, `use_tg_cache = C <= 4096` (`16 KiB` `sm_buf`), and `extract_group_and_guard(2, (("row_idx", R), ("dummy_y", 1)))` — 1 TG per row!
3. **No epilogue exit in [metal_direct_ring.py](../compiler/mesh_compiler/metal_direct_ring.py#L1594-L1778) (`compile_mesh0_aot_collective_metallib`):**
   - `air_mesh0_aot_await_*` always emits `bfloat` or `float` (unless `chain_pub=True` re-packs for another wire crossing). It has zero `SX_OUT` argument and zero fused `FWHT64 + quant_i8` exit. On `had8`/`had6_pk` wire codecs (L1674–1675), it actively executes `ifw_ir` (inverse FWHT64) to leave the Hadamard basis even when the very next consumer requires `HAD64_I8`!
4. **Solver / Runtime Grid & Cost-Model Divergence:**
   - [metal_solved_exec.py](../compiler/mesh_compiler/metal_solved_exec.py#L1253-L1255):
     ```python
     elif prog.kind == "repr_convert":
         if str(dict(prog.metadata).get("scale_mode", "")).strip().lower() == "per_row":
             grid = (b * m, 1, 1)
     ```
   - [tile_monoid_ir.py](../compiler/mesh_compiler/tile_monoid_ir.py#L1564-L1566) (`_evaluate_candidate_plan`): Computes `total_tgs = math.ceil(te / max(64, threads * 4))` for `repr_convert` — predicting **8× to 32× more threadgroups** than `grid = (b * m, 1, 1)` actually launches!
   - [graph_lowering_dp.py](../compiler/mesh_compiler/graph_lowering_dp.py#L457-L461) (`estimate_seam_transition_us`): Estimates unfused seam latency as `launch_alpha_us + (b_in + b_out) / full_dram_bw`, assuming **100% CU utilization** even when `B = 1` runs on `1/80` CUs (`80×` slower than modeled)!

**Git Forensic Trail:**
- `885b4cec5` (`2026-12-05`): Defined `_EPILOGUE_CAPABLE_OPS` (L382) with `rms_norm` and `swiglu`/`geglu`, omitting `silu`/other pointwise ops and `transfer`.
- `403237c42` & `6dcf1c0cc` (`2026-12-06`): Built the singular SPEC-09 AOT `air_mesh0_aot_await_*` kernels (including 8-SG vectorized `had8`/`had6_pk` wire decode) targeting only `STD_BF16`/`STD_F32` outputs.
- `aaad88186` (`2026-12-06`): Retired standalone `emit_row_quant_i8` from `air_emitter.py` and wired `scale_mode == "per_row"` into `_lower_rms_norm_kernel`, `_lower_repr_convert_kernel` (`grid = (b * m, 1, 1)`), and `graph_lowering_dp.py:1149, 2372, 2398` — updating **only `rms_norm`** for fused `per_row` epilogue emission and scale-edge creation, while leaving `pointwise` (`silu`/`swiglu`) and `allreduce_await` unfused.

### 3.3 Failure Taxonomy

- **Epilogue Asymmetry (Narrow-Casing Fusion to One Op Kind):** Implementing fused `FWHT64 + per_row quant_i8 + __row_scale` specifically for `rms_norm` instead of factoring it as a uniform exit algebra on all row-producing ops.
- **Phantom Capability Advertisement:** Listing `swiglu`/`geglu` in `_EPILOGUE_CAPABLE_OPS` while `_lower_pointwise_kernel` silently drops `emit_fwht64` and `graph_lowering_dp.py:2398` omits their `__row_scale` edge.
- **Cost-Model / Runtime Grid Disagreement:** `graph_lowering_dp.py:461` (`estimate_seam_transition_us`) and `tile_monoid_ir.py:1566` (`total_tgs`) both model `repr_convert` as a full-GPU parallel kernel, hiding the catastrophic `1/80`-CU serialization of `grid = (b * m, 1, 1)` at `B = 1`.

### 3.4 Invariant Violated

> **Uniform Row-Epilogue Algebra & Grid-Cost Consistency Invariant.**
> 1. **Row-Epilogue Symmetry:** Every row-producing op $f: \mathbb{R}^{B \times C} \to \mathbb{R}^{B \times C}$ (`rms_norm`, `layer_norm`, `pointwise` ops including `silu`/`gelu`/`swiglu`/`add`, and `allreduce_await`) must compose with the **same** algebraic exit morphism:
>    $$\mathcal{E}_{\text{row}}: (\text{FP32 row in registers}) \xrightarrow{[\text{RAD\_FWHT64}]} \xrightarrow{[\text{per-row absmax } \to \text{INT8} + s_X]} \text{EdgeReprState}$$
>    and `graph_lowering_dp.py` must emit companion `__row_scale` edges purely from the predicate `eo.is_i8 and producer_fused_i8(sp, eo)` — **never** `sp.op_kind == "rms_norm"`.
> 2. **Basis Round-Trip Cancellation:** When `allreduce_await` decodes a Hadamard wire codec (`had8`/`had6_pk`) and its consumer edge state is `HAD64_*`, the inverse+forward pair $H^{-1} \circ H = I$ must cancel algebraically at compile time (0 FWHT butterflies in `await`!).
> 3. **Launch-Grid / Cost-Model Identity:** The `total_tgs` evaluated by `_evaluate_candidate_plan` (and `estimate_seam_transition_us`) MUST equal $\prod \text{grid}$ emitted by `metal_solved_exec.py` (enforced via `KernelLaunchContract`). Any kernel with `total_tgs < node.total_cus` when $B \cdot C \ge 256 \cdot \text{total\_cus}$ is a split-column underutilization bug.

### 3.5 The Parametric Fix

1. **Factor one shared `_emit_row_repr_exit(...)` helper in `tile_air_lowering.py`:** Extract the per-row `[RAD_FWHT64] + per-row absmax + INT8/BF16 store` trailer out of `_lower_rms_norm_kernel` and call it uniformly from:
   - `_lower_rms_norm_kernel`,
   - `_lower_pointwise_kernel` (switching automatically to row-tiled 2D mode whenever `plan.emit_fwht64` or `o_atom == TensorAtom.INT8_SYM`, instead of flat `gid_u1`!), and
   - `_lower_repr_convert_kernel` (when an unfused seam is genuinely required, e.g., graph entry or fan-out to mixed consumers).
2. **Add `out_repr_state` epilogue exit to `compile_mesh0_aot_collective_metallib` (`metal_direct_ring.py`):** Allow `await_mode == "reduce"` to emit `HAD64_I8` (skipping `ifw_ir` on `had8`/`had6_pk` wire codecs!) and `STD_I8`, writing `INT8` + `SX_OUT` directly out of the reduction registers.
3. **Unify `graph_lowering_dp.py`:** Add row-producing pointwise ops (`silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `add`, `residual_add`, `mul`, `bias_add`, ...) and `transfer` (when `await_mode == "reduce"`) to `_EPILOGUE_CAPABLE_OPS`, generalize `_feasible_output_states` (L1321) for `transfer`, and replace `if eo.is_i8 and sp.op_kind == "rms_norm":` (L2398) with `if eo.is_i8 and sp.producer_supports_fused_epilogue:` (attaching `scale_mode="per_row"` uniformly).
4. **Fix small-`B` multi-CU parallelism for per-row `quant_i8`:** When `R < node.total_cus` and `C >= 512`, split each row across `S_c = min(C // 256, ceil(node.total_cus / R))` threadgroups along columns (using either a 2-pass `atomic_max_f32` on `SX[row]` + quantize, or a compact split-row absmax combine), restoring `100%` CU occupancy at `B = 1` on 80-CU M5 Ultra, and make `tile_monoid_ir.py:1566` and `metal_solved_exec.py:1255` share the exact same grid formula via `ParetoTilePlan` / `KernelLaunchContract`.

---

## Case 4 — Scalar `i16` Coherent Volatile Publish in `_emit_pub_volatile_store`

### 4.1 Exact Symptom & Measured Silicon Loss

Fused zero-copy `direct-nhi` ring publish (`pub_mode = True` on `APPLE_AIR_NAX_FULLK` and `APPLE_AIR_NAX_CODEC`) eliminates the separate `stage_kick` copy kernel by having the producing GEMM write its `bfloat` output directly into the system-coherent DMA TX slab before firing the NHI doorbell (`_emit_air_pub_epilogue_ir`). However, `_emit_pub_volatile_store` (`air_emitter.py:742–756`) emits **one scalar 16-bit coherent volatile store (`@air.store.system_coherent.volatile.i16.p1i16`, `align 2`) per output `bfloat` element** inside the opaque cooperative-tensor per-element loop — issuing **4× more coherent bus transactions** and **4× more 2D address computations** than the `<4 x bfloat>` $\to$ `i64` (`align 8`) coherent store already implemented in `emit_nax_ks4_32x32_gemm` (`air_emitter.py:1328`)!

| Batch `B` (`N = 4096`, `BF16` TX slab) | Output Bytes | Scalar `i16` Coherent Stores (`_emit_pub_volatile_store`) | Vector `i64` Coherent Stores (`<4 x bfloat>`, as in KS4) | Transaction & Address-Calc Amplification |
|---:|---:|---:|---:|---:|
| `B = 64` | `512 KiB` | `262,144` (`align 2`) | `65,536` (`align 8`) | **`4.0×`** |
| `B = 256` | `2.0 MiB` | **`1,048,576`** (`align 2`) | **`262,144`** (`align 8`) | **`4.0×`** |
| `B = 512` | `4.0 MiB` | **`2,097,152`** (`align 2`) | **`524,288`** (`align 8`) | **`4.0×`** |

**Why scalar `i16` `system_coherent.volatile` is dramatically worse than an ordinary scalar `store bfloat`:**
Ordinary device stores coalesce across SIMD lanes in the L1 write buffer / cacheline fill buffer. By contrast, `@air.store.system_coherent.volatile.i16.p1i16` carries **both** `system_coherent` (bypassing private L1 caching to reach the system-level coherency point / I/O coherency fabric for Thunderbolt NHI DMA) **and** `volatile` (forbidding `air-opt` and the AGX backend compiler from merging adjacent 16-bit stores into 64-bit/128-bit bus writes!). Furthermore, inside `ct_c.iter_loop`, each element ALSO executes:
1. `__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate` (spilling `(lc, lr)` to an `alloca [2 x i32]` and reloading both);
2. Two `zext i32 -> i64`, one `mul nuw i64 %gr64, N`, one `add nuw i64`, one `getelementptr`, two `bitcast`s;
3. One non-coalesced 2-byte `system_coherent.volatile` bus write.

At `B = 256` and `B = 512`, those 1–2 million uncombined 2-byte coherent transactions saturate the coherent write queue and directly throttle fused `direct-nhi` publish throughput.

### 4.2 Exact Code & Git Provenance

**The scalar anti-pattern vs the vectorized sibling in the exact same file [air_emitter.py](../compiler/mesh_compiler/air_emitter.py):**

- **Scalar `i16` helper ([air_emitter.py:742–756](../compiler/mesh_compiler/air_emitter.py#L742-L756)):**
  ```python
  def _emit_pub_volatile_store(N: int, ext_m: Any, ext_n: Any, pred: bool, bf_var: str = "%bf", out_buf: str = "%Y") -> str:
      ...
      return (
          f"{pguard}  %gr = add nuw i32 %row0, %lr\n  %gc = add nuw i32 %col0, %lc\n"
          f"  %gr64 = zext i32 %gr to i64\n  %gc64 = zext i32 %gc to i64\n"
          f"  %y_rr = mul nuw i64 %gr64, {N}\n  %y_idx = add nuw i64 %y_rr, %gc64\n"
          f"  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* {out_buf}, i64 %y_idx\n"
          f"  %y_epi = bitcast bfloat addrspace(1)* %y_ep to i16 addrspace(1)*\n"
          f"  %bf_i16 = bitcast bfloat {bf_var} to i16\n"
          f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bf_i16, i16 addrspace(1)* noundef align 2 %y_epi) #9\n"
      )
  ```
  Called from **all three** full-K / codec NAX publish kernels:
  1. `emit_nax_fullk_gemm` ([air_emitter.py:837](../compiler/mesh_compiler/air_emitter.py#L837))
  2. `emit_nax_codec_gemm` ([air_emitter.py:1038](../compiler/mesh_compiler/air_emitter.py#L1038))
  3. `emit_nax_codec_i8_gemm` ([air_emitter.py:1236](../compiler/mesh_compiler/air_emitter.py#L1236))
  *(And similarly in `_emit_ks4_pred_epi` at [air_emitter.py:735](../compiler/mesh_compiler/air_emitter.py#L735), `tile_air_lowering.py:435`, and sharded `_emit_stage_kick_ir` at `metal_direct_ring.py:1420`.)*

- **Vectorized `i64` (`<4 x bfloat>`) reference right below it in `emit_nax_ks4_32x32_gemm` ([air_emitter.py:1327–1328](../compiler/mesh_compiler/air_emitter.py#L1327-L1328)):**
  ```python
  ls.append(f"  %{p}_outb = fptrunc <4 x float> %{p}_finf to <4 x bfloat>")
  ls += (
      [
          f"  %{p}_out64 = bitcast <4 x bfloat> %{p}_outb to i64",
          f"  %{p}_yp64 = bitcast bfloat addrspace(1)* %{p}_yp to i64 addrspace(1)*",
          f"  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %{p}_out64, i64 addrspace(1)* noundef align 8 %{p}_yp64) #9",
      ]
      if pub_mode else [f"  store <4 x bfloat> %{p}_outb, <4 x bfloat> addrspace(1)* %{p}_yvp, align 8"]
  )
  ```
  And in `metal_direct_ring.py` (`_emit_pack_store_ir` L913/L940 and unsharded `_emit_stage_kick_ir` L1362), every bulk coherent store uses `i64` (`align 8`), reserving `i16` strictly for the `<= 3`-element tail (`wo_slow` L971)!

**Git Forensic Trail:**
- `71a5ae15d` (`2026-12-05`, `Native AIR64 fused system_coherent strip-aware DIRECT_RING publish`): Introduced **both** `emit_nax_ks4_32x32_gemm`'s vectorized `<4 x bfloat> -> i64` coherent store **and** `emit_nax_fullk_gemm`'s scalar `i16` coherent store in the **very same commit**. Why? Because `KS4` already scattered accumulators into TG SRAM (`sm_red`), giving threads contiguous 4-element rows, whereas `fullk` iterated the opaque cooperative tensor one element at a time via `ct_c.iter_loop`. Rather than staging `fullk`'s `bfloat` output through TG SRAM to write `i64`, the commit took the path of least resistance and emitted scalar `i16` inside `iter_loop`.
- `2b3ef0d03` (`2026-12-06`, SPEC-08) & `b71351533` (`2026-12-05`): Duplicated the scalar `i16` store into `emit_nax_codec_gemm`.
- `aaad88186` (`2026-12-06`): Extracted the duplicated scalar `i16` IR into the helper `_emit_pub_volatile_store` and called it from `emit_nax_codec_i8_gemm` too — **canonizing a 4× performance bug into a shared abstraction**!

### 4.3 Failure Taxonomy

- **Adjacent-Emitter Blindness & Refactoring-Amplified Anti-Pattern:** The fast `i64` coherent store pattern existed 580 lines away in the same file since day one (`71a5ae15d`), yet refactoring the slow `i16` code into `_emit_pub_volatile_store` made it *easier* to reuse the slow path across all new kernels.
- **Opaque-Iterator Coupling:** Allowing the cooperative-tensor element iterator (`ct_c.iter_loop`, whose logical coordinate order is opaque and scalar) to directly drive `system_coherent.volatile` bus stores instead of decoupling register-to-TG scatter from contiguous TG-to-device coherent burst writes.

### 4.4 Invariant Violated

> **Coherent Bus Width Monotonicity Invariant.** No bulk loop over a dense row-major tile (`width >= 4` elements and `align >= 8`) may emit `@air.store.system_coherent.volatile.i16` or `.i8`. Bulk `system_coherent.volatile` writes MUST use the maximum hardware-aligned vector width (`i64` / `<4 x bfloat>` at `align 8`, or `<2 x i64>` where AIR supports 128-bit coherent stores); sub-64-bit `i16` coherent stores are permitted **exclusively** inside a bounded tail branch covering `< 4` unaligned remainder elements (`N % 4 != 0`).

### 4.5 The Parametric Fix

Delete `_emit_pub_volatile_store` and replace it with a single two-phase TG-staged vectorized coherent publisher `_emit_tg_coherent_publish_bf16(...)`:

1. **Phase 1 (Cooperative-tensor epilogue $\to$ TG SRAM `bfloat[BM * BN]`):**
   - Each NAX kernel (`emit_nax_fullk_gemm`, `emit_nax_codec_gemm`, `emit_nax_codec_i8_gemm`) writes its truncated `bfloat` output into a `[BM * BN x bfloat]` TG-SRAM staging buffer (`8 KiB` for `64×64`, `16 KiB` for `128×64` — **aliased at offset 0 over `sm_sb` / `sm_c`** in codec and mixed-stratum kernels once the K-loop finishes, so **zero** additional peak TG SRAM!).
   - Either via `ct_d.store_tg_b16` (if ABI provides it) or by scattering `%out_bf` to `sm_pub[%lr * BN + %lc]` inside `epi_loop`, followed by one `air.wg.barrier(2, 1)`.
2. **Phase 2 (Contiguous vectorized `i64` coherent burst sweep $\to$ Device TX slab):**
   - All `max_wg = nsg * 32` threads cooperatively sweep the `BM * (BN // 4)` contiguous 64-bit words of `sm_pub`:
     - Load `<4 x bfloat>` (or `i64`, `align 8`) from `addrspace(3)` (`sm_pub`),
     - Guard row/col bounds (`gr < M` and `gc + 4 <= N`),
     - Emit `@air.store.system_coherent.volatile.i64.p1i64(i64 %w64, i64 addrspace(1)* noundef align 8 %yp64) #9`,
     - Fall back to scalar `i16` **only** for the `<= 3` elements when `N % 4 != 0`.
   - Follow with `_emit_air_pub_epilogue_ir("%gx", ...)`.
3. **Apply the exact same rule** to `_emit_ks4_pred_epi` (`air_emitter.py:735`, using `i64` for full 4-column chunks inside valid rows and scalar `i16` only on the last partial chunk) and sharded `_emit_stage_kick_ir` (`metal_direct_ring.py:1420`, fast-pathing `i64` whenever `shard_bytes % 8 == 0`, matching `_emit_dual_width_copy_ir` at L1536!).

---

## 5. Whole-Program Dataflow Code Review Protocol

The four cases above prove that **correctness, type-checking (`mypy`), and isolated single-SKU microbenchmarks do not catch silent performance truncations**. Before merging any change to `compiler/mesh_compiler/` or `etc/`, every human or agent reviewer MUST execute the following six auditable checks across the full $L \circ S \circ F$ dataflow (`etc/*.json` $\to$ `hardware_model.py` $\to$ `graph_lowering_dp.py` $\to$ `tile_monoid_ir.py` $\to$ `solver_dispatch.py` $\to$ `air_emitter.py` / `tile_air_lowering.py` / `metal_direct_ring.py` / `sm120_*.py` $\to$ `metal_solved_exec.py`).

### Protocol Check 1 — Capability-Consumption Audit (Zero Dead Capability Bits)

*Prevents Case 2 (`nax_i8_i4_hw_fullk` declared in JSON, 0 readers in compiler).*

- **Rule:** Every capability key in `etc/air-capabilities.json` (`tensorops_abi.features.*`), `etc/m6-fleet-capabilities.json`, and every `MmaUnitSpec` / `EngineSpec` field in `hardware_model.py` must have **at least one live consumer** in both the cost model (`tile_monoid_ir.py` / `graph_lowering_dp.py`) AND the corresponding lowering emitter (`air_emitter.py` / `tile_air_lowering.py` / `sm120_*.py`).
- **Audit command / check:**
  1. Extract every key $k$ in `etc/air-capabilities.json` `tensorops_abi.features` and verify `grep -rn "$k" compiler/mesh_compiler/` finds both a solver/cost-model read and an emitter read (or delete the dead key).
  2. For every fast-path branch keyed on a codec/dtype string (e.g., `if bulk_kind == "int8":`), verify whether any other codec atom (`int4`, `fp8`, `fp4`) is natively supported on ANY target SKU's `AirCapability` or `ComputeUnitArch.mma_units`. If yes, replace the literal dtype equality with a capability-parametric predicate.
  3. Extend `SolverLedger` (`solver_ledger.py`) so target hardware capabilities (`hw_feature:<name>`) enter the ledger at lowering entry and must be explicitly discharged (consumed or acknowledged with a structural reason) by every MMA/codec lowerer.

### Protocol Check 2 — Tile-Shape Derivation Audit (Ban Hardcoded Tile Ceilings)

*Prevents Case 1 (`BM, BN <= 64` hardcoded across 6 sites).*

- **Rule:** No tile candidate list or dispatcher guard may impose an arbitrary upper bound on `(bm, bn, bk, nsg)` that is stricter than `ComputeUnitArch` (`usable_sram_bytes`, `reg_file_words`, `max_regs_per_thread`, `max_warps_per_cu`, `max_threads_per_tg`) or the hardware ISA descriptor.
- **Audit checklist:**
  1. Grep for `_check_in(plan.bm,` / `_check_in(plan.bn,` / `if BM not in (` in `solver_dispatch.py` and `air_emitter.py`. Any finite upper-bounded set `(16, 32, 64)` must be justified by a **hardware instruction limit** (e.g., fixed-shape KS4 `32×32` scatter buffer layout), never by "we only tested up to 64".
  2. Verify that `pass_select_pareto_tile_plans` generates tiles up to the `ComputeUnitArch` register/SRAM ceiling on **both** the smallest CU/RF target (`M6 Mini`: `128 KiB` RF, `12` CUs) and the largest CU/RF target (`M5 Ultra`: `256 KiB` RF, `80` CUs; `RTX 5090`: `170` SMs).
  3. Whenever a capability flag is deleted from `etc/*.json` (as `allow_128x64_tile` was in `c8249a2fd`), audit all downstream candidate generators to verify the freed degree of freedom is actually explored by the solver.

### Protocol Check 3 — Seam-Count Monotonicity & Epilogue-Algebra Symmetry Audit

*Prevents Case 3 (unfused `repr_convert` seams on `silu` and `allreduce_await`, phantom `_EPILOGUE_CAPABLE_OPS` entries).*

- **Rule:** For any standard transformer or MLP layer graph (`norm -> linear -> [allreduce] -> pointwise/act -> linear -> [allreduce]`), the lowered `SolvedTileGraph` MUST satisfy:
  1. **Zero redundant unfused `repr_convert` seams** on single-consumer edges whose producer is a row-producing op (`rms_norm`, `layer_norm`, `silu`, `swiglu`, `geglu`, `gelu`, `add`, `residual_add`, `allreduce_await`).
  2. **Zero `IFWHT64 -> DRAM -> FWHT64` basis round-trips** across consecutive ops (specifically `had8`/`had6_pk` `allreduce_await` $\to$ `HAD64_*` consumer).
  3. **Three-way symmetry across DP, scale-edge synthesis, and AIR lowering:** The set of ops in `_EPILOGUE_CAPABLE_OPS` (`graph_lowering_dp.py:382`), the set of ops emitting `__row_scale` edges (`graph_lowering_dp.py:2398`), and the set of lowerers emitting fused `[FWHT64] + per_row quant_i8 + SX` (`tile_air_lowering.py` + `metal_direct_ring.py`) MUST be identical — derived from **one** capability predicate rather than three independent `if op_kind == ...` checks.
  4. **Fail-closed epilogue verification:** Every SIMT lowerer (including `_lower_pointwise_kernel`) MUST call `_reject_unsupported_simt_epilogue(...)` so an unsupported `emit_fwht64` or `quant_i8` can never be silently dropped.

### Protocol Check 4 — Launch-Grid / Cost-Model Equivalence Audit

*Prevents Case 3's hidden `grid = (B, 1, 1)` `1/80`-CU serialization.*

- **Rule:** The launch grid `(gx, gy, gz)` dispatched in `metal_solved_exec.py` (and `sm120_backend.py`) MUST be computed from the exact same formula (or read directly from `KernelLaunchContract` / `ParetoTilePlan`) as `total_tgs` in `tile_monoid_ir.py:_evaluate_candidate_plan` and `graph_lowering_dp.py:estimate_seam_transition_us`.
- **Audit check:** Evaluate every kernel's `total_tgs / node.total_cus` at `B = 1, M = 1, N = 4096` on `M5_ULTRA_NODE` (`80` CUs). Any kernel with `total_tgs == 1` (`1.25%` CU utilization) while processing $\ge 1024$ independent elements along `N` or `K` is an automatic review rejection until split-column / split-K parallelism is wired.

### Protocol Check 5 — Coherent-Store Width Audit

*Prevents Case 4 (`_emit_pub_volatile_store` emitting scalar `i16` coherent volatile stores).*

- **Rule:** Every `system_coherent.volatile` store or load in `air_emitter.py`, `tile_air_lowering.py`, and `metal_direct_ring.py` must be audited by width.
- **Audit command / check:**
  ```bash
  grep -rn "system_coherent\.volatile\.\(i8\|i16\)" compiler/mesh_compiler/
  ```
  Every match MUST be either (a) inside a bounded remainder tail handling `< 4` elements (`N % 4 != 0` or `bytes % 8 != 0`), or (b) justified by an explicit non-contiguous scatter ABI. Any match inside a dense tile/row bulk loop is an automatic review rejection — require TG-SRAM staging + `i64` (`align 8`) coherent burst stores.

### Protocol Check 6 — Isolated-vs-E2E Multi-SKU Roofline Gap Accounting

*Prevents single-point and single-SKU test blindspots across all 4 cases.*

- **Rule:** Never validate a compiler change solely against a self-referential baseline on one SKU (e.g., comparing M5 Max `int4` against M5 Max `64×64` `int8`). Every lowering or solver change must be accounted against **external hardware spec roofs** across **two axes**:
  1. **Cross-SKU axis:** At minimum one **small-CU, small-RF ABI-v2** node (`M6 Mini`, `12` CUs, `128 KiB` RF, `142 GB/s`) AND one **large-CU ABI-v2** node (`M5 Ultra`, `80` CUs, `256 KiB` RF, `800 GB/s`), plus `RTX 5090` (`SM120`) for shared IR/DP changes.
  2. **Batch & Composition axis:** Report a 2×2 matrix for every affected op/graph:
     - **Isolated kernel TOPS / TF** at `M = 512, N = K = 4096` vs **hardware spec roof** (`% BF16 roof` and `% I8/FP4 roof`) — catches Cases 1 & 2 immediately because `64×64` BF16 sits at `45.9%` on M6 Mini and software `int4` sits at `57.1%` of I8 roof on M5 Ultra.
     - **End-to-end 4-layer TP=2 latency (µs/layer)** at **both** `B = 1` (latency/CU-utilization regime — catches Case 3's `1/80`-CU regression) and `B = 256 / 512` (bandwidth/publish regime — catches Case 4's `4×` coherent-store bottleneck).
     - **Explicit Gap Budget:** Account for `E2E_layer_us - sum(isolated_GEMM_us + theoretical_wire_us)`. Any unaccounted gap `> 10%` of layer time requires dumping the lowered `SolvedTileGraph` op list, launch grids, and emitted AIR IR to locate every materialized seam, scalar coherent store, or suboptimal tile before merge.
