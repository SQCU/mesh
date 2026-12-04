# Mesh Compiler PLT, Type-System, & Cross-Language ABI Consolidation — Scope of Work

**Document Status:** Active Scope of Work & Architectural Schema  
**Baseline Commit:** `bf01d284d` / `e21964485` (`main`)  
**Target Subsystems:** `compiler/mesh_compiler/`, `compiler/mesh_compiler/csrc/`, `rdma/`  
**Hardware Targets:** Apple Silicon (M5 Max / M5 Ultra, Metal 4 / AIR) & NVIDIA Blackwell (`sm_120`, RTX 5090, CUDA / PTX / SASS)

---

## 1. State of Affairs

Over Sweeps 1–9, the `mesh` compiler transitioned away from hand-splattered `A × B × C × D` specialized kernels toward a compositional, algebraic compilation stack verified on both Apple M5 Max and Blackwell RTX 5090 silicon:

- **Algebraic & Monoid IR Core (`algebra.py`, `placement_ir.py`, `tile_monoid_ir.py`, `parallel_call.py`):**
  - Unified commutative (`ALG_C0_COMM`: `ADD`, `MAX`, `MIN`), lifted commutative (`ALG_C1_LIFTED`: `ONLINE_SOFTMAX`, `WELFORD`, `ONLINE_LSE`, `GUMBEL_MAX`), and associative non-commutative (`ALG_C2_INTERVAL`: scalar/diagonal `AFFINE_SCAN`, dense/Compact-WY `MATRIX_SCAN`) monoids.
  - First-class `LayoutMorphism` (affine strides + $GF(2)^k$ XOR bank-swizzle + `compose`/`transpose`/`subtile`/`broadcast`/`emit_swizzle_expr`), `IndirectTileDomain` (`grouped_moe`, `paged_kv`, `ragged_ep`), `DualViewPayloadMorphism` (Gemma-4 shared-pool `K = RoPE(RMSNorm(U, w_k)), V = U`), and `pass_split_reduction_axis` (2-stage Split-K / Split-KV / Split-Vocab / Split-Seq).
  - Collective and monoid adjoint functors (`AllGather ↔ ReduceScatter`, `Broadcast ↔ AllReduce`, `AllToAll^T`, `P2P^T`, `C1_ONLINE_SOFTMAX → (C0_ADD dQ, ReduceScatter dK/dV)`, `C2` forward ↔ reverse-time scan, $H^T = H$, $R(\theta)^T = R(-\theta)$, $D^T = D$).
  - Wave-indexed buffer & crossing-slab liveness allocator (`wave_arena_ir.py`) and multi-tier `InterconnectFabric` / coflow / dependent-flow systolic schedulers lowered to multi-stream SM120 CUDA Graphs (`fx_cuda_sass.py`, `sm120_graph_exec.cu`).
- **Four Compilation-Level Codegen Engines:**
  - `codec_micro_ir.py`: lowers all 10 `CodecExpr` variants (`codec_algebra.py`) into Metal 4 MSL, SM120 CUDA, Apple AIR SSA, and SM120 PTX, composed horizontally inside AIR, NVRTC JIT, and VRegSASS.
  - `sm120_vreg_ir.py`: virtual-register SSA IR + alignment-aware linear-scan register allocator over `SasserProgram`, replacing manual physical register numbering across `sm120_kernels.py`, `sm120_glue_sass.py`, `sm120_block_split_sass.py`, and 11/13 `sm120_moe_sass.py` cubins (cutting 8–24 physical registers per kernel).
  - `tile_air_lowering.py`: lowers `TileMonoidProgram` (`sg8x8` matrix units, `CodecMicroIR`, `IndirectTileDomain`, `DualViewPayloadMorphism`, `SplitReductionPlan`, `C1`/`C2` monoids) directly to `air-validate`d Apple Silicon `.metallib`.
  - `sm120_tc_jit.py` + `sm120_jit_codegen.py`: single-kernel NVRTC JIT for BF16/FP8/Codec-staged/Multi-Stratum Tensor-Core GEMM, TC FlashAttention (fwd, bwd, paged, split-KV, dual-view), and `C1`/`C2`/ragged kernels.
- **Unified Tile Transport & Retired Legacy Wrappers:**
  - All 16 legacy `A × B × C` named IPC wrappers (including `sm120_cp_softmax_p2p_push_had6_pk`) are deleted from `sm120_ep_ipc.cu`, `sm120_ep_ipc.py`, `sm120_cp_softmax.py`, and `sm120_backend.py`, replaced by lockstep `tile_publish` / `tile_await_fold` + CUDA-Graph-capturable `nic_rail_{publish,await_fold}_graph_op` across CUDA and Metal 4 (`rdma/mesh-tile-transfer.{h,mm}`).
  - Canonical `rdma/mesh-fwht-traits.h` unifies FWHT64 across `mesh-phase.mm`, `mesh-tile-transfer.mm`, `mesh-kvcodec.h`, `mesh-simdt.h`, `mesh-simdt-bwd.h`, and `mesh-wcodec.h`.

### What Remains Fragile Today (Concrete Disk Evidence)

Despite strong silicon results, the repository has grown to **~194k LoC** across Python, CUDA, C++/ObjC++, and MSL, and **first-pass correctness still leans too heavily on post-hoc GPU integration runs** rather than static type/ABI/IR guarantees:

1. **Cross-Language ABI Definitions Are Copy-Pasted Across 8+ Files With No Single Source of Truth:**
   - `Sm120TilePublishDesc`, `Sm120TileAwaitFoldDesc`, and `Sm120NicRailGraphOpDesc` are **verbatim copy-pasted** between `compiler/mesh_compiler/csrc/sm120_ep_ipc.cu` (`L603–644`, `L2713–2730`) and `compiler/mesh_compiler/csrc/sm120_graph_exec.cu` (`L105–165`) — not even shared via a C header!
   - Those same layouts and enum values are hand-mirrored in `sm120_ep_ipc.py` (`ctypes.Structure`), `sm120_backend.py` (`_sm120_tile_monoid_id`, bit-packed `Sm120OpDesc.flags`), `fx_cuda_sass.py` (`pack_sm120_tile_*`), `rdma/mesh-tile-transfer.h` (`MgTileMonoidOp`, `MgTileFlags`, `MgTile*Desc`), `rdma/mesh-tile-transfer.mm`, and `metal_ep_rdma.py`.
   - Only `Sm120NicRailGraphOpDesc` currently has a `static_assert(sizeof(...) == 96)`; `Sm120TilePublishDesc`, `Sm120TileAwaitFoldDesc`, `Sm120OpDesc`, and `MgTile*Desc` have **zero compile-time size/offset assertions**.
2. **Real First-Pass Bugs Recently Triggered by Unchecked Contracts:**
   - **Enum & bitfield drift:** `sm120_backend.py` mapped `welford → 4` (actual `6`) and `online_lse → 2` (actual `7`), and packed `dir_bit` into bit 4 (`index_mode`) instead of bit 20 (`tile_flags`); `rdma/mesh-tile-transfer.h` had `FLAG_SPIN_WAIT` colliding with bit 2 (`FLAG_C2_LOCAL_LEFT`) until caught manually.
   - **Basis/monoid soundness drift:** `_HAD64_HOMOMORPHIC_MONOIDS` initially allowed `SKIP_FWHT` on `c2_affine_scan` unconditionally (unsound for per-channel diagonal gain $D_a$, since $H D_a H^T \neq D_a$).
   - **Stringly-typed IR & metadata crashes:** `bisim_rewrites.py` crashed on `dict(nd.payload)` with string payloads; `sm120_jit_codegen.py` crashed accessing `prog.meta` instead of `prog.metadata`; `monoid_kind` accepts loose string aliases (`"c0_add"`, `"sum"`, `"add"`) across modules.
   - **Untyped kernel launch contracts:** Launching `sass_dual_norm_post_ffn_bf16` with `smem=0` instead of `dual_p2p_smem_bytes(H)` produced an opaque `cudaErrorIllegalAddress` on RTX 5090 instead of failing statically before launch.
   - **Opt-in verifiers:** `verify_linear_collective_tokens`, `verify_fabric_tile_schedule`, `placement_ir.type_check_graph`, and `wave_arena_ir.verify_wave_slab_safety` exist, but are **not mandatory gates** in codegen entrypoints.
3. **Codegen & Runtime Consolidation Debt:**
   - `sm120_tc_jit.py` (6,437 LoC) + `sm120_jit_codegen.py` (4,145 LoC) duplicate NVRTC drivers (`Sm120TcJitCache` vs `Sm120JitCache`), CUDA preludes, swizzle emitters, epilogues, and 4× GEMM / 4× FA skeletons.
   - `tile_air_lowering.py` (7,566 LoC) + `air_emitter.py` (9,099 LoC) maintain parallel AIR emitters with duplicated SSA prologues and reduction skeletons.
   - `sm120_monoid_common.cuh` is included only by `sm120_contract_ops.cu`, while `sm120_ep_ipc.cu` and `sm120_fa4_ops.cu` duplicate warp/LSE/softmax/Welford helpers and `sm120_fa4_ops.cu` retains AOT C++ template Cartesian products.
   - `rdma/mesh-graph.mm` (`L344`, `L3367`) retains the last 2 copy-pasted 6-stage `FWHT64` butterflies outside `rdma/mesh-fwht-traits.h`, and `sm120_moe_sass.py` retains the last 2 hand-numbered physical-register cubins (`grouped_fc1` 104 regs, `grouped_fc2` 96 regs).

---

## 2. Problem Statement

> **Every first-pass failure we encountered across Sweeps 1–9 was a violation of a static invariant that our compiler already knew mathematically, but did not encode in a checked schema or type judgment.**

Specifically, six structural gaps degrade first-pass reliability:

| # | Gap | Failure Mode Observed | Cost When Caught Late |
|---|---|---|---|
| **P0** | **Duplicated Cross-Language ABI** | Silent enum drift (`welford: 4 vs 6`), bitfield collisions (`bit 2`, `bit 4 vs bit 20`), copy-pasted C structs across `.cu`/`.h`/`.py` | Silent wrong numerics, corrupted GPU pointers, multi-hour remote debugging |
| **P1** | **Unchecked Phantom Basis & Gauge Frames** | Applying `SKIP_FWHT` to non-homomorphic `C2_DIAG` / `C0_MAX`, missing $D^{-1}$ or $H^T$ coercion across boundaries | Silently wrong attention/scan outputs that look finite |
| **P2** | **Stringly-Typed IR & Loose Metadata Bags** | `dict(nd.payload)` crashes, `prog.meta` vs `prog.metadata`, inconsistent string aliases, constructor signature drift | Integration-time `AttributeError` / `TypeError` |
| **P3** | **Untyped Kernel Launch Contracts & Unverified SASS** | Wrong `smem_bytes` (`cudaErrorIllegalAddress`), unaligned `LDG.E.128`, unbalanced `BSSY`/`BSYNC`, stale scoreboard reads | Opaque GPU trap / warp hang on RTX 5090 |
| **P4** | **Opt-In Linear-Typestate & Wave-Slab Verifiers** | Premature crossing-slab reuse races (`61e4f3260`), unmatched publish/await tokens, missing `STREAM_JOIN` | Heisenbugs under multi-wave overlap |
| **P5** | **No Executable Local IR Oracle + Duplicated Codegen** | Bit-packing/indexing/rewrite bugs discovered only after `nvcc`/`air-as`/SSH; bug fixes applied to one of two parallel JIT/AIR stacks | High iteration latency and cross-backend divergence |

---

## 3. Target Schema & Type-System Architecture

### 3.1 Single-Source-of-Truth Cross-Language ABI Schema (`abi_schema.py` → Generated Headers)

**Design Principle:** *A shared enum, bitfield, or FFI POD struct is declared in exactly ONE canonical Python schema (`compiler/mesh_compiler/abi_schema.py`). Every C/CUDA/ObjC++/Metal header and every Python `ctypes.Structure` / flag packer is either generated from it or verified byte-for-byte against it before build/test.*

#### Canonical Shared Enums (Lockstep Across SM120 CUDA, Metal 4, and Python)

| Enum | Values | Invariants |
|---|---|---|
| `TileWireCodec` (`u4`, `0..15`) | `0=RAW_U8`, `1=BF16`, `2=HAD8`, `3=HAD6_PK` | Must fit in 4-bit `Sm120OpDesc.flags[3:0]` |
| `TileIndexMode` (`u4`, `0..15`) | `0=DIRECT`, `1=GATHER`, `2=SCATTER` | Must fit in 4-bit `Sm120OpDesc.flags[7:4]` |
| `TileMonoidOp` (`u4`, `0..15`) | `0=OVERWRITE`, `1=C0_ADD`, `2=C1_ONLINE_SOFTMAX`, `3=C2_AFFINE_SCAN`, `4=C0_MAX`, `5=C0_MIN`, `6=C1_WELFORD`, `7=C1_ONLINE_LSE` | Must fit in 4-bit `Sm120OpDesc.flags[11:8]`; `4,5` non-linear (forbid `SKIP_FWHT`) |
| `TileFlags` (`u32` bitmask) | `bit 0 = LSE_BASE_E`, `bit 1 = SKIP_FWHT`, `bit 2 = C2_LOCAL_LEFT`, `bit 3 = C2_DIAG_GAIN`, `bit 4 = AUX_WELFORD3`, `bit 16 = SPIN_WAIT` | Bits `0..3` are wire/fold semantic flags mirrored in `Sm120OpDesc.flags`; bits `>= 16` are backend-internal and MUST NOT collide with bits `0..15` |
| `Sm120GraphOpKind` (`i32`) | `1..24` existing, `25=NIC_PUBLISH`, `26=NIC_AWAIT_FOLD` | Contiguous range verified against `is_valid_graph_op_kind()` |

#### Canonical `Sm120OpDesc.flags` Bitfield Schemas (Non-Overlap Proven by Construction)

- **`SM120_GRAPH_OP_TILE_PUBLISH` / `SM120_GRAPH_OP_NIC_PUBLISH`:**
  - `[3:0]`   `wire_codec` (`TileWireCodec`)
  - `[7:4]`   `index_mode` (`TileIndexMode`)
  - `[15:8]`  `vc_id` (`uint8`)
  - `[19:16]` `tile_flags` (`TileFlags & 0xF`: `LSE_BASE_E`, `SKIP_FWHT`, `C2_LOCAL_LEFT`, `C2_DIAG_GAIN`)
  - `[26:20]` `aux_lane_meta` / reserved (`rail_idx` / lane select)
  - `[27]`    `auto_join_lane` (`bool`)
  - `[31:28]` `tile_stream_lane` (`0..7`)
- **`SM120_GRAPH_OP_TILE_AWAIT_FOLD` / `SM120_GRAPH_OP_NIC_AWAIT_FOLD`:**
  - `[3:0]`   `wire_codec` (`TileWireCodec`)
  - `[7:4]`   `index_mode` (`TileIndexMode`)
  - `[11:8]`  `monoid_op` (`TileMonoidOp`)
  - `[19:12]` `vc_id` (`uint8`)
  - `[23:20]` `tile_flags` (`TileFlags & 0xF`)
  - `[26:24]` reserved
  - `[27]`    `auto_join_lane` (`bool`)
  - `[31:28]` `tile_stream_lane` (`0..7`)

#### Canonical Shared C/CUDA/Metal Headers Generated From `abi_schema.py`

1. **`compiler/mesh_compiler/csrc/sm120_tile_abi.h`** *(generated; `#include`d by BOTH `sm120_ep_ipc.cu` and `sm120_graph_exec.cu`)*:
   - Single definition of `Sm120TileWireCodec`, `Sm120TileIndexMode`, `Sm120TileMonoidOp`, `Sm120TileFlags`, `Sm120TilePublishDesc`, `Sm120TileAwaitFoldDesc`, `Sm120NicRailGraphOpDesc`, `Sm120GraphOpKind`, and `Sm120OpDesc` bitfield unpackers (`sm120_unpack_tile_pub_flags`, `sm120_unpack_tile_fold_flags`).
   - Emits `static_assert(sizeof(...) == ...)` and `static_assert(offsetof(..., field) == ...)` for **every** POD struct and **every** pointer/int64/int32 field!
2. **`rdma/mesh-tile-abi-check.h`** *(generated assertions `#include`d by `rdma/mesh-tile-transfer.h` / `.mm`)*:
   - Static-asserts lockstep enum parity (`MG_TILE_MONOID_* == SM120_TILE_MONOID_*`, `MG_TILE_FLAG_* == SM120_TILE_FLAG_*`) and exact `sizeof`/`offsetof` for `MgTilePublishDesc` and `MgTileAwaitFoldDesc`.
3. **Python Typed Packers & `verify_cross_language_abi()`:**
   - Generated/derived `ctypes.Structure` classes in `abi_schema.py` verified to match C `sizeof`/`offsetof` under LP64 (`x86_64` Linux & `arm64` macOS).
   - `verify_cross_language_abi()` parses the headers + `.cu`/`.h` sources and asserts **zero drift** in `<100 ms`.

---

### 3.2 Phantom Basis & Gauge Type System (`basis_gauge_types.py`)

Every IR tensor value carries a static algebraic frame:

```text
Frame := (Basis, Gauge)
  Basis := Identity | FWHT64(walsh_row: int) | RoPE(theta_id: str, sign: +1 | -1)
  Gauge := Unit | Diag(scale_id: str, positive: bool) | DiagInv(scale_id: str, positive: bool)
```

**Checked Typing Rules (Enforced Statically at IR Construction & Rewrite Verification):**

| Operation | Input Frame Requirement | Output Frame | Soundness Invariant Enforced |
|---|---|---|---|
| `Add(x, y)` / `C0_ADD(x, y)` | `x.frame == y.frame` | `x.frame` | Linearity in shared basis & gauge |
| `C1_ONLINE_SOFTMAX(x)` / `C1_ONLINE_LSE` / `C1_WELFORD` | `x.basis ∈ {Identity, FWHT64}` ∧ `x.gauge == Unit` | `x.frame` | Scalar per-row weights commute with $H$ |
| `C2_AFFINE_SCAN(a, b, gain=scalar)` | `b.basis ∈ {Identity, FWHT64}` | `b.frame` | Scalar per-64-block gain commutes with $H$ |
| `C2_AFFINE_SCAN(a, b, gain=diag)` | **`b.basis == Identity`** (FWHT64 **REJECTED**) ∧ any `b.gauge` | `b.frame` | $H D_a H^T \neq D_a$; $D (a \odot b) = a \odot (D b)$ |
| `C2_MATRIX_SCAN(A, B)` | **`B.basis == Identity` ∧ `B.gauge == Unit`** | `(Identity, Unit)` | General $A$ commutes with neither $H$ nor $D$ |
| `C0_MAX` / `C0_MIN` | **`x.basis == Identity`** ∧ (`x.gauge == Unit` ∨ `x.gauge.positive`) | `x.frame` | Elementwise order destroyed by $H$, preserved by $D > 0$ |
| `RMSNorm(x)` / `L2Norm(x)` | `x.gauge == Unit` ∧ `x.basis ∈ {Identity, FWHT64, RoPE}` | `x.frame` | $\|Hx\|_2 = \|R(\theta)x\|_2 = \|x\|_2$ |
| `Dot(q, k)` | `q.basis == k.basis` ∧ `q.gauge == invert(k.gauge)` | `(Identity, Unit)` | $H^T H = I$, $R(\theta_q)^T R(\theta_k) = R(\theta_k-\theta_q)$, $(QD)(D^{-1}K)^T = QK^T$ |
| `Linear(W, x)` | `W.in_basis == x.basis` ∧ `W.in_gauge == invert(x.gauge)` | `(W.out_basis, W.out_gauge)` | Forces explicit weight absorption ($W H^T$, $W D$) or basis cast |
| `Adjoint(Frame)` | `FWHT64 → FWHT64`, `RoPE(+1) ↔ RoPE(-1)`, `Diag ↔ Diag` | Dual frame | $H^T = H$, $R(\theta)^T = R(-\theta)$, $D^T = D$ |

---

### 3.3 Closed Sum Types & Scoped Static Typechecking

- Replace stringly-typed discriminants with closed `Enum`s and frozen tagged dataclasses (`MonoidKind`, `ScanGainMode`, `ScanDirection`, `IndirectMode`, `ENodePayload` union) with `typing.assert_never(...)` in every lowerer.
- Standardize IR node field contracts (single `.metadata: Mapping[str, Any]` typed via `TypedDict` schemas, zero `.meta` drift) and gate the typed IR core with a fast scoped `pyright` / `mypy` config (`compiler/pyproject.toml` or `compiler/pyrightconfig.json`).

---

### 3.4 `KernelLaunchContract` + Static `VRegProgram` & Scoreboard Verifier (`vreg_verifier.py`)

- **Typed `KernelLaunchContract`** attached to every `AssembledCubin`, NVRTC kernel, and AIR kernel:
  - `required_block_dim: tuple[int, int, int]`
  - `smem_bytes_fn: Callable[[Mapping[str, int]], int]` (e.g., `dual_p2p_smem_bytes(h_dim)` — prevents `smem=0` illegal-address launches)
  - `min_ptr_align_bytes: int` (e.g., `16` for `LDG.E.128` / `cp.async.16B`)
  - `divisibility_constraints: tuple[tuple[str, int], ...]` (e.g., `("K", 64)`)
  - Checked automatically by launch wrappers in debug/test mode before `cuLaunchKernel` or `dispatchThreadgroups`.
- **Static `verify_vreg_program(prog)` & `verify_sasser_hazards(sasser_prog)`** (mandatory before `assemble()`):
  1. **CFG Dominance:** every `VReg` / `VPred` read is dominated by a definition on all paths from entry.
  2. **Alignment Invariants:** every 64-bit address uses a 2-reg even-aligned `VRegBundle`; every 128-bit load/store uses a 4-reg aligned `VRegBundle`.
  3. **Structured Control-Flow Balance:** every `BSSY` pairs cleanly with a reconvergence `BSYNC` (preventing tail-loop warp deadlock).
  4. **SASS Barrier / Scoreboard Hazard Check:** every consumer of an async-latency instruction (`LDG`, `LDS`, `MUFU`, `SHFL`, `ATOM`) waits on the producer's scoreboard barrier (`DEPBAR` / `SB0..SB5`) before reading the register.

---

### 3.5 Mandatory Non-Bypassable Linear-Typestate & Wave-Slab Gates

Promote existing verifiers from opt-in test helpers to **mandatory assertions inside every lowering boundary**:
- `placement_ir.type_check_graph` inside `graph_solver` & `cluster_solver`,
- `verify_linear_collective_tokens` + `verify_fabric_tile_schedule` inside `pass_schedule_fabric_tile_transfers`,
- `wave_arena_ir.verify_wave_slab_safety` inside `lower_flow_schedule_to_sm120_graph_ops`,
- `basis_gauge_types.type_check_program` inside `tile_air_lowering`, `sm120_tc_jit`, `sm120_jit_codegen`, and `sm120_vreg_ir`.

---

### 3.6 Executable Reference Interpreters & `<3 s` Law Oracle (`ir_oracle.py`)

A single local command (`python -m mesh_compiler.ir_oracle`, zero GPU required, `<3 s` runtime) that executes:
1. **`verify_cross_language_abi()`** — validates all enums, bitfields, and C/Python struct sizes & offsets.
2. **Executable IR Interpreters** (`eval_codec_micro_ir`, `eval_tile_monoid_ir`, `eval_vreg_program`) on tiny deterministic shapes (`4×64`) comparing IR semantics directly against FP64 math before any `nvcc` / `air-as` / SSH call.
3. **E-Graph Rewrite Soundness Fuzz Oracle:** instantiates every rewrite rule `lhs == rhs` in `bisim_rewrites.py` on small random tensors and checks numerical equivalence (and verifies forbidden rules like `FWHT64 + C2_DIAG` are rejected!).
4. **Adjoint Law Oracle:** checks every `@register_vjp` rule and every `adjoint_*` functor against $\langle \mathcal{F}(x), y \rangle = \langle x, \mathcal{F}^*(y) \rangle$, involution $\mathcal{F}^{**} = \mathcal{F}$, and finite-difference Jacobians.
5. **`LayoutMorphism` Bijectivity & Conflict Oracle:** verifies every emitted SRAM `LayoutMorphism` is injective on its tile domain and achieves `bank_conflict_degree == 1`.

---

## 4. Action Statement (Phased Execution Plan)

We will execute this work in **five strictly scoped phases**, prioritizing Cross-Language ABI Consolidation first because it eliminates the highest-severity silent corruption risk across both CUDA and Metal:

### Phase 0 — Cross-Language ABI Consolidation (Priority 0)
- **Deliverables:**
  1. Create `compiler/mesh_compiler/abi_schema.py` defining all shared enums, `Sm120OpDesc.flags` bitfield schemas (with non-overlap proofs and typed `pack_*`/`unpack_*`), and POD descriptor layouts.
  2. Generate `compiler/mesh_compiler/csrc/sm120_tile_abi.h` (with full `static_assert` on `sizeof` and every `offsetof`) and replace the duplicated struct/enum definitions in both `sm120_ep_ipc.cu` and `sm120_graph_exec.cu` with `#include "sm120_tile_abi.h"`.
  3. Generate `rdma/mesh-tile-abi-check.h` and `#include` it from `rdma/mesh-tile-transfer.h` to assert lockstep SM120 ↔ Metal 4 enum and struct layout parity.
  4. Replace raw bit-shift packing and hand-mirrored `ctypes.Structure` definitions in `sm120_ep_ipc.py`, `sm120_backend.py`, `fx_cuda_sass.py`, and `metal_ep_rdma.py` with `abi_schema.py` imports.
- **Exit Criteria:** `verify_cross_language_abi()` passes in `<100 ms`; both `libsm120_ep_ipc.so` + `libsm120_graph_exec.so` (`ws-2` `nvcc -arch=sm_120 -Wall`) and `libmesh-tile-transfer.dylib` (Apple M5 Max `clang++ -Wall -Wextra -Werror`) compile with 0 errors and all `_Static_assert`s passing.

### Phase 1 — Phantom Basis × Gauge Type Checker & Closed Sum Types
- **Deliverables:**
  1. Create `compiler/mesh_compiler/basis_gauge_types.py` implementing the `Tensor[Shape, DType, Basis, Gauge]` judgment rules from §3.2 and wire it as a mandatory check in `pass_cancel_ortho_basis_transfers`, `pass_optimize_hadamard_islands`, `pass_absorb_diagonal_gauge`, and codegen entrypoints.
  2. Introduce closed `Enum`s and typed `ENodePayload` / metadata schemas across `tile_monoid_ir.py`, `bisim_rewrites.py`, and `sm120_jit_codegen.py` with `assert_never` exhaustiveness.
  3. Add a scoped static type-check config covering the typed IR core and eliminate all static type errors in that slice.
- **Exit Criteria:** Ill-typed graphs (`FWHT64 + C2_DIAG`, `FWHT64 + C0_MAX`, mismatched `Linear` basis/gauge) raise `BasisGaugeTypeError` statically; scoped typechecker passes with 0 errors.

### Phase 2 — `KernelLaunchContract`, Static `VRegProgram` / Scoreboard Verifier, & Mandatory Gates
- **Deliverables:**
  1. Create `compiler/mesh_compiler/vreg_verifier.py` (`verify_vreg_program` for CFG dominance, bundle alignment, `BSSY`/`BSYNC` balance; `verify_sasser_hazards` for scoreboard/barrier hazards) and wire it into `VRegProgram.assemble()`.
  2. Attach typed `KernelLaunchContract` to `AssembledCubin`, `Sm120JitKernelSource`, and `TileAirLoweringReport`, validated prior to kernel launch.
  3. Make `verify_wave_slab_safety`, `verify_linear_collective_tokens`, and `type_check_graph` mandatory non-bypassable checks at lowering boundaries.
- **Exit Criteria:** All existing VRegSASS cubins (`sm120_kernels`, `sm120_glue_sass`, `sm120_block_split_sass`, `sm120_moe_sass`) pass `verify_vreg_program` + `verify_sasser_hazards` cleanly; intentionally injected unaligned bundle / missing barrier / `smem=0` / 2-wave slab reuse bugs fail statically before GPU upload.

### Phase 3 — Executable IR Interpreters & Equational Law Oracle (`ir_oracle.py`)
- **Deliverables:**
  1. Create `compiler/mesh_compiler/ir_oracle.py` implementing `eval_codec_micro_ir`, `eval_tile_monoid_ir`, E-graph rewrite soundness fuzzing, VJP/adjoint inner-product & involution verification, and `LayoutMorphism` bijectivity/bank-conflict verification.
  2. Expose `python -m mesh_compiler.ir_oracle` as a single `<3 s` pre-silicon verification command runnable before any remote build or commit.
- **Exit Criteria:** `python -m mesh_compiler.ir_oracle` executes cleanly under `EagerPyTorchGuardMode` with 0 `numpy` imports in compiler modules, verifying 100% of ABI tables, `CodecExpr` lowerings, E-graph rules, VJP rules, and `LayoutMorphism` swizzles.

### Phase 4 — Compiler Consolidation & Net-LoC Reduction (Sweep 10)
- **Deliverables:**
  1. Extract shared `sm120_nvrtc_runtime.py` and consolidate `sm120_tc_jit.py` (4 TC-GEMM → 1 composable builder, 4 TC-FA → 1 composable builder) + `sm120_jit_codegen.py` (`~2,500–3,500` LoC cut).
  2. Factor `tile_air_lowering.py` onto shared AIR SSA block builders and add clean delegation bridge from `air_emitter.py` (`~2,000+` LoC cut).
  3. Share `sm120_monoid_common.cuh` across `sm120_ep_ipc.cu` & `sm120_fa4_ops.cu` and collapse `sm120_fa4_ops.cu`'s AOT template fan-out.
  4. Migrate the last 2 raw-register grouped MoE SASS cubins (`sm120_moe_sass.py`) onto `VRegProgram` (achieving 100% virtual-register SASS across the repo), unify `rdma/mesh-graph.mm`'s last 2 `FWHT64` copies onto `rdma/mesh-fwht-traits.h`, and split `fabric_flow_ir.py` cleanly out of `tile_monoid_ir.py` (with 100% re-exports).
- **Exit Criteria:** Dual-silicon parity preserved on both Apple M5 Max and `ws-2` RTX 5090, `python -m mesh_compiler.ir_oracle` passes 100%, and net repository LoC drops substantially with zero broken public imports or ABIs.
