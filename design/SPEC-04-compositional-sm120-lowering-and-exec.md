# SPEC-04: Branchless Compositional SM120 Lowering & CUDA Graph Execution

Date: 2026-12-05
Status: Active — Demolition & Combinatorial Collapse (Target: `~4,500 LoC` total for SM120 Transducer + Executor)

## 1. Fundamental Law: One SM120 Transducer, One CUDA Graph Executor, Zero Vertical Silos

Today SM120 spans **~37,000 LoC across 15+ files** (`fx_cuda_sass.py`, `sm120_runtime.py`, `sm120_backend.py`, `sm120_tc_jit.py`, `sm120_jit_codegen.py`, `sm120_vreg_ir.py`, `sm120_moe_sass.py`, `sm120_glue_sass.py`, `sm120_block_split_sass.py`, `sm120_keqv_attn_sass.py`, `sm120_lm_head_sass.py`, `sm120_cp_softmax.py`, `sm120_ep_ipc.py`, `sm120_kernels.py`, `sm120_nvrtc_runtime.py`, `vreg_verifier.py`) because every op family (MoE, LM-Head, K-equiv Attention, BlockSplit, CP-Softmax, Glue, EP-IPC) was built as a separate standalone compiler + runtime stack.

All SM120 compilation and execution collapses into **4 clean, orthogonal modules**:
1. **Parametric Tensor-Core & SIMT PTX/CUDA Transducer (`sm120_tc_jit.py` + `sm120_jit_codegen.py`):** Composes `CodecMicroIR` decode/encode fragments with ONE parametric `C1` MMA/TMA contraction template (`trans_a`, `trans_b`, split-K, tail-scale, epilogue), ONE parametric `C2` online-softmax/scan template, and ONE parametric `C0` pointwise/reduction template.
2. **Unified VReg-SASS Assembler & Verifier (`sm120_vreg_ir.py` + `vreg_verifier.py`):** Single linear-scan register allocator + SASS emitter + formal verifier — absorbing only the irreducible SASS micro-instructions from the deleted vertical `*_sass.py` silos.
3. **Single CUDA Driver / NVRTC FFI + `ArtifactCache` Facade (`sm120_nvrtc_runtime.py`):** Sole owner of `libcudart`, `libcuda`, `libnvrtc`, cubin compilation, and L1/L2 `ArtifactCache`.
4. **Pure Branchless CUDA Graph Executor (`sm120_backend.py`):** Executes `SolvedTileGraph` kernel handles, static page-table pointers, `IndirectGridSpec` device buffers, `SyncEdge` events, and `TransferEdge` CUDA-IPC descriptors (`sm120_ep_ipc.py` collapsed into `<600 LoC` IPC transport primitive) — **zero `_AOT_OP_HANDLERS` combinatorial switches, zero `sm120_runtime.py` parallel executor, zero `fx_cuda_sass.py` parallel FX compiler!**

## 2. Redactions (Code Deleted Outright — No Compatibility Shims)

| File | Current LoC | Action | Target LoC |
|---|---:|---|---:|
| `compiler/mesh_compiler/fx_cuda_sass.py` | 1,942 | **DELETE** (duplicate FX lifter & pre-fusion stack) | 0 |
| `compiler/mesh_compiler/sm120_runtime.py` | 4,036 | **DELETE** (duplicate execution runtime & spin-poll wrappers; irreducible helpers live in `sm120_nvrtc_runtime.py` / `sm120_backend.py`) | 0 |
| `compiler/mesh_compiler/sm120_glue_sass.py` | 1,163 | **DELETE** (vertical SASS silo; pointwise/glue lowers via `TileMonoidIR` C0) | 0 |
| `compiler/mesh_compiler/sm120_block_split_sass.py` | 791 | **DELETE** (vertical SASS silo; BlockSplit lowers via `TileMonoidIR` C1) | 0 |
| `compiler/mesh_compiler/sm120_keqv_attn_sass.py` | 656 | **DELETE** (vertical SASS silo; attention lowers via `TileMonoidIR` C2) | 0 |
| `compiler/mesh_compiler/sm120_lm_head_sass.py` | ~650 | **DELETE** (vertical SASS silo; LM-head lowers via `TileMonoidIR` C1+C0) | 0 |
| `compiler/mesh_compiler/sm120_cp_softmax.py` | 889 | **DELETE** (vertical silo; CP-softmax is `C2` scan + `TransferEdge`) | 0 |
| `compiler/mesh_compiler/sm120_kernels.py` | ~700 | **DELETE** (legacy AOT wrapper catalog) | 0 |
| `compiler/mesh_compiler/sm120_moe_sass.py` | 3,014 | **COLLAPSE** — pure ragged MoE grouped-contraction fragment lowering via `IndirectGridSpec` | `~600` |
| `compiler/mesh_compiler/sm120_ep_ipc.py` | 4,026 | **COLLAPSE** — pure CUDA-IPC / NVLink `TransferEdge` transport client (`abi_schema` structs only) | `~600` |
| `compiler/mesh_compiler/sm120_tc_jit.py` | 4,059 | **COLLAPSE** — single parametric MMA/TMA `C1` transducer composing `CodecMicroIR` | `~1,100` |
| `compiler/mesh_compiler/sm120_jit_codegen.py` | 3,392 | **COLLAPSE** — single parametric `C0`/`C2` PTX/CUDA transducer composing `CodecMicroIR` | `~900` |
| `compiler/mesh_compiler/sm120_vreg_ir.py` + `vreg_verifier.py` | ~4,800 | **COLLAPSE** — pure VReg IR, linear-scan RA, SASS encoding, and verifier | `~1,400` |
| `compiler/mesh_compiler/sm120_backend.py` | 3,963 | **COLLAPSE** — pure branchless `CompiledSM120MeshGraph` CUDA Graph executor (zero `_AOT_OP_HANDLERS` combinatorial switches) | `~1,000` |
| `compiler/mesh_compiler/sm120_nvrtc_runtime.py` | 1,623 | **COLLAPSE** — lean CUDA driver + NVRTC + `ArtifactCache` facade | `~650` |

## 3. Invariants After Collapse

- **1** SM120 lowering path (`SolvedTileGraph → solver_dispatch → {sm120_tc_jit, sm120_jit_codegen, sm120_vreg_ir}`) and **1** executor (`CompiledSM120MeshGraph`).
- **0** vertical per-op-family SASS silos, **0** eager PyTorch fallbacks, **0** hardcoded SM counts (`170`/`340`).
- Net LoC reduction across SM120: **`~37,000 LoC → ~6,250 LoC`** (`-30,000+ LoC`).
