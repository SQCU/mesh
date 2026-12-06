# SPEC-01: Factored Algebraic IR & Non-Combinatorial Parsing/Lifting

Date: 2026-12-05
Status: Active — Demolition & Combinatorial Collapse (Target: `~2,500 LoC` total for Core IR + ABI + Parsing)

## 1. Fundamental Law: Zero Combinatorial Inlining in Parsing or IR

A compiler over `Op × InCodec × OutCodec × Basis × Gauge × Layout × Placement × Collective` **cannot** enumerate product combinations as inline opcodes, inline codec variants, or `if/elif` lifter branches.

Every IR node MUST be a flat factored product:
$$\text{Node} = \bigl(\text{AlgebraicOp},\; \text{InEdges}[(B_i, G_i, C_i, L_i, P_i)],\; \text{OutEdges}[(B_o, G_o, C_o, L_o, P_o)],\; \text{TransferSpec?}\bigr)$$
where:
- `AlgebraicOp` is a small closed algebra (`C0` pointwise/order, `C1` commutative fold/contraction, `C2` associative affine/matrix/online-softmax scan, `IndexMap` structural gather/transpose/concat, `Transfer` collective/DMA) — **never** fused variants like `linear_had6_i8_silu_publish`.
- `CodecExpr` (`codec_algebra.py`) + packed 32-bit `CodecDescriptor` (`abi_schema.py`) is the **sole** codec representation — zero `StorageCodec` enum cross-products.
- `BasisType` (`Identity`, `Fwht64`, `Rope`) and `GaugeType` (`Unit`, `Diag`, `DiagInv`) live strictly in `basis_gauge_types.py`.
- `fx_lower.py` is a single table-driven parser projecting PyTorch FX / ATen / `einsum` nodes directly into factored `MeshIRGraph` nodes — zero op×dtype×codec inline dispatch trees.

## 2. Redactions (Code Deleted Outright — No Compatibility Shims)

| File | Current LoC | Action | Target LoC |
|---|---:|---|---:|
| `compiler/mesh_compiler/tile_algebra.py` | 334 | **DELETE** (layout geometry lives in `abi_schema.py` + `tile_monoid_ir.py`) | 0 |
| `compiler/mesh_compiler/codec.py` | 313 | **DELETE** (legacy `StorageCodec` facade; `CodecExpr` + `CodecDescriptor` u32 only) | 0 |
| `compiler/mesh_compiler/fx_einsum_desugar.py` | 290 | **DELETE** (already folded into `fx_lower.py`) | 0 |
| `compiler/mesh_compiler/codec_registry.py` | ~850 | **DELETE / FOLD** minimal codec-id table (`~80 LoC`) into `codec_algebra.py` | 0 |
| `compiler/mesh_compiler/numerics_ir.py` | 7,663 | **COLLAPSE** — delete all inline combinatorial op/codec/fusion/legacy C-emission tables; retain ONLY flat `IRValue`, `IRNode`, `MeshIRGraph`, and `abi_schema` op-id bindings | `~1,200` |
| `compiler/mesh_compiler/fx_lower.py` | ~1,350 | **COLLAPSE** into pure table-driven ATen/einsum → factored `MeshIRGraph` parser | `~650` |
| `compiler/mesh_compiler/codec_algebra.py` + `algebra.py` + `magnitude_ir.py` + `basis_gauge_types.py` | ~5,500 | **COLLAPSE** duplicated container/dtype helpers, legacy `StorageCodec` bridges, and redundant combinators | `~2,000` |

## 3. Target Interface Contract

1. **Zero `StorageCodec` enum variants** anywhere in core IR or parsers; every edge carries `CodecExpr` (and lowers to `u32` `CodecDescriptor` via `abi_schema.py`).
2. **Zero fused `MG_OP_*` variants** created by `fx_lower.py` — fusion is purely an algebraic/DP decision downstream, never a parser combinatorial explosion.
3. **One canonical `MeshIRGraph`** accepted by both `tile_graph_ad.py` (Scope 2) and `graph_lowering_dp.py` (Scope 2), with zero `numerics_ir`-private rewrite passes duplicating `bisim_rewrites.py`.
4. **Pure stdlib / zero `torch` compute / zero `numpy` / zero `/tmp`** across all core IR modules.

## 4. Invariants After Collapse

- No file in Scope 1 contains `if op == ... and codec == ...` product-space branches.
- All deleted modules (`tile_algebra.py`, `codec.py`, `fx_einsum_desugar.py`, `codec_registry.py`) have zero remaining definitions; downstream scopes update directly to `codec_algebra` / `abi_schema` / `fx_lower`.
