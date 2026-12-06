# SPEC-02: LP / DP / Convex Solvers & Table-Driven Algebraic AD

Date: 2026-12-05
Status: Active — Demolition & Combinatorial Collapse (Target: `~3,500 LoC` total for Solvers + AD + Packing)

## 1. Fundamental Law: Mathematical Formulations Over Imperative Branch Trees

Optimization, allocation, placement, codec rate-distortion, and reverse-mode differentiation MUST be expressed as compact mathematical programs and algebraic functors—never imperative special-case trees:

1. **Joint Seam-DP + Lagrangian Dual RD/Placement LP:**
   - Given factored edge state space $\mathcal{R} = \mathcal{B} \times \mathcal{C} \times \mathcal{P}$ (basis × codec × placement) and node cost $c_v(r_{\text{in}}, r_{\text{out}}) + \lambda^\top d_v(r)$:
     - Edge compatibility & seam conversion cost is a pure bilinear lookup over $(r_u, r_v)$.
     - Rate-distortion codec allocation solves the Lagrangian fixed point over `(shadow_price, kl_budget, link_bw)` in <150 LoC (replacing 2,500+ LoC of imperative loops in `codec_optimizer.py` and `cluster_solver.py`).
     - Shape-family compilation evaluates the exact same DP parametrically over piecewise `(M, S)` polytope buckets (`shape_family.py` <300 LoC).
2. **Interval-Graph / LP Unified Page-Table & Ring Ping-Pong Allocator (`wave_arena_ir.py`):**
   - One solver computes non-overlapping byte intervals over `(BufferLifetime, PersistentStatePort, RingSlot, KvBudget)` subject to `total_bytes <= vram_budget` — eliminating `vram_capacity.py` and `page_table_solver.py` outright.
3. **Pure Algebraic Reverse-Mode AD Functor (`tile_graph_ad.py`):**
   - Reverse-mode AD over factored IR is **structural, not combinatorial**:
     - `C1` linear/contraction adjoint = same contraction with swapped/transposed `LayoutMorphism` (`trans_a`/`trans_b`).
     - `OrthoWrap(B)` adjoint = `OrthoWrap(B^{-1})`; `DiagonalGauge(g)` adjoint = `DiagonalGauge(g)`.
     - `C2` associative scan adjoint = reversed scan with transposed transition operator.
     - `TransferEdge` adjoint = dual collective (`AllReduce <-> AllReduce`, `AllGather <-> ReduceScatter`, `AllToAll <-> AllToAll^T`).
     - `C0` pointwise adjoint = table lookup over primitive derivative ops.
   - Zero `adjoint_tape.py` FX tape, zero hand-authored backward models.
4. **Factored Weight Packing (`codec_optimizer.py` + `ortho_weight_absorb.py`):**
   - One mechanical 150-LoC packer driven purely by `(SolvedTileGraph.edge_reprs, CodecExpr, BasisType)` — zero per-model checkpoint packers.

## 2. Redactions (Code Deleted Outright — No Compatibility Shims)

| File | Current LoC | Action | Target LoC |
|---|---:|---|---:|
| `compiler/mesh_compiler/adjoint_tape.py` | 1,681 | **DELETE** (100% superseded by `tile_graph_ad.py`) | 0 |
| `compiler/mesh_compiler/vram_capacity.py` | 603 | **DELETE** (100% absorbed into `wave_arena_ir.py`) | 0 |
| `compiler/mesh_compiler/tile_graph_ad.py` | 2,843 | **COLLAPSE** to table-driven algebraic adjoint functor (`C0/C1/C2/Basis/Transfer/2nd-order`) | `~750` |
| `compiler/mesh_compiler/wave_arena_ir.py` | 2,487 | **COLLAPSE** to pure interval-graph / LP page-table + ring ping-pong + VRAM feasibility solver | `~850` |
| `compiler/mesh_compiler/codec_optimizer.py` | 2,882 | **COLLAPSE** to pure Lagrangian RD-codec solver + factored `pack_weights_for_solved_graph` | `~750` |
| `compiler/mesh_compiler/ortho_weight_absorb.py` | 1,105 | **COLLAPSE** to pure FWHT64/diagonal-gauge linear operator absorber | `~250` |
| `compiler/mesh_compiler/cluster_solver.py` | ~2,500 | **COLLAPSE** to compact dual-price placement/partition solver | `~600` |
| `compiler/mesh_compiler/placement_ir.py` | 1,450 | **COLLAPSE** to minimal factored `PlacementSpec`/`DeviceMesh` algebra | `~450` |
| `compiler/mesh_compiler/shape_family.py` | 820 | **COLLAPSE** to parametric bucket wrapper over `SolvedTileGraph` | `~300` |
| `compiler/mesh_compiler/whole_model_lift.py` + `compiled_plan.py` | 2,003 | **COLLAPSE** into ONE ~450 LoC Entry-A/B → `SolvedTileGraph` driver | `~450` |

## 3. Post-Concurrent Follow-Up (Once Concurrent Interconnect Session Commits)

- **DELETE** `compiler/mesh_compiler/page_table_solver.py` (`-850 LoC` — absorbed into `wave_arena_ir.py`).
- **COLLAPSE** `graph_lowering_dp.py` (`3,488 → ~900 LoC`, deleting `_AOT_PASSTHROUGH_OPS` `19 → 0`), `graph_solver.py` (`~2,500 → ~500 LoC`), `bisim_rewrites.py` (`3,474 → ~900 LoC`), `push_mode_solver.py` (`→ ~300 LoC`).

## 4. Invariants After Collapse

- Every solver stage is pure, deterministic, non-imperative DP/LP/table math with zero hardcoded shapes, zero hardcoded SKUs, and zero per-(op × codec) branch ladders.
