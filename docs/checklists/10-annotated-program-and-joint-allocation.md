# 10    Annotated program and joint allocation recovery

[Operator direction and design](../../design/SPEC-13-annotated-program-and-joint-allocation.md) · [Measurement and regression history](../prolegomena-allocation.txt)

- [\] Unify CRT capacity and lattice enumeration for measured and compositional searches. Preserve both complete binary ranges and the full legal peak at the same residue rate. Check the missing 46 dB point.
- [\] Remove fixed sampling of waterfilling intervals and two-stratum grid widths. Distinguish supported hull choices from the complete discrete frontier.
- [ ] Carry split plans through both stages without invoking selection in terminal emission.
- [ ] Reconcile active-channel storage, typed codec identity, block geometry and precision from annotations through both targets.
- [ ] Replace per-layer hard shares with a global constrained allocation over legal aligned intervals, including covariance and the conversion costs already present in joint measurements.
- [ ] Restore schedule feedback for compute, storage, pages and links. Measure overlap and reprice when allocation changes the critical path.
- [ ] Connect runtime waterfilling to ordinary execution and propagate achieved distortion and infeasibility witnesses.
- [ ] Audit parser coverage, effects, shape families and all remaining private target choices. Demonstrate export through both terminal paths across unseen program families.
- [ ] Record fleet measurements and independent review. Follow the three-state discipline in AGENTS.md.


## Evidence pending independent review

The changes in `afb8551be` share the CRT enumeration and replace sampled
price intervals with ordered hull events. The exported Metal projection
and integer refinement are recorded in section 5 of
[the allocation notes](../prolegomena-allocation.txt). The same notes
cover the complex embedding in `8760a0185` and the label identity repair
in `5c0c85b61`. SM120 source inspection alone leaves device execution
and general split plans open.

For `fa0e7acce`, the weak dominance condition intersects bitsets across
objectives. Strict improvement requires membership in their strict union.
The same candidate must witness both conditions. Chunking partitions
the potential witnesses only. Every point remains eligible to dominate
others even if another point has dominated it within the tolerance.

Local measurements used `PYTHONPATH=compiler ~/vllm/.venv/bin/python -Bu -`
with `solve_compositional_codec_dp(arch, m=512, n=4096, k=width)`.
SHA-256 of the full ordered result representation agreed before and
after for each row. Solver time is one observation per row in that order.

| Target model | Width | Frontier size | Before seconds | After seconds |
| --- | ---: | ---: | ---: | ---: |
| M5 Max | 4096 | 1138 | 4.00 | 1.19 |
| M5 Max | 1536 | 475 | 2.82 | 1.10 |
| RTX 5090 | 4096 | 1143 | 3.30 | 0.67 |
| RTX 5090 | 1536 | 474 | 2.16 | 0.54 |

The same Python invocation with `MESH_METAL_ICB_GPU_COUNTERS=1` repeated
both section 5 experiments after the bitset change. The uniform 46 dB
query returned Q239 at 96.375 µs. Real, bound and explicit complex GPU
medians were 150.833, 151.167 and 192.875 µs. The real outputs agreed
bitwise. `~/vllm/.venv/bin/ruff check --select F821` passed on the ten
touched modules. The broader strict type check still reports errors.

The post-commit run of
`~/vllm/.venv/bin/python bin/mesh-pareto-certify.py fleet --git-rev HEAD`
started at `afb8551be`, before the later embedding, label and dominance
changes. Keep fleet coverage and independent review open.

## FX and coefficient support

- [\] Preserve source calls and logical dtypes through FX capture and
  graph derivation. Expose decomposition on exported programs.
- [\] Select scalar or full coefficient storage for ordinary complex
  tensors in supported linear graphs on Metal and SM120.
- [\] Share single-word CRT recovery across support cases on SM120
  and use fused signed block accumulation on both targets.
- [ ] Extend the support analysis to independently varying blocks and
  subgraphs, state transitions and changes of ring degree.
- [ ] Price support scans, coordinate copies and coexistence of cached
  weight packs in the joint memory and schedule constraints.
- [ ] Recover native implementations of outstanding source calls.
  Keep source replay and physical execution separately observable.

Implementations `e755562e2`, `c52b6f49e`, `ac6eab0f7` and `24a1e1b5e`.
See [allocation notes section 6](../prolegomena-allocation.txt) for
inputs, physical constraints and results. The local command was
`MESH_METAL_ICB_GPU_COUNTERS=1 PYTHONPATH=compiler ~/vllm/.venv/bin/python -Bu -`.
On ws-1 the command was
`PYTHONPATH=compiler PATH=/usr/local/cuda/bin:$PATH ~/vllm/.venv/bin/python -Bu -`
in an isolated archive of committed main. The two target measurements
used the same generated dyadic complex data. A separate uint16 export
with roll, erfcx and dictionary output survived device-free annotation
and source replay. Explicit decomposition of negation into multiplication
by −1 enabled native execution over complex input on Metal.

The fleet command `bin/mesh-pareto-certify.py fleet --git-rev HEAD` at
`c52b6f49e` used an isolated remote staging directory to coexist with
the earlier job. Both 5090 hosts reported 59/69 on the general domain.
This predates the signed FMA change. No fleet-wide sign-off or
independent review is implied.
