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
