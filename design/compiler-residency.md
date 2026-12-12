# What fits in one millisecond

## Where the time went

The setup rule in [extents and liveness](extents-and-liveness.md) requires
knowing the backing extents at launch. The single-program measurement driver
originally built once and ran many times (d403ef784). I found no evidence
that its original compile timer measured a page-table restore.

Metal changed in 0ab92b5d2. Each timing trial destroyed the executable,
solved the same graph and instantiated it again. Later reuse of packed
weights saved some work while retaining the repeated search. CUDA added a
second solve and capture in 2e93cb50b. The resulting warm median and the
first build measure different operations.

The fleet ledger for afb8551be on M6 records 668.9 s of first builds
(including 110.8 s of calibration) and 2580.8 s of repeated builds.
One 4096-wide autosynthesis case accounted for 245.78 s plus 2010.1 s.
These are cumulative times. They do not establish an 8000 s single solve.

Inside a solve, 650bd423f made exact coordinate support part of bilinear
product enumeration. A wider legal codec space then multiplied the cost
of reconstructing the same supports. Replacing a valid alphabet with a
smaller one to save compile time would change the optimization problem.
The useful unit of reuse is the support geometry. Energy, moment and price
tables must stay scoped to their actual operands, dimensions and hardware.

## Measurement on M5 Max

Single local process per run, reference ridge autosynthesis, M=2048,
N=K=4096, program seed offset 6 via _program_seed_offset, eight numerical
trials. First build starts at calibration after input and IR construction.
The native frontier library was already built for the final run.

| Quantity | Before | After |
| --- | ---: | ---: |
| First build | 81.349 s | 9.114 s |
| Extra solver runs for timing | 8 | 0 |
| Entire single-program call | 159.528 s | 12.754 s |
| Median uninstrumented wall per evaluation | 83.238 ms | 84.383 ms |
| Resident weight bytes | 16,809,984 | 16,809,984 |
| Output SNR | 0.782892 dB | 0.782892 dB |

The low SNR predates the timing change. Execution success alone supplies
no evidence of satisfying an error budget. A separate instrumentation
build for Metal counter-free timing still uses the same solved graph and
packed weights. The compile axis records one first build per program.
The driver preserves calibration, solve and numerical trial times.
The comparison code separates earlier warm medians from first builds.

For solve_operand_tuple_dp with the same M,N, max_kl=0.05 and depth_L=1,
K=512 went from 7.77 to 1.86 s and K=4096 from 70.07 to 3.59 s.
SHA-256 of the complete ordered result repr matched across the change
for both 283 and 1233 rows. This evidence covers these two inputs.

An intermediate profile after sharing bilinear geometry counted 147 million
calls including 8104 transducer lowerings, 619664 input legality checks,
35455 swizzle searches and 61445 tile plan evaluations. Operation-level
legality is shared within a node for each input pool. Codec lowering keys
include target capabilities. Swizzle keys include the bank geometry.
The native Pareto routine receives flat host costs, a permutation, subtree
minima and one output byte per row. A subtree can contain a dominator
only if its coordinate minima pass every weak inequality and at least
one strict inequality. Every actual witness is checked against the same
point. Dominated rows remain eligible witnesses since epsilon dominance
need not be transitive. Output follows original row order.

## Resident calls and actual compilation

A warm call already has a program handle. Keep the lowered graph, pipeline
handles, command buffers, weight extents and generation slots alive.
Select the generation, update changed input addresses and byte lengths,
publish dependencies and submit. Respect completion before slot reuse.
Persistent state belongs to the invocation sequence. Replaying commands
does not restore mutable state. A snapshot requires separate immutable
backing or a copy of the changed pages and their generation metadata.

On this run Metal _fill_input_ptrs took 18.27 microseconds median over
34 calls, including the no-copy registration lookup. This excludes input
movement during submission, device execution and synchronization. It is
neither a page restore measurement nor a new compile. For B bytes physically
restored at sustained bandwidth R, the copy alone costs at least B/R.
At 100 GB/s a millisecond buys at most 100 MB before any other work.

A one-millisecond specialization needs a bounded amount of changed work.
At 3 GHz that is three million cycles on one core, or under 18 cycles
per pair for the 167098 pair visits in the profile, before tile selection.
The remaining 8.94 s solve makes a fresh exhaustive search implausible
in that budget. The following layout is a design target.

1. Capture Python at the boundary. Intern typed operations, edge layouts,
   phase support, target capabilities and measured statistics by revision.
   Use integer indices into contiguous native tables. Keep reverse dependency
   spans so a change names exactly the records it invalidates.
2. Allocate scratch and output extents at setup. Store candidate coordinates,
   bounds and backpointers in parallel arrays. Prebuild the native routines.
   No per-candidate heap ownership, destructors, Python callbacks, file
   access or subprocesses belong in the timed specialization loop.
3. Keep the complete frontier for each unchanged subproblem. A changed
   budget can select from an existing frontier when the new objective and
   constraints were represented in it. A new distribution, phase support,
   topology or cost model can invalidate prices, feasibility and downstream
   winners. Recompute affected dependencies before publishing a generation.
4. Patch only changed dispatch and binding records. Separate the timing of
   lookup, incremental solving, code generation, packing, data movement and
   submission. A missing binary or evicted extent has a measurable refill cost.

Today the native search uses caller scratch and logarithmic stack depth.
The Python adapter still builds a flat cost array and materializes surviving
objects. It builds a source-keyed shared library on first use with a C++17
compiler. Candidate generation, pair scoring and tile planning still involve
Python. The runtime has resident replay. A persistent incremental compiler
and a general page snapshot loader remain open work.
