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

## Four-Studio replay, 2026-12-11

### Where placement was lost

The fleet driver distributes different programs and tensor-parallel evaluation.
Each rank calls the graph solver locally. In graph_lowering_dp.py the call to
solve_graph_lowering_plan precedes _pack_page_table_with_workspaces. That
page table describes the descendant's work. It cannot retroactively place
the solver computations that created it. Metal already performs some local
calibration arithmetic. There was no distributed witness search in the
operand solver.

A read-only mesh-stat snapshot found four M5 Ultras with 88,046,829,568
registered bytes apiece, about 325 GiB unleased across the four. Among the
Studios the paired links formed a ring in the order studio-1, studio-3,
studio-2, m5ult2. Nonzero hop estimates were in single-digit microseconds.
An interface's IP link state did not reliably indicate pairing. Use live
bridge data when assigning work. The bridge exchanges pages through the
transport described in [pages and functions](pages-and-functions.md).
Each core has local caches. The aggregate capacity does not give any one
core uniform access to remote SRAM.

### One compiler operation with its own placement

native_frontier.FrontierProgram packs the costs, permutation, subtree bounds,
hot records, result masks and selection output through page_table_ir.
MetalDevice supplies a mesh0-backed allocation on the Studios. The ordinary
solver uses local native CPU execution with reusable thread-local storage.
The native pass builds disjoint subtrees concurrently and joins their minima.
The Apple GPU traversal uses explicit successor and skip indices. It compares
integer order keys against the same host-rounded thresholds, handling signed
zeros and NaNs. No floating-point conversion of host costs to shader floats
is required.

A rank needs every potential witness but owns only a stripe of queries at a
time. Taking the Pareto frontier of local frontiers can discard a necessary
witness when epsilon is positive. Instead, bind identical ordered matrices
once and check the digest, dimensions and tolerance at group entry.
Each rank produces the bit mask for its own ordered query tiles. Concatenate
these byte strings in rank order with the empty string as identity. Invert the
stripe permutation and discard the final padding. A successful witness for
one query may discharge the next query only after the full dominance predicate
passes again.

The machines reported 128 KiB and 64 KiB data caches on the two CPU levels.
The 3-axis plan packed 511 upper tree nodes into 24,528 bytes and assigned
512 queries (12,288 cost bytes) per tile. The native scheduler distributes
tiles among cores. This sizes working sets and does not pin cache lines or
assign physical cores. The group negotiates the smallest power-of-two tile.
The largest per-rank result contribution was 2,176 bytes including padding.
The coordinator sends it in one chunk per peer. It waits for data and
acknowledgements. The old loop slept 20 microseconds after each incomplete
poll. It now polls for up to 100 microseconds before resuming that backoff.
This trades bounded CPU occupancy for latency.

### Operational evidence

The input was the 69,268 by 3 matrix from the actual K=4096 operand search
above. Four isolated archives of main used the host Python environment,
MetalDevice, and the committed rdma library built with
`make -C rdma .build/libmesh.dylib`. The installed bridges were left running.
Staging replicated input data separately. Only the result exchange used
mesh_coord_allgather during replay. No SSH invocation was in a timed replay.
Each of the four ranks allocated 8,908,800 bytes in the final run.
All final CPU and GPU masks had 1,233 set bits and the same SHA-256
`dafb7cc49eab5300e854ca9fb8fd4b0e4edab28d4f67b160ec3e9364a9f72454`.

| Stage | Range of rank medians in microseconds |
| --- | ---: |
| Initial local serial query | 2,957–3,093 |
| Initial distributed query, one CPU thread per rank | 1,515–1,545 |
| Exchange alone, original coordination | 78–81 |
| Exchange alone, final striped run | 44–46 |
| Striped local work and result copy per rank | 187–195 |
| Striped four-rank replay with exchange | 308–312 |
| Repeat run, single Studio multicore replay | 671–688 |
| Repeat run, four-Studio multicore replay | 310–324 |
| Repeat run, four-Studio Metal replay | 488–600 |

The instrumented striped run used 64 timed queries after four warmups
and 32 exchange-only calls after four warmups. The repeat used 33 calls
per configuration. Different medians need not add. The 308–312 µs result
includes rank synchronization, mask exchange and inverse striping. It
excludes materializing a Python survivor list. In the instrumented run
binding and indexing cost 1.28–1.35 ms per rank on four ranks. First
native library compilation and initial GPU pipeline creation can take
hundreds of milliseconds. Keep those artifacts resident.

### Remaining boundary

The cluster result is an explicit group execution of a real solver pass.
An arbitrary Python compile does not launch remote processes. The per-rank
matrix is replicated and indexed on each machine. Placement still needs
to price replicated work and first-use residency against a local solve.
A fast local query can beat a collective. The observed 5x improvement
over the first four-rank implementation combines multicore parallelism,
locality and transport changes. It is not a 5x four-node scaling claim.

At 98c0a07c9 a source-scoped snapshot reuses the last solved specialization
when declarative planning inputs match. Opaque callbacks or dynamic values
use the ordinary solver. Weight packing and mutable execution state remain
separate. Containers copied for replay include the edge, choice, offset
and scratch maps. Nested solver artifacts are shared as immutable values.
On the M5 Max case above six repeated calls took 99–191 µs after an
8.86 s first solve. The last returned plan ran on Metal with the same
resident weight bytes and SNR. Fresh K=4096 operand search still took
3.45 s. Candidate generation, scoring and tile selection remain the main
targets for further placement. The held-out measured calibration case in
[checklist 10](../docs/checklists/10-subsecond-compile-and-bounded-memory.md)
has a distinct cost and is not covered by these timings.
