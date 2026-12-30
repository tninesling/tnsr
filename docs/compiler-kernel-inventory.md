# Kernel specialization and compiler coverage

For contiguous FP32 pointwise training, a forward value and
its input gradients can share intermediates. A planner can save a value for
backward or reconstruct it from the inputs. Compare complete forward and
backward schedules because a cheaper forward pass can make backward costlier.

| Family | Current specialization | Reusable compiler building block | What a replacement must preserve |
| --- | --- | --- | --- |
| SwiGLU | [Fixed FP32 schedule](../crates/tnsr-tile/src/tile/swiglu.rs) and [mixed CUDA matcher](../crates/tnsr-cuda/src/ptx/mixed/swiglu_pair.rs) | [Pointwise regions](../crates/tnsr-tile/src/tile/region.rs) and [fusion scoring](../crates/tnsr-compiler/src/fusion_cost.rs) | Primitive autodiff operand order, masks and escaping outputs. Mixed training also needs BF16 rounding boundaries and replay lifetimes. |
| LayerNorm | [Paired rows](../crates/tnsr-cuda/src/ptx/mixed/layer_norm_pair.rs) | [Row scheduling](../crates/tnsr-compiler/src/row.rs) and [ordered reduction trees](../crates/tnsr-tile/src/tile/row_tree.rs) | Reduction order and access to normalized values for parameter gradients. |
| Adam and Muon | [Update and health kernels](../crates/tnsr-cuda-kernels/src/optimizer.rs) and [Muon stages](../crates/tnsr-cuda-kernels/src/optimizer/muon.rs) | [Linear loads and stores](../crates/tnsr-cuda-kernels/src/linear.rs) and a common 256-thread health reduction | Clipping and the health check before publishing any weights or moments. Matrix products remain separate. |
| Block softmax | [Forward](../crates/tnsr-cuda/src/ptx/mixed/attention_softmax.rs) and [compact backward](../crates/tnsr-cuda/src/ptx/mixed/attention_softmax_backward.rs) | [Graph extraction](../crates/tnsr-compiler/src/row/extract.rs) and [row lowering](../crates/tnsr-compiler/src/row/lower.rs) | Mask indexing, BF16 storage, nonfinite behavior and the original max and sum trees. |
| Indexed loss | [Loss rows](../crates/tnsr-cuda/src/ptx/graph/indexed_loss.rs) | Shared forward and gradient expressions with ordered row statistics | Target indices, numerical policy and reduction order. |
| GEMM | [NT128 with bias](../crates/tnsr-cuda/src/ptx/mixed/nt128_bias.rs) | [Matrix regions](../crates/tnsr-tile/src/tile/matmul_region.rs) and [schedules](../crates/tnsr-tile/src/tile/matmul_schedule.rs) | Layout, alignment, accumulator precision and device resource limits. |
| Streaming attention | [Windowed training pairs](../crates/tnsr-cuda-kernels/src/attention.rs) and [decoder scans](../crates/tnsr-cuda-kernels/src/decoder.rs) | [Normalized scan lowering](../crates/tnsr-tile/src/tile/normalized_schedule.rs) | Causal ranges, running statistics, synchronization and both gradient paths. |

## Shared lowering and remaining specializations

The PTX backend skips standalone bodies for nodes owned by fused regions.
It retains their graph indices so region names stay stable. Strict standalone
reductions use a counted loop with the same fiber indexing and FP32 fold as
reduction regions. A bare mean still divides by the axis length even when
empty, while the region path retains its existing zero result.

The compiler can choose a reduction schedule independently of the pointwise
expressions around it. Some kernels still require explicit layout and storage
decisions. Keep those choices separate from the arithmetic they reuse.

- [Reduction regions](../crates/tnsr-cuda/src/ptx/graph/reduction.rs) share
  input indexing, producer evaluation and output computation across serial,
  warp and block schedules. A full-size output can require a second traversal.
  Adjacent columns reuse the same expressions with interleaved lanes. A tail
  column skips invalid memory accesses and still reaches every block barrier.
- Warp shuffle distances ascend for subgroup reductions and descend for
  scalar folds. The [ordered indexed loss](../crates/tnsr-cuda/src/ptx/graph/indexed_loss.rs)
  only parallelizes the maximum and data movement. Its exponential sum still
  runs in increasing column order. The shared [Tile IR row tree](../crates/tnsr-tile/src/tile/row_tree.rs)
  also supports a leader-only final read for gradient norms.
- [Attention backward](../crates/tnsr-cuda-kernels/src/attention/backward.rs)
  recomputes scores once per visited tile with the same instructions in both
  passes. The output layout selects dense or packed stores during construction.
  Packed keys still need a physical transpose and explicit BF16 checkpoints.
  Training and decoder prefill share [BF16 fragment construction](../crates/tnsr-cuda-kernels/src/mma.rs).
- The [direct BF16 path](../crates/tnsr-cuda/src/ptx/graph/matmul/direct_bf16_mma.rs)
  derives fragment counts and store shuffle widths from the accumulator layout.
  Right-operand orientation controls the load instruction. Existing eligibility
  checks still govern which layouts can run.
- [Adam and Muon](../crates/tnsr-cuda-kernels/src/optimizer.rs) keep their
  update equations. Inactive lanes contribute positive zero to the common
  reduction. BF16 first accumulation explicitly adds positive zero after
  widening the gradient, preserving signed-zero behavior.

These changes leave dispatch defaults in place. A new schedule still needs
device checks for numerical parity, resource usage and throughput. The
following tests inspect the generated programs without opening a CUDA context.

```sh
cargo test --locked -p tnsr-cuda-kernels --lib
cargo test --locked -p tnsr-cuda --features cuda,decoder-test-support --lib -- \
  full_epilogue_replays_producer_after_the_selected_tree \
  column_codegen_keeps_uniform_fallback_scratch_tree_and_ssa \
  cooperative_ordered_lowering_has_only_max_tree_and_serial_prefetch_sum \
  nn_ldmatrix_x4_trans_provider_register_identity_alignment_and_shared_bounds \
  coalesced_mma_actual_three_stage_network_byte_coverage_and_sector_geometry
```

## From primitives to a training pair

The opt-in [pointwise planner](../crates/tnsr-compiler/src/pointwise.rs)
accepts ordinary tensor expressions. SwiGLU needs no operator-specific rule
in the planner.

```rust
use tnsr::compiler::{AnalyticalFusionScorer, PointwisePlan};
let plan = PointwisePlan::compile(
    &[4096, 683],
    &AnalyticalFusionScorer::default(),
    |[gate, up]| tnsr::tensor::silu(gate) * up,
)?;
let (forward, backward) = plan.lower("swiglu_forward", "swiglu_backward")?;
```

1. [Trace one element](../crates/tnsr-tile/src/tile/vjp.rs) with the existing
   autodiff implementation. Replace the unit gradient seed with the incoming
   gradient when extracting the backward program.
2. Find the forward intermediates directly needed by backward. Evaluate all
   subsets of up to five values. For larger sets, partition the values into
   five groups in program order and search over groups. This bounds the
   search at 32 pairs and can miss a better combination within a group.
3. Score both kernels together through `FusionScorer`. Prefer fewer saved
   buffers on ties. Only the winning pair becomes Tile IR. Forward writes
   its result and then the saved values. Backward takes the original inputs,
   the incoming gradient and those saved values, then writes gradients in
   argument order. Each saved value needs one full extra FP32 buffer.
4. Run the comparison below before changing dispatch. The compatibility
   wrapper uses the same extraction and lowering with a fixed recomputation
   schedule. The mixed BF16 matcher shares the trace helper and keeps its
   own rounding, selection and replay rules.

The [pointwise emitter](../crates/tnsr-tile/src/tile/pointwise.rs) also
accepts BF16 buffers with explicit per-value rounding and saved FP32
checkpoints. The mixed SwiGLU matcher still proves contiguity, identifies
saved primals and decides which values need rounding. Private per-lane
checkpoint storage uses the same builder as the row kernels.

The planner covers contiguous FP32 pointwise expressions and scalar
constants. It rejects reductions and mixed storage. It preserves primitive
operand order. Whole-graph matching and automatic adoption by the training
runtime remain separate work.

## Comparing SwiGLU implementations

Build the [probe](../examples/swiglu_training_probe.rs) in each worktree.
Use two builds with the same compiler, features and optimization level.
The default comparison checks the ordered input/output dtypes, logical
extent and leading bounds checks on the host. A build with CUDA support
also permits offline PTX emission without opening a device context.

```sh
cargo build --release --locked --features cuda --example swiglu_training_probe
PYTHONPATH=../tnsr-research python3 -m integrations.kernel_research.compare_swiglu \
  "$REFERENCE_PROBE" "$CANDIDATE_PROBE" --require-identical-ptx
PYTHONPATH=../tnsr-research python3 -m unittest integrations.kernel_research.test_compare_swiglu
```

For two routes in one build, supply the same executable twice and pass
the alternate route with `--candidate-arg=--generated`. To compare against
the old standalone implementation, build the reference from `22e86e9`,
the probe-only commit before the lowering changes.

```sh
probe=target/release/examples/swiglu_training_probe
PYTHONPATH=../tnsr-research python3 -m integrations.kernel_research.compare_swiglu "$probe" "$probe" \
  --candidate-arg=--generated --require-identical-ptx
```

Use `--ptx` instead of `--require-identical-ptx` to record differences
when instruction selection intentionally changes. The comparator prints
one JSON record per shape and exits nonzero on a failed check. Offline
checks alone cannot establish numerical parity or performance.

The first offline comparison against the old lowering reproduced the
PTX byte for byte for both routes at 1×1, 2×683, 257×259, 512×683,
4096×683, 1024×2048 and 32768×1280. At 4096×683, the default scorer
evaluated 32 candidates and chose recomputation with zero extra buffers.
The compiler tests also exercise partial and full retention with a
different scorer.

Only add `--gpu` on an exclusive GPU turn. Each probe checks forward and
both gradients against primitive autograd before and after CUDA graph
capture. Compare the fused pair in each build. For each shape, require
reference median time divided by candidate median time to be at least
0.95, with no increase in preallocated tensor bytes. This measures
resident activation pairs. Before retiring a specialization, check peak
allocator use and end-to-end training separately, and confirm the change
reduces specialized implementation code.

## LayerNorm through row scheduling

The [existing opt-in matcher](../crates/tnsr-cuda/src/ptx/mixed/layer_norm_pair.rs)
still recognizes the exact primitive forward and autodiff graphs. The
[adapter](../crates/tnsr-cuda/src/ptx/mixed/layer_norm_pair/kernel.rs) now
binds their inputs, outputs and audited rounding points. It passes the
operations to the compiler instead of reimplementing both formulas as CUDA
kernel builders. The dispatch flags, supported shapes and fallback stay the
same.

The [scheduler](../crates/tnsr-compiler/src/row.rs) walks back from requested
outputs and splits the live operations at each sum or mean. It propagates
row invariance through broadcasts and arithmetic. The [lowering](../crates/tnsr-compiler/src/row/lower.rs)
emits scalar operations once per lane for row-wide values, unrolls only
the column-dependent work, and stores compact row outputs from lane zero.

| Phase | First reduction | Second reduction | Exports |
| --- | --- | --- | --- |
| Forward | Mean of inputs | Mean of squared deviations | Affine output, normalized matrix, row mean, variance plus epsilon and inverse standard deviation |
| Backward | Sum of variance derivatives | Sum of negative centered gradients | Input gradient |

Binding the three saved row statistics in backward makes both forward
reductions unreachable. The normalized matrix remains available to the
separate gamma gradient. Beta and gamma column reductions stay outside
these kernels.

The original plan must still prove 18 edge contracts and four reduction
trees. Each kernel uses 128 lanes, two distinct reduction scratch areas,
a separate checkpoint area, 1,536 shared bytes and 16 uniform barriers.
An unresolved final multiply/add policy rejects the backward kernel.
Changing the tree, merging the two square-gradient products or dropping
the saved normalized matrix would require new numerical evidence.

Run the host checks with the following exact filters. These tests generate
PTX offline. The sibling GPU tests require a separate device turn.

```sh
cargo test --locked -p tnsr-compiler -p tnsr-tile --lib -- row
cargo test --locked -p tnsr-cuda --features cuda,decoder-test-support --lib -- \
  ptx::mixed::layer_norm_pair::tests:: \
  ptx::mixed::layer_norm_pair::boundaries::tests:: --test-threads=2
```

The [regression test](../crates/tnsr-cuda/src/ptx/mixed/layer_norm_pair/tests.rs)
pins PTX fingerprints and argument metadata captured on `d73bab0`. For
each of widths 512 and 1024, it checks forward and four backward variants
covering F32/BF16 incoming storage and both legal contraction policies.
Offline equivalence leaves GPU execution, measured latency and end-to-end
training performance to be checked on hardware.

## Attention softmax through graph extraction

The opt-in block kernels cover rows of 512 columns and 128 lanes. Their
existing matchers still check shape, dtype, scale, causal mask and uses of
interior values. [RowProgram::extract](../crates/tnsr-compiler/src/row/extract.rs)
walks backward from the matched output to the validated buffers and scale
literal. It preserves operand order, shares repeated computations and
rejects unsupported operations. No softmax formula lives in the scheduler.

| Pass | Compiler schedule | Storage contract |
| --- | --- | --- |
| Forward | Scale the scores and apply the mask, reduce max, exponentiate shifted scores, reduce sum, then divide | Load BF16 scores and a repeating FP32 mask. Store the same FP32 result as both FP32 and BF16. |
| Compact backward | Sum the products of probability and incoming gradient, then center, multiply and scale | Load FP32 probabilities and BF16 gradients. Round to BF16 on the final store. |

The [streamed reduction mode](../crates/tnsr-compiler/src/row/lower.rs)
accumulates four values per lane in ascending order. Maximum starts at
negative infinity and sum starts at zero. All lanes finish the broadcast
before the next reduction overwrites the 512-byte shared buffer. Forward
uses 18 barriers and backward uses nine. LayerNorm keeps its independent
scratch buffers and explicit rounding. Dispatch defaults, warp kernels,
streaming attention and indexed loss remain unchanged.

These exact host filters exercise emitted instructions and compare raw
and index-optimized PTX against the two original block kernels at
`10c9a1c`. Each of the four sm80 files matched byte for byte during
integration. These checks do not measure GPU throughput.

```sh
cargo test --locked -p tnsr-compiler -p tnsr-tile --lib -- row
cargo test --locked -p tnsr-cuda --features cuda,decoder-test-support --lib -- \
  softmax_pre_refactor_ptx \
  emitted_row_ir_preserves_full_tree_and_nonfinite_ieee_arithmetic \
  backward_emitted_ir_zero_nonfinite_rows_and_bf16_rounding
```

## Discovering row schedules offline

[RowKernel::discover](../crates/tnsr-compiler/src/row/search.rs) takes an
extracted row program, an arithmetic and storage contract, resource limits,
and a function that ranks the legal candidates. Each result pairs actual
Tile IR with its launch width and resource counts. The list is stable on
ties, with the original kernel first when it fits. An empty search returns
an error. The existing training and inference paths keep their schedules.

Try the [softmax example](../crates/tnsr-compiler/examples/row_search.rs)
without a CUDA build. The example ranks by the number of block barriers,
breaking ties by shared bytes. This determines what to measure first.
It cannot predict latency or occupancy.

```sh
cargo run --locked -p tnsr-compiler --example row_search
cargo run --locked -p tnsr-compiler --example row_search -- --shared-bytes=512
cargo run --locked -p tnsr-compiler --example row_search -- --allow-tree-change
```

| 512-column softmax, 128 lanes | Shared bytes per block | Block barriers |
| --- | ---: | ---: |
| Original streamed lowering | 512 | 18 |
| Reuse one buffer | 512 | 17 |
| Alternate two buffers | 1,024 | 16 |

The last broadcast can retire without a fence when no lane writes the
buffer again. A single buffer needs a fence between consecutive reductions.
Alternating buffers lets the first barrier of the intervening tree protect
the previous read before reuse. Rounding checkpoints always have private
storage. For ordered LayerNorm, using one tree buffer instead of two
reduces total shared storage from 1,536 to 1,024 bytes at the cost of
one extra barrier. Keeping the default lane count preserves the reduction
tree. Exploring other widths requires explicit permission because the
grouping of floating-point sums changes.

The offline tests build kernels from the actual softmax and LayerNorm
matchers. Softmax also runs in the host interpreter with a reference tree
for each width, including fully masked rows, infinities and NaNs.

```sh
cargo test --locked -p tnsr-compiler --lib -- row::search
cargo test --locked -p tnsr-cuda --features cuda,decoder-test-support --lib -- \
  row_discovery softmax_pre_refactor_ptx layer_norm_pre_refactor_ptx
```

For device qualification, start with the three fixed-width softmax variants.
Compile each candidate separately using its own launch geometry. Check
compiled resource limits and compare results with the original before timing.
Interleave warmed trials using the same inputs and record timing spread,
registers and spills alongside the static features. A learned ranker can
later use those observations to choose a shortlist. Any cached selection
needs to distinguish the program, numerical contract, device and compiler
version. Keep the original schedule available for fallback.

### Register reductions within a warp

[RowKernel::discover_warps](../crates/tnsr-compiler/src/row/lower/warp.rs)
uses the same row program and precision policies. A warp owns a row.
The caller must launch the returned grid and block with independent
input and output allocations. Blocks contain one, two, four or eight
complete warps, subject to the thread limit and divisibility of the row
count. The compiler guards tail reads, contributions and stores. All
lanes participate in the final shuffles.

For a 128-lane tree each physical lane holds four logical partials.
The first two levels combine groups as `(0 + 2) + (1 + 3)`. Five descending
shuffle steps produce the leader's value, which is broadcast by bits.
The attention prototype uses this same merge. Private shared slots for
precision checkpoints are indexed by both thread dimensions.

```sh
cargo run --locked -p tnsr-compiler --example row_search -- --warps
cargo run --locked -p tnsr-compiler --example row_search -- --warps --allow-tree-change --aligned16
```

For the example's 512-column FP32 softmax the four order-preserving
warp schedules use zero shared bytes and no block barriers. Estimated
peak live words per thread rise from 7 to 22. This tradeoff needs device
measurements. Allowing reassociation adds a 32-lane tree. Four-wide
loads also require proof of 16-byte input alignment, FP32 inputs and a
width divisible by 128. The flag models that proof for the example.
The estimate is independent of JIT register allocation.

### Counted reductions and indexed loss

[RowFold](../crates/tnsr-compiler/src/row/fold.rs) emits counted loops for
rows that would be too large to unroll. It shares one scratch allocation
across stages. Each reduction explicitly chooses serial or tree order.
The [indexed cross-entropy tests](../crates/tnsr-cuda/src/ptx/graph/indexed_loss_tests.rs)
exercise the generated forward and backward kernels with an ordered
exponential sum and either maximum schedule. Launch one block per row
with the declared number of X threads. Validate U32 targets against the
vocabulary before launch. FP32 and BF16 logits produce FP32 outputs.

```sh
cargo test --locked -p tnsr-cuda --features cuda,decoder-test-support --lib -- counted_fold_ row_discovery
```

These tests interpret the emitted statements on the CPU and inspect PTX.
Keep the existing dispatch until device checks cover rounding, register
usage and latency for the full forward and backward pair.

## Discovering matrix schedules offline

[MatMulSearch::discover](../crates/tnsr-compiler/src/matmul.rs) takes a planned
matrix region, explicit target limits and a scoring function. Each result
contains a standalone region-zero kernel and its features. Compile the
candidates separately. The opt-in training tuner uses the same enumeration
and selects by measurement. This offline ranking only orders the sweep.

1. [Enumerate schedules](../crates/tnsr-tile/src/tile/matmul_search.rs) for
   the existing arithmetic plan. Ordinary full-tile accumulator exchange
   supports contiguous, padded and swizzled shared layouts. Each input must
   independently prove its physical copy groups for asynchronous staging.
   The search keeps existing split-K and broadcast maps.
2. Try square BF16 output tiles of 32×32×32, 32×32×64 and 64×64×32
   (M×N×K). Also try eight-warp rectangles of 32×64×64, 64×32×64,
   64×128×32 and 128×64×32. The smaller rectangles use one accumulator
   fragment per warp and the larger ones use four. Each stage needs 12 KiB
   of operand storage before padding. The search preserves the original
   shared-memory reuse policy and predicates output tails. Changing the K
   tile must preserve the number and order of 16-wide instructions,
   including padding. Scalar F32 can also try register tiling. Other
   arithmetic plans keep their original geometry.
3. Keep distinct schedules that fit the existing conservative two-block
   budget. This leaves at most 54 candidates per region. Lower and validate
   each one, then score once. Lower scores come first. Ties preserve
   enumeration order with the incumbent first when admitted.

| Feature | Unit and scope | What it leaves out |
| --- | --- | --- |
| [Register pressure](../crates/tnsr-compiler/src/registers.rs) | Peak live 32-bit words per thread in lowered row or matrix code, including matrix operand fragments | Address arithmetic, predicates, unnamed temporaries, physical register allocation and spills |
| [Memory traffic](../crates/tnsr-compiler/src/traffic.rs) | Logical bytes across the entire GEMM grid for dense homogeneous storage, including staging, fragment reads, exchange and epilogue | Extra masks, cache reuse, memory transactions and bank conflicts |
| Shared allocation | Bytes reserved per block by the schedule | Occupancy limits imposed by compiled code |

The [host sweep](../crates/tnsr-cuda/src/ptx/graph/bf16_tuning.rs) uses a
synthetic SM 8.9 target. This command emits PTX without creating a device
context. The separate ignored timing experiment requires a GPU.

```sh
cargo test --locked -p tnsr-compiler -p tnsr-tile --lib
cargo test --locked -p tnsr-cuda --features cuda,decoder-test-support --lib -- \
  gemm_discovery_sweep --nocapture --test-threads=1 | sed -n 's/^.*GEMM,//p' > gemm-search.csv
```

The eight projection cases now produce 300 schedules, including 117 using
asynchronous copies. Host preflight retained all 162 schedules from the
[first device sweeps](benchmarks/training-parity/schedule-qualification.md)
and added 138 rectangular schedules. The new schedules still need device
qualification. Compare schedules by their fields across plans as ranks change.

For example, the lowest estimated global traffic for QKV forward drops
from 54 MiB to 42 MiB with a rectangular tile. Larger tiles can reuse more
of each loaded operand. The estimate excludes cache behavior and occupancy.
Use measured times to judge throughput.

The host sweep keeps BF16 outputs and the compiler's index policy. All six
tile, warp, padding and staging combinations selected in the
[earlier F32-output sweep](benchmarks/training-parity/bf16-gemm-idle-acceptance.json)
are present. Sorting by global bytes, shared traffic and then live words
places those weight-gradient choices 29th of 36 in all three cases. A
top-five cut would miss them.

### Benchmarking the discovered GEMMs

The [launcher](../benches/gemm-discovery.sh) needs Bash, Cargo, jq and
GNU coreutils. Run the preparation step on the CPU in a fresh directory.
It saves a release test executable, the revision and worktree status,
and a checksummed CSV from the host sweep. The device step uses that
same executable and the same [candidate generator](../crates/tnsr-cuda/src/ptx/graph/bf16_tuning/discovery.rs).

```sh
benches/gemm-discovery.sh prepare target/gemm-benchmark
# After training finishes, pass the existing lock shared by both jobs.
benches/gemm-discovery.sh run target/gemm-benchmark "$GPU_LOCK"
```

The device step requires the SM 8.9 profile used during discovery.
It holds an exclusive flock through worker exit. It returns 75 before
launch if the lock is busy, a sibling `forty-five.waiting` marker exists,
or either of two nvidia-smi checks five seconds apart finds compute clients.
A failed GPU query also stops the launch. Reuse the prepared directory
after a busy exit. Each actual run needs a fresh results directory.

The benchmark retains BF16 inputs and outputs, including the four separate
split-K partitions for weight gradients. It checks sampled incumbent dots
against an independent CPU reference with BF16 rounding and compares each
candidate's entire output against the incumbent. Unwritten outputs start
as NaNs. Only passing candidates enter CUDA graph timing. Each round
times eight launches per candidate using CUDA events. The order rotates
and reverses over 48 rounds. The denominator for speedup is the candidate
time in the same round as its incumbent.

`results/report.json` is replaced atomically after each case. It contains
raw per-launch microseconds, medians, percentiles, median paired speedups,
static estimates, compiled register counts, local and shared bytes,
occupancy limits and rejection reasons. Local bytes alone cannot establish
spill counts. The worker returns an error unless every trial passes. Inspect
the individual PTX files and `results/summary.csv` before considering a
dispatch change. To summarize a partial report, run the following command.

```sh
benches/gemm-discovery.sh summary target/gemm-benchmark/results/report.json
```

### Offline cost-model records

The [exporter](../crates/tnsr-cuda/examples/gemm_dataset.rs) can validate
the prepared runner and workload plan before any GPU is available.
After the sweep, supply a new output file for the second command.

```sh
cargo run --locked -p tnsr-cuda --example gemm_dataset -- target/gemm-benchmark --check-plan
cargo run --locked -p tnsr-cuda --example gemm_dataset -- target/gemm-benchmark target/gemm.jsonl
```

The exporter joins by workload and rank, validates the incumbent and static
estimates, and rejects partial or duplicate reports. Each line uses schema
`tnsr.gemm.bf16.v1`. The `features` object contains the shape, layout, split,
schedule and static resource counts available before compilation.
`label.paired_speedup` is the median of the ratios of incumbent time to
trial time within each round. Values above one indicate a faster schedule.
Failed trials retain their diagnostics with a null label. Exclude them
from latency fitting. Raw measurements and compiled resources stay in
`diagnostics`. The source records the runner and plan hashes, revision,
dirty flag, driver and device UUID. Keep these identifiers local.

For a first ranking experiment, hold out entire workloads across all
repeated runs. Keep candidate identifiers, rank, incumbent flags, labels
and diagnostics out of the input features. Compare the fastest verified
candidate in each predicted shortlist with both the incumbent and the
best measured schedule for the held-out workload. Eight workloads on
one device are a pilot for this procedure. Collect more shapes and
hardware profiles before enabling a learned dispatch policy.

See the [SM 8.9 qualification results](benchmarks/training-parity/schedule-qualification.md) for the first two device sweeps.

## Measuring schedules during mixed executor construction

`MixedOptions::autotune_matmuls` and `MixedOptions::autotune_softmax` are
independent switches, both off by default. The transformer training benchmark
accepts `--autotune-matmuls` and `--autotune-softmax`. Turn on the existing
attention softmax forward and backward fusions for the latter. Construct
the executor on an idle GPU. Other workloads can distort the rankings.

The [selector](../crates/tnsr-cuda/src/ptx/mixed/autotune.rs) starts with the
compiled kernel, its physical inputs and its output precision. For eligible
single-kernel rank-two BF16 programs it enumerates schedules using the
rebased operand maps and fused epilogue. For ordinary four-way split-K it
keeps the chosen packing, the FP32 partials and the original final reduction.
Explicit NT128 and NN128x64 replacements keep priority. A softmax trial
preserves the original logical tree and storage types. LayerNorm stays on
the existing schedule.

Each candidate must compile, fit one resident block without local memory
and match every output byte on two synthetic inputs. The trials use
temporary buffers with the same storage extents as the original. A 128 MiB
device scratch limit applies per search. Unsupported sizes and unavailable
scratch leave the original kernel in place. CUDA execution errors propagate.

The [timing helper](../crates/tnsr-cuda/src/ptx/timing.rs) measures paired
CUDA graph replays with rotating and reversing order. The tuner warms each
graph three times and measures ten rounds of eight launches. Selection
requires a median speedup of at least 1.05× and wins in at least eight rounds.
The original kernel wins by default. Only the function and launch geometry
change. Input pointers, output allocations and replay lifetimes stay intact.

### Reusing measured schedules

Each executor build shares identical selections in memory. This cache holds
CUDA functions only during construction. To reuse decisions between builds,
set `TNSR_AUTOTUNE_CACHE_DIR` to a writable directory and enable a tuning
option. The Rust agent accepts `--autotune-matmuls` for BF16. Its streaming
attention has no standalone softmax. Native FP8 products have a separate
implementation and do not enter this search.

The [disk cache](../crates/tnsr-cuda/src/ptx/mixed/autotune/cache.rs) stores
a 16-byte decision per workload, including the decision to retain the original.
Its key covers the device UUID, CUDA driver API version, target, policy
version, launch dimensions, buffer types and extents, original PTX, and
the ordered alternatives with their PTX. Matrix keys also include the
region, original schedule, operand layouts and epilogue. Row keys include
the row count. The key excludes allocation addresses.

A hit still generates PTX on the host. A winning alternative is compiled
locally and rechecked for resource limits and exact output on both feeds.
This skips timing and compilation of the other candidates. A decision to
retain the original skips all trials. Invalid tokens and failed candidate
checks lead back to normal selection. Atomic writes publish only completed
measurements. Clear old entries by choosing a fresh directory. The cache
has no automatic eviction.

Inspect `MixedInfo.autotune_reports` for `disk=hit`, `disk=miss`, or
`disk=unavailable`. An incomplete comparison can produce `write=skipped`
and an unwritable path can produce `write=failed`. The separate
`autotune_cache_hits` counter counts in-memory reuse within a build.
`autotune_replacements` counts installed alternatives. Other policy counters
describe the original plan. The [agent comparison](agent-schedule-study.md)
repeats tuned execution in a new process when a cache directory is set.

To compare both options against the normal executor with exclusive GPU access,
run the [decoder replay checks](../crates/tnsr-cuda/src/ptx/mixed/autotune/tests.rs).

```sh
cargo test --release --locked -p tnsr-cuda --features cuda,decoder-test-support --lib -- \
  --ignored --test-threads=1 --nocapture autotune_decoder_
```

The synthetic decoder uses two layers, width 256, four heads, hidden width
683, a vocabulary of 4,096 and eight sequences of length 512. Every update
uses a permutation of the token rows to avoid atomic embedding collisions.
Each comparison alternates which executor runs first. It checks gradient
norms, clipping scales and timesteps on every update and reads back loss,
gradients, parameters and both Adam moments after the first and last
updates. `STEP_MS` contains the baseline and tuned step times after four
warmups, excluding executor setup and validation readbacks.
