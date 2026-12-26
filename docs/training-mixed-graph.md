# Explicit mixed graph execution and autograd

`TensorExpr<f32>::cast(ValueDType::{BF16,F32})` now introduces an observable
storage boundary in `TensorGraph`. `ptx::mixed::MixedExecutor` executes these
graphs using physical two-byte BF16 allocations alongside f32 sources,
intermediates and parameter gradients. Its backward comes from ordinary graph
autograd, extending the earlier [standalone linear owner](training-bf16-linear.md).
This implements part of [#114](https://github.com/tninesling/tnsr/issues/114).
The forty-five adapter now has an experimental opt-in mixed PPO path; see
[complete PPO integration and measurements](training-mixed-ppo.md). F32 remains
the default.

`MatMulPrecision::NativeHalf` permits native FP16/BF16 tensor-core contractions
with f32 accumulation while keeping f32 contractions on the strict scalar path.
This supports selective mixed graphs without also enabling TF32. The policy is
part of compilation signatures, so cached programs from another precision mode
cannot be reused accidentally.

## Semantics

Sources are f32. Views preserve their source dtype; arithmetic promotes to f32
if any floating operand is f32. Constants are explicitly f32, without weak
scalar typing. Every BF16 arithmetic result rounds once to its storage dtype.
This is an explicit graph API, not a Torch autocast policy.

Autograd converts each incoming contribution to its primal's dtype before
accumulation. A shared BF16 value with two distinct f32 promotions therefore
narrows the two contributions separately, sums them in BF16, and promotes the
result on the way to an f32 master. Separate casts of the same master instead
meet in f32 at that master. Tests use BF16 halfway values that distinguish
these rules. The gradient seed also has the scalar loss's logical dtype.

Expression rewriting preserves graphs containing casts, including cast sharing.
Gradient pruning preserves forward cast identities. The existing split-K pass
skips BF16 contractions: ordinary BF16 partials would round before the sum.
Supporting split BF16 contractions requires explicit f32 partial storage; the
complete-PPO report records the tested split-K experiment separately.

The CPU executor provides a semantic oracle by rounding BF16 logical values
inside f32 host vectors. The homogeneous CUDA executor rejects mixed casts with
an actionable error. Mixed execution must use `MixedExecutor` explicitly.

## CUDA execution

The fixed-shape owner compiles generated Tile IR/PTX programs, retains every
buffer/function through capture, and synchronizes its private stream before
destruction. Source uploads validate all shapes before changing device values.

Constructor warmup uploads the initial unbound parameters. Each subsequent
`upload` or `upload_with_indices` refreshes only parameters whose shared storage
revision changed. The cache is local to each executor's pinned source nodes.
Host writes and resident optimizer updates both advance the revision. A failed
feed leaves the old revision in place so a retry still sees pending changes.
Dynamic feeds are always copied. Resident bindings follow their existing
device refresh path. Call upload before run to observe new parameter values.

Each run refreshes casts from current f32 sources. Uploads, readbacks and
compilation are outside replay and event timing. Identity casts of an already
matching storage dtype alias their source; narrowing followed by promotion
retains its rounding. Casts through virtual views materialize directly into
the destination dtype in one kernel. Promotion can instead alias the narrowed
storage and use typed loads into f32 registers; it introduces no further rounding.

Contiguous f32 regions use the existing fusion planner. Values with consumers
outside a region become explicit sinks, retaining saved forward intermediates
for backward. BF16 arithmetic boundaries separate programs, so f32 fusion
cannot erase their rounding. `new_unfused` provides a diagnostic comparator;
`new_fused_f32` uses the existing whole-graph f32 planner for a fair baseline.
Only materialized nodes and virtual views of retained storage are readable.

Supported arithmetic includes unary/binary operations, matmul, reductions,
comparison/mask, narrow, concat, exact-index embedding/scatter and indexed loss,
plus reshape/flatten/transpose/permute/broadcast views. Integer bindings remain
u32 throughout mixed execution. Scatter destinations reset on every run,
including replay. Feed validation completes before any source changes.

`linear_bf16(weight, bias)` retains an atomic graph linear operator. Its input,
weight and bias narrow to BF16; GEMM accumulates and adds bias in f32, then stores
BF16 once. This differs from separately rounded BF16 GEMM followed by bias.
Autograd generates both contraction derivatives and the bias sum, preserving
the primal cast and accumulation rules. CPU execution rounds only at the final
linear boundary too.

`ResidentAdam::mixed_executor` and `accumulate_mixed` connect graph gradients to
the existing f32 master/accumulation/clipping/Adam owner. Master publications
refresh stable graph bindings on-device. BF16 boundaries promote directly into
f32 gradient accumulation registers. Immutable constants upload once; metrics
readbacks cache their generated copy kernels. No weights, gradients or moments
are downloaded during ordinary updates.

The resident constructor also reuses temporary allocations by their complete
captured-kernel live ranges, with strict separation by dtype. Every kernel's
inputs and outputs overlap at that step; reuse starts only after the previous
last use. Sources and all graph sinks remain pinned. Consequently this private
training owner retains readable sinks rather than arbitrary dead intermediates.
Standalone `MixedExecutor::new` retains intermediate readback behavior. Allocation
reuse currently happens after compilation allocations, so retained payload
savings do not establish a lower startup peak or a batch-capacity limit.

All programs use generated Tile IR/PTX. A fixed-binding reshape that requires
materialization must emit a real copy: its homogeneous executor diagnostic kernel
is intentionally empty because that executor performs a device copy separately.
The mixed regression test covers the backward shape that exposed this bug.

## Profile and validation

The following standalone results describe the earlier revision preserved in the
evidence, before complete PPO integration and typed promotion loads.

The [raw evidence](benchmarks/training-parity/mixed-graph.json) retains all
240 samples per path, oracle errors, GPU state, worker hashes, and trace
attribution. The graph is two bias-free projections, SiLU, a nonuniform f32
scalar objective, and graph-generated gradients for input and both weights.
The f32 reference uses whole-graph fusion and current eligible split-K
gradients. The same external forty-five training process occupied the GPU;
these are conditional contended measurements.

| Shape: rows × input → hidden → output | Fused f32 median | Mixed median | Median paired speed ratio |
| --- | ---: | ---: | ---: |
| 4096 × 683 → 256 → 683 | 2248.26 µs | 1658.24 µs | 1.358× |
| 512 × 683 → 256 → 683 | 184.19 µs | 135.29 µs | 1.361× |
| 33 × 65 → 35 → 17 | 21.63 µs | 25.47 µs | 0.850× |

All four paths run in one process, with every permutation of execution order
balanced over 240 samples. Every private-stream warmup is fenced before
timing. CUDA events cover eight complete executions per sample, including
all casts, both projections, SiLU, objective reductions and backward. Upload,
readback and optimizer time are excluded. BF16 wins 207/240 large and 240/240
512-row comparisons; the tiny graph should retain f32. These subgraph results
do not establish a complete PPO update speedup.

Profiling drove the f32-region fusion change. Before it, the large mixed graph
was roughly tied with fused f32. A separate node-level Nsight trace attributed
32% of mixed kernel time to pointwise/view work, 14% to casts, and 52% to GEMM.
Fusing f32 regions reduced the mixed graph from 56 to 23 kernels, and its
retained allocation payload from 253.1 MB to 111.9 MB. The fused f32 comparator
retains 83.2 MB, so mixed execution currently uses more memory despite physical
BF16 storage. The paired fusion gain is 1.363× at 4096 rows and 1.283× at 512.

The final trace independently verifies 23 mixed kernels and six programs with
native BF16 MMA instructions for the large case. Pointwise/view work falls to
about 5% of its captured kernel time; GEMM is now 69%, casts 19%, and reductions
8%. Both traces verify 33 launches per graph (validation, eight warmups and 24
timed calls), with every timed call after the final owner's warmup fence.
Kernel sums and CUDA-event durations remain separate measurements.

Native timings finish before importing Torch. Default CUDA autocast forward
and all three gradients pass the existing primitive sanity thresholds:
normalized maximum 2e-5 for f32 and 1/128 for BF16. The largest BF16 normalized
maximum is 0.007463. Torch's BF16 reduced-precision reduction setting is
recorded and unchanged. These thresholds are not model/PPO acceptance criteria;
full loss feedback, clipping, resident Adam and policy calibration remain open.

Validation also passes 198 CPU and 407 CUDA-required all-feature tests, both
build configurations, all-target/all-feature Clippy, formatting and doc tests.

The evidence also retains a rejected ReLU experiment. Its small f32 forward
errors and much larger gradient errors are consistent with sensitivity near
ReLU's derivative discontinuity; the exact cause still needs a dedicated
diagnosis. Default BF16 cuBLAS comparisons also failed gradient checks. It is
not used as accepted parity evidence. The SiLU fixture follows forty-five's
continuous activation and passed without changing either tolerance.

Reproduce with:

```bash
cargo build --release --features cuda --example mixed_graph_probe
python3 \
  ../tnsr-research/integrations/forty_five/profile_mixed_graph.py \
  --worker target/release/examples/mixed_graph_probe \
  --output target/forty_five_mixed_graph/reproduce
```

The standalone subgraph measurements above predate complete PPO integration.
They remain subgraph evidence and must not be used as full-update speedup claims.
See [the complete update report](training-mixed-ppo.md) for actual model losses,
named gradients, resident optimizer state and end-to-end timing.

Indexed cross-entropy with BF16-backed logits promoted to FP32 uses the ordered
row kernels through typed FP32 loads. Loss outputs and upstream gradients stay
FP32, and exact integer targets retain their representation. The backward row
kernel preserves the original generic kernel's arithmetic bit for bit while
sharing each row's normalization work across its output columns.
