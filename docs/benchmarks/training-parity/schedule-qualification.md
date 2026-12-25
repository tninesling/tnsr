# GPU schedule qualification on SM 8.9

**The biggest wins came from matrix multiplication.** All eight workloads
picked the same fastest schedule in two independent sweeps. The next
experiment should compare complete training steps using those eight
choices, then measure the incremental effect of changing softmax.

The measurements below are warmed CUDA graph timings on one RTX 4080.
Each speedup is the median of incumbent time divided by candidate time
within the same round. Times in microseconds come from the first sweep.
The repeat column evaluates that same candidate in the second sweep.
These measurements cover individual kernels and exclude compilation,
host transfers, optimizer work and other training costs.

## BF16 matrix multiplication

The [prepared runner](../../../benches/gemm-discovery.sh) at `1d71295`
evaluated 162 schedules per sweep with 48 rounds of eight launches.
All 162 matched their incumbent over the full BF16 output in both runs.
The runner also checked sampled incumbent dots against a CPU reference.
Weight-gradient timings include four split-K partitions and exclude the
subsequent reduction. Candidate IDs refer to the frozen plan. Shape
columns follow the runner's M, K, N convention.

| Workload | M × K × N | Plan rank, original → fastest | Original µs | Fastest µs | Speedup | Repeat |
|---|---|---:|---:|---:|---:|---:|
| down-forward | 4096 × 683 × 256 | 01 → 05 | 114.30 | 68.61 | 1.665× | 1.665× |
| down-wgrad | 683 × 4096 × 256 | 07 → 17 | 162.04 | 109.18 | 1.484× | 1.484× |
| gate-forward | 4096 × 256 × 683 | 01 → 05 | 107.39 | 35.77 | 3.001× | 3.000× |
| gate-input-grad | 4096 × 683 × 256 | 01 → 11 | 92.67 | 44.65 | 2.077× | 2.077× |
| gate-wgrad | 256 × 4096 × 683 | 07 → 17 | 161.54 | 79.87 | 2.023× | 2.025× |
| qkv-forward | 4096 × 256 × 768 | 01 → 05 | 116.85 | 40.06 | 2.917× | 2.919× |
| qkv-input-grad | 4096 × 768 × 256 | 01 → 05 | 101.42 | 31.35 | 3.237× | 3.240× |
| qkv-wgrad | 256 × 4096 × 768 | 07 → 05 | 178.75 | 39.94 | 4.469× | 4.469× |

A cutoff at the first four candidates would have missed every winner.
The two repeats contain the same eight workloads. Keep both runs of each
workload together when evaluating a ranking model.

## Row schedules

The [row tests](../../../crates/tnsr-cuda/src/ptx/row_tuning.rs) checked
87 configurations across 16 cases twice. Each test compares every output
byte on two deterministic feeds before capturing graphs. The timing phase
uses 40 rounds of 16 launches with rotating and reversing order. The
attention fixture has 4,096 rows and a causal mask. LayerNorm and indexed
loss use 256 rows. LayerNorm backward uses BF16 incoming gradients and
the separate mean-term policy.

### Fastest warp candidate compared with the original block

| Operation | Width | Rows per block | Registers per thread, original → warp | Original µs | Warp µs | Speedup | Repeat |
|---|---:|---:|---:|---:|---:|---:|---:|
| Softmax forward | 512 | 2 | 32 → 102 | 11.136 | 9.969 | 1.12× | 1.12× |
| Softmax backward | 512 | 1 | 21 → 92 | 6.838 | 5.056 | 1.35× | 1.34× |
| LayerNorm forward | 512 | 2 | 38 → 88 | 2.368 | 3.328 | 0.71× | 0.71× |
| LayerNorm forward | 1024 | 1 | 56 → 167 | 3.123 | 5.760 | 0.54× | 0.54× |
| LayerNorm backward | 512 | 1 | 40 → 96 | 2.112 | 1.984 | 1.06× | 1.06× |
| LayerNorm backward | 1024 | 1 | 55 → 196 | 2.688 | 2.944 | 0.93× | 0.93× |

Softmax removed all 512 bytes of shared storage per block. Both directions
benefited at this shape. LayerNorm forward slowed down at both widths.
The register increase is a reason to profile occupancy before extending
warp selection to more shapes. For now retain the block schedule for
LayerNorm. A separate shift-by-row-maximum fixture covered a guarded
257-column tail and 512-column aligned FP32 vector loads. Four-wide loads
showed no consistent advantage over the best scalar warp schedule.

### Indexed cross-entropy

The generated tree parallelizes the maximum and preserves the serial
exponential sum. Both alternatives below use the original serial kernel
as the reference. The specialized cooperative kernel applies only to 4,096
columns. It stages exponentials in shared memory before the ordered sum.

| Pass | Logits | Width | Serial µs | Generated tree µs | Speedup | Repeat | Specialized µs | Specialized speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| backward | BF16 | 257 | 5.120 | 4.406 | 1.16× | 1.18× | — | — |
| backward | F32 | 257 | 5.056 | 4.280 | 1.18× | 1.18× | — | — |
| backward | BF16 | 4096 | 63.104 | 33.472 | 1.89× | 1.89× | 15.680 | 4.02× |
| backward | F32 | 4096 | 60.928 | 35.136 | 1.73× | 1.73× | 16.256 | 3.75× |
| forward | BF16 | 257 | 5.056 | 3.904 | 1.30× | 1.29× | — | — |
| forward | F32 | 257 | 4.800 | 3.840 | 1.25× | 1.25× | — | — |
| forward | BF16 | 4096 | 59.161 | 32.542 | 1.82× | 1.81× | 13.056 | 4.53× |
| forward | F32 | 4096 | 60.306 | 34.938 | 1.73× | 1.72× | 15.296 | 3.94× |

Initial GPU validation caught a forward mismatch at width 257. The generated
final addition forced a separate rounding step after multiplying the base-2
logarithm by ln(2). Matching the original contraction policy restored
bitwise agreement. Keep the specialized cooperative implementation for
4,096 columns until the compiler can stage exponentials as effectively.

## Reproduction

Follow the [GEMM preparation and lock instructions](../../compiler-kernel-inventory.md#benchmarking-the-discovered-gemms).
Run the following command while holding exclusive GPU access. Each
`ROW_RESULT` record includes raw times and compiled resource counts.

```sh
cargo test --locked -p tnsr-cuda --features cuda,decoder-test-support --lib -- \
  --ignored --test-threads=1 --nocapture qualify_gpu_rows_
```

## Complete decoder training steps

The [constructor-time tuner](../../compiler-kernel-inventory.md#measuring-schedules-during-mixed-executor-construction)
ran on the two-layer synthetic decoder with 4,096 tokens per step, using
a release build based on `fa4ffad`. Each comparison used four warmups
and 40 alternating pairs of synchronized forward, backward and Adam steps.
All 40 pairs favored the tuned executor in both comparisons. Gradient
norms, clipping scales and update numbers matched throughout. Loss,
gradients, parameters and Adam moments matched bitwise on the first and
last steps. See [all timings and decisions](decoder-autotune.json).

| Enabled search | Baseline → tuned setup | Baseline → tuned median step | Paired speedup | Extra setup recovered after |
|---|---:|---:|---:|---:|
| BF16 matmuls | 0.51 → 9.98 s | 7.899 → 7.724 ms | 1.023× | ~54,000 steps |
| BF16 matmuls and softmax | 0.49 → 10.78 s | 7.908 → 7.728 ms | 1.023× | ~57,000 steps |

The estimate divides additional setup time by the median paired step
saving. Startup varies with the driver compilation cache. These short
runs suggest similar gains from both settings. Matrix tuning alone is
the simpler choice for this workload. The isolated sweep above used
plain BF16 outputs and a different reference schedule. The actual
executor already applies layout and pipeline heuristics, uses fused
biases and writes FP32 split-K partials. End-to-end gains also depend
on how much time the model spends outside these kernels.
