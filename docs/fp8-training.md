# Native FP8 training

The experimental `--native-fp8` flag opts the rotary decoder into dynamic
FP8 training. The same choice is available through
`tnsr::training::MixedOptions { native_fp8: true, ..Default::default() }`
with the CUDA feature. The default trainer keeps its existing precision.

See the [Rust agent comparison](agent-schedule-study.md) for the weighted
training graph, streaming memory estimates and a matched GPU experiment
for BF16 scheduling and FP8 weight reuse.

## What the trainer runs

Autograd records the relationship between a rank-two matmul and its two
derivatives. The compiler validates the surviving edges after gradient
pruning and activation checkpointing. It selects the forward operation,
its checkpoint recomputation and the surviving derivatives together.

| Operation for Y = A × B | Left operand | Right operand |
| --- | --- | --- |
| Forward or recomputation | A in E4M3 | B in E4M3 |
| Input gradient | dY in E5M2 | Bᵀ in E4M3 |
| Right operand gradient | Aᵀ in E4M3 | dY in E5M2 |

For a weight matrix W stored as [N,K], B is Wᵀ. Autograd propagates
the last result through that transpose to W. Each matrix product uses
native FP8 MMA and FP32 accumulation. It applies both dequantization
scales and writes the graph's declared FP32 or BF16 result. This preserves
the existing precision of gradient joins, master parameters and optimizer
updates. Explicit BF16 boundaries still apply before FP8 packing.

The first implementation requires SM89 or newer. All three dimensions M,
N and K must be positive multiples of 32, since each becomes the inner
dimension in one of the three products. Batched attention, atomic
bias-fused linear operations, unaligned products and other ineligible
nodes follow their existing execution paths. A request with no eligible
products or an unsupported device fails during preparation.

Each operand uses its current absolute maximum and one FP32 scale.
The calibration reduction reads physical storage. The pack kernel folds
reshape, transpose, permutation or broadcast indexing directly into
FP32/BF16 loads. Reordering and repeating values preserve the maximum.
The executor reuses a scale across compatible views and reuses packed
bytes for the same value, orientation and format within a replay.
The default recalculates them on every execution. Forward-only validation
uses self-contained launches so it can skip gradient kernels. Inspect
`executor.info().fp8` for the full projection, calibration and pack counts.

The [scaled FP8 guide](fp8.md) describes the conversion rules.
The [CPU scaling guide](fp8-scaling.md) shows how to use
`tnsr::compiler::fp8::ScaleState` with a complete graph for delayed scaling,
saturation and underflow counts, and exact peak-history serialization.
For a single tensor use `tnsr::training::fp8::ScaleHistory`. CUDA training
uses current scales only. It needs no history in a checkpoint.
The Rust trainer records `dynamic_e4m3_e5m2_v1` in optimizer metadata
only for enabled runs. Resume requires the same option. To switch
precision intentionally use a new output directory and `--init-from`,
which starts a fresh optimizer and schedule.

## Reuse weight packs across microbatches

With `--native-fp8`, add `--fp8-weight-cache` to the probe or
`rust_agent train` when multiple microbatches share one optimizer step.
The corresponding API is `MixedOptions::fp8_weight_cache`. It requires a
resident optimizer, eligible parameter operands and no BF16 shadow bindings.

Each executor pins packed weight orientations, scales and calibration
partials. The first complete pass fills them. Later microbatches with
the same resident master versions skip these conversions, including
under CUDA graph replay. Forward-only validation can read a warm cache.
A partial pass cannot populate it. The executor recalibrates activations
and gradients on each execution and preserves BF16 cast boundaries.
Optimizer publication and explicit host edits replace master versions.
On refresh that change invalidates the cache even if CUDA reuses a prior
address. Refresh also checks versions when reactivating a sequence bucket.
The cache adds no checkpoint state and may be switched on or off on resume.

The plan includes `weight_cache_bytes` in the FP8 workspace. Reserve this
storage separately per sequence bucket. Captured graphs also take memory.
For one microbatch per update the cache usually adds memory without
avoiding conversions.

At 128 positions the 32M CPU plan below pins 62.5 MiB and estimates a
54.6 MiB increase in peak logical workspace after accounting for temporary
buffers it replaces. Each hit skips 82 packs and 41 calibration reductions
for a total of 205 scheduled kernel launches. Use `--plan-only` to inspect
these estimates. Compare the following runs when the GPU is free.

```sh
for cache in "" "--fp8-weight-cache"; do
  cargo run --release --example rotary_decoder_probe --features cuda,fusion -- \
    128 --model 32m --streaming-swiglu --native-fp8 --fused-packed-adamw \
    --accumulations 4 --steps 10 $cache
done
```

The probe sums gradients for repeated synthetic inputs before clipping.
Keep `--accumulations` equal across runs. Expect one miss followed by three
hits per successful update on this workload. Compare cumulative
`fp8_weight_cache_hits`, `fp8_weight_cache_misses`, kernel launches,
throughput, gradient norms, loss and peak memory. The gated CUDA tests
also vary inputs and exercise a cold restart with fused packed AdamW.

## Combine FP8 compute with 8-bit optimizer state

Pass both `--native-fp8` and `--packed-moments` to the decoder probe or
`rust_agent train`. Repeat both flags on a training resume. Optimizer
state uses blockwise integers independently of the FP8 projection formats.
The [resident training guide](resident-training.md#8-bit-optimizer-state)
covers the encoding and memory tradeoff.

For the fused path use `--fused-packed-adamw` instead of
`--packed-moments`. The [fused optimizer](resident-training.md#fused-packed-adamw-on-cuda)
keeps the FP32 moments in registers for the duration of the update.

The CPU planner produced the following estimates in MiB for one row
of 128 positions, streaming SwiGLU, native FP8 and no weight cache.
Totals include current and staged weights and moments.

| Decoder | Dense AdamW | Packed AdamW | Fused packed AdamW | Scratch saved by fusion |
| --- | ---: | ---: | ---: | ---: |
| 32M | 1,136.0 | 893.8 | 765.8 | 128 |
| 126M | 4,095.5 | 2,854.7 | 2,662.7 | 192 |

The 32M plan charges 496 MiB for dense moments and 126 MiB for either
packed mode. Persistent weight caching raises the fused plan to 820.4 MiB.
These are logical estimates. Use the device benchmarks to measure actual
pool use and throughput.

## CPU and offline verification

`tnsr::compiler::fp8::plan` returns eligible graph nodes, formats and
roles. `execute` and `execute_with_indices` in the same module simulate
the plan on a `SimpleExecutor<f32>`. They calibrate and multiply packed
operands while retaining the ordinary graph's loss and gradient sinks.
The CPU reference rejects nonfinite calibration inputs. GPU reductions
propagate a NaN scale for the trainer's finite checks.

```sh
cargo test --workspace fp8
cargo test -p tnsr --test fp8_training -- --nocapture
TNSR_PTXAS=/usr/local/cuda/bin/ptxas cargo test -p tnsr-cuda --features cuda,fusion --lib fp8
cargo run --example rotary_decoder_probe --features cuda,fusion -- \
  128 --model 32m --native-fp8 --streaming-swiglu --plan-only --budget-mib 2048
```

The last command builds the real graph on CPU and estimates logical
payload. The FP8 scratch estimate charges active cached operands and
all new packed words and reduction partials within one contraction.
Allocator fragmentation, captured graph memory and other device use
still require headroom. The plan alone cannot establish GPU fit.

The deterministic CPU smoke test uses a one-layer decoder, 32 training
positions and a repeated eight-token pattern. Initial BF16 loss was
4.8981. FP8 loss went from 4.9041 to 2.8675 after three SGD updates.
The first checkpointed feed-forward pass reproduced the loss and every
gradient exactly. With packed Adam, learning rate 0.001 and global norm
limit 1, FP8 loss went from 4.9041 to 2.3635 after three updates on the
same fixture. These runs check training mechanics on one repeated batch.
The [CPU comparison](optimizer-quality.md) reports held-out results from
twelve short synthetic runs with dynamic and delayed scaling. No device
throughput or production-corpus quality claim follows from those runs.

## Hardware verification

The [benchmark driver](https://github.com/tninesling/tnsr/blob/b3249e36d8a38f537a93fc091c937c2c8c7f406a/integrations/transformer_bench/compare_rotary.py)
previews its commands by default. With `--plan-only` it runs the CPU
planner for BF16 and FP8 with dense, packed and fused packed AdamW.

```sh
cargo build --release --example rotary_decoder_probe --features cuda,fusion
python3 ../tnsr-research/integrations/transformer_bench/compare_rotary.py --plan-only --model 32m
```

Run the ignored tests on an SM89 or newer GPU. They check native conversion,
calibration, projection numerics, training gradients, CUDA graph replay,
forward-only validation and cold restart with dense and packed Adam moments.

```sh
cargo test -p tnsr-cuda --features cuda,fusion --lib -- \
  fp8 packed_adamw quantized_codec_device_parity --ignored --test-threads=1
tool=../tnsr-research/integrations/transformer_bench/compare_rotary.py
python3 "$tool" --gpu --model 32m > target/adamw-32m.json
python3 "$tool" --gpu --model 32m --accumulations 4 --fp8-weight-cache > target/cache-32m.json
python3 "$tool" --gpu --model 126m --accumulations 4 --fp8-weight-cache > target/cache-126m.json
```

The driver discards two warmup steps from timing medians by default.
It keeps the full loss and norm traces and checks the cache counters.
Compare cached and uncached runs at the same accumulation count. Confirm
the cache preserves the trajectory. Check fused vs staged update drift
separately because division rounding differs.

Compare steady-state tokens per second, pool high-water marks, loss and
gradient norms with the same shape, seed and optimizer settings. For a
real-data pilot, add `--native-fp8` to `rust_agent train` and use separate
fresh output directories for the BF16 and FP8 runs. Compare validation
loss at equal supervised-token counts before changing defaults.

### RTX 4080 results

The device checks passed for dense, packed and cached fused cold restarts.
Direct CUDA and graph replay gave equal losses and gradients with both
versions of the weights. A few BF16 gradients differed from the serial
CPU reference by one BF16 step. The test checks each value and limits
relative L2 error per gradient tensor to 0.0005 for BF16 and 0.0001 for FP32.

The [32M](benchmarks/rotary-adamw-32m.json) and
[126M](benchmarks/rotary-adamw-126m.json) runs used four accumulations
of 128 positions per update on synthetic data. The table shows median
tokens/s over the last eight of ten steps and peak used pool memory in MiB.
The pool excludes memory outside the allocator. CPU build and test work
overlapped some runs, so small timing differences are inconclusive.

| Projection | AdamW | 32M tok/s | 32M MiB | 126M tok/s | 126M MiB |
|---|---|---:|---:|---:|---:|
| BF16 | Dense | 20,727 | 1,060 | 6,958 | 3,837 |
| BF16 | Packed | 19,545 | 818 | 6,278 | 2,597 |
| BF16 | Fused packed | 21,945 | 690 | 7,260 | 2,405 |
| FP8 | Dense | 18,415 | 1,081 | 6,312 | 3,925 |
| FP8 | Packed | 18,753 | 839 | 5,769 | 2,685 |
| FP8 | Fused packed | 20,112 | 711 | 6,514 | 2,493 |
| Cached FP8 | Dense | 19,677 | 1,126 | 7,045 | 4,093 |
| Cached FP8 | Packed | 18,472 | 883 | 6,349 | 2,852 |
| Cached FP8 | Fused packed | 20,212 | 755 | 7,256 | 2,660 |

Caching preserved all printed losses and gradient norms and removed
615 launches per update at 32M and 1,215 at 126M. At 126M it raised
fused throughput by 11.4% at a cost of 167 MiB. BF16 with fused packed
AdamW had the smallest peak pool use at both sizes.

Fused and staged updates use [different division modes](resident-training.md#fused-packed-adamw-on-cuda).
At 126M, the largest absolute loss difference between those modes was
0.00269 with BF16 and 0.08488 with FP8. The largest FP8 gradient norm
difference was 12.1504. All runs reduced training loss. These short runs
do not establish validation quality or justify switching optimizer modes
during a restart.
