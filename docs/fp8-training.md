# Native FP8 training

The experimental `--native-fp8` flag opts the rotary decoder into dynamic
FP8 training. The same choice is available through
`tnsr::training::MixedOptions { native_fp8: true, ..Default::default() }`
with the CUDA feature. The default trainer keeps its existing precision.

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
It recalculates them on every execution, including after optimizer
publication. Forward-only validation uses self-contained launches so it
can skip gradient kernels. Inspect `executor.info().fp8` for actual
projection, calibration, packing and reuse counts.

The [scaled FP8 guide](fp8.md) describes the conversion rules.
`tnsr::training::fp8::ScaleHistory` supports CPU experiments with delayed
scales, saturation counts and exact peak-history serialization. CUDA
training uses current scales only. It needs no history in a checkpoint.
The Rust trainer records `dynamic_e4m3_e5m2_v1` in optimizer metadata
only for enabled runs. Resume requires the same option. To switch
precision intentionally use a new output directory and `--init-from`,
which starts a fresh optimizer and schedule.

## Combine FP8 compute with 8-bit optimizer state

Pass both `--native-fp8` and `--packed-moments` to the decoder probe or
`rust_agent train`. Repeat both flags on a training resume. Optimizer
state uses blockwise integers independently of the FP8 projection formats.
The [resident training guide](resident-training.md#8-bit-optimizer-state)
covers the encoding and memory tradeoff.

At 128 positions, the 32M plan below estimates 496 MiB of FP32 moments
or 126 MiB of packed moments, counting both current and staged buffers.
The packed optimizer also requires 128 MiB of extra shared workspace.
The total logical estimate drops from 1,136 MiB to 894 MiB. Run the plan
twice, adding `--packed-moments` on the second pass, to compare settings.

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
Held-out quality and CUDA speed remain unmeasured.

## Hardware verification

Run the ignored tests when the GPU is free. They check native conversion,
calibration, projection numerics, training gradients, CUDA graph replay,
forward-only validation and cold restart with dense and packed Adam moments.

```sh
cargo test -p tnsr-cuda --features cuda,fusion --lib fp8 -- --ignored --test-threads=1
cargo run --release --example rotary_decoder_probe --features cuda,fusion -- \
  128 --model 32m --streaming-swiglu --steps 10
cargo run --release --example rotary_decoder_probe --features cuda,fusion -- \
  128 --model 32m --streaming-swiglu --steps 10 --native-fp8
cargo run --release --example rotary_decoder_probe --features cuda,fusion -- \
  128 --model 32m --streaming-swiglu --steps 10 --native-fp8 --packed-moments
```

Compare steady-state tokens per second, pool high-water marks, loss and
gradient norms with the same shape, seed and optimizer settings. For a
real-data pilot, add `--native-fp8` to `rust_agent train` and use separate
fresh output directories for the BF16 and FP8 runs. Compare validation
loss at equal supervised-token counts before changing defaults.
