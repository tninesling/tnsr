# FP8 scaling and diagnostics on CPU

Use `tnsr::compiler::fp8::execute_with_scaling` to compare current and
delayed per-tensor calibration on a fixed training graph. It uses the
[FP8 training plan](fp8-training.md) for forward products and their
gradients. The ordinary `execute` and `execute_with_indices` functions
continue to calibrate from each current sample.

Create one `ScaleState` outside the training loop. Use `ScaleState::dynamic()`
to collect a baseline or `ScaleState::delayed(4)?` to use the largest peak
from the previous four successful executions. The first execution uses
current calibration. The window counts graph executions, so four
microbatches count as four samples even with one optimizer update.

```rust
use tnsr::compiler::fp8::{ScaleState, execute_with_scaling};

let mut scales = ScaleState::delayed(4)?;
for (feeds, indices) in batches {
    let (_, records) =
        execute_with_scaling(&mut cpu, &graph, feeds, indices, &mut scales)?;
    for record in records {
        let m = record.metrics;
        println!(
            "{:?} {:?} scale={} peak={} clipped={} underflow={} total={}",
            record.source, m.config.format(), m.config.scale(), m.amax,
            m.saturated, m.rounded_to_zero, m.count
        );
    }
    // Read loss and gradients from cpu and apply the optimizer as usual.
}
```

Each source gets a separate history for each FP8 format. Transposes and
activation checkpoint recomputations reuse the scale chosen on the first
read of that source during the execution. A cast establishes a distinct
source. Each record counts the source once even if it is read repeatedly.

- `amax` is the largest absolute value in the current sample.
- `saturated` counts magnitudes exceeding the largest finite code after
  division by the chosen scale. Rounding up to that code alone does not
  count as saturation. Even dynamic calibration can yield a small nonzero
  count when FP32 division rounds the scale down and the scaled peak
  sits just above the finite limit.
- `rounded_to_zero` counts nonzero inputs encoded as positive or negative
  zero. Exact zeros are excluded.
- Divide the sum of each counter by the sum of `count` for a rate across
  tensors. Track E4M3 and E5M2 separately.

A delayed scale can clip a sudden spike, then round small values to zero
while the spike remains in the window. See the [CPU quality comparison](optimizer-quality.md)
for held-out loss and counters on a small decoder.

## Replaying an experiment

Serialize `ScaleState` with Serde at the same step as weights and
optimizer state. Peak values are serialized as exact FP32 bits. Recreate
the same graph, then restore the state before the next execution. Keys use
graph node indices, operand shapes and formats. A change to those keys
fails execution. The caller must still verify model and graph identity,
since different computations can use the same indices and shapes.

An execution error leaves scale history unchanged. A successful execution
advances the history before the optimizer runs. To retry failed optimizer
updates, keep a clone of the prior state until the update succeeds. Use
separate state for validation graphs and each sequence-length bucket.

This API runs on CPU. The CUDA trainer uses current calibration and its
checkpoint format remains unchanged.

```sh
cargo test -p tnsr-compiler --lib fp8::scaling
cargo test -p tnsr-training --lib fp8
```
