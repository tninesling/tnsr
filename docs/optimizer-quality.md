# CPU comparison of FP8 training and packed Adam

Run the [decoder experiment](../tests/optimizer_quality.rs) from the workspace
root. It is opt-in because it trains twelve models. Each JSON line contains
one run, including the training loss before each update.

```sh
RAYON_NUM_THREADS=2 cargo test --locked -p tnsr --test optimizer_quality -- --ignored --nocapture
```

## Experiment

- The rotary decoder has 43,200 trainable parameters in one layer, two
  attention heads, width 64, hidden width 128 and 32 tied input/output tokens.
  Initialization seeds are 42 and 123. Every configuration starts from the
  same weights for a given seed.
- Each row alternates random keys in 0 through 15 with the corresponding
  value `16 + (7 * key + 3) % 16`. Half the next tokens are predictable.
  The other half are independent random keys. The data generator uses
  `StdRng` with seed 20261224. It draws 32 training rows and four disjoint
  validation rows. Each row contributes 32 equally weighted predictions.
- Each run takes one pass through the 1,024 training targets in order, with
  one Adam step per row. Both optimizers use learning rate 0.001, betas
  0.9 and 0.999, epsilon 1e-8, zero decay and global gradient clipping at 1.
  The [packed optimizer](resident-training.md#8-bit-optimizer-state) rounds
  the updated moments after computing each FP32 weight update.
- The baseline uses BF16 compute rounding. The other runs simulate
  [FP8 training](fp8-training.md) for eligible forward and backward matrix
  products on the same graph. Dynamic scales use current operand peaks.
  Delayed scales use each operand's largest peak over the previous four
  updates after calibrating the first update dynamically.
- Every model uses the same BF16 validation path before and after training.
  This compares the learned weights without varying inference precision.
  Validation does not update the scale histories or optimizer state.

## Results

Validation losses are mean negative log likelihoods in nats per target,
over 128 held-out predictions per seed. Before training, loss was 4.266852
for seed 42 and 4.360946 for seed 123. The last two columns show the largest
pre-clipping gradient norm and absolute post-update weight across both seeds.

| Training compute | Moment bits | Seed 42 | Seed 123 | Mean | Peak gradient norm | Peak absolute weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 32 | 2.602577 | 2.552061 | 2.577319 | 7.4844 | 1.0270 |
| BF16 | 8 | 2.602024 | 2.551742 | 2.576883 | 7.4844 | 1.0270 |
| FP8 dynamic | 32 | 2.607241 | 2.560620 | 2.583930 | 7.5312 | 1.0271 |
| FP8 dynamic | 8 | 2.611955 | 2.563737 | 2.587846 | 7.5276 | 1.0270 |
| FP8 delayed | 32 | 2.615261 | 2.566331 | 2.590796 | 7.5104 | 1.0271 |
| FP8 delayed | 8 | 2.615896 | 2.566697 | 2.591296 | 7.5104 | 1.0276 |

Dense moments used 345,600 bytes. Packed moments used 87,768 bytes including
scale factors and padding, a 74.6% reduction. These counts exclude FP32 master
weights, gradients, allocator overhead and temporary update buffers. The CPU
experiment tracks one persistent copy of the moments. The CUDA trainer also
stages the next copy.

## Scale diagnostics

Counts below sum both seeds. Each graph run counts a logical operand once per
format, even when reused by another projection. E4M3 encodes forward operands
and E5M2 encodes upstream gradients. A saturation counts an absolute value
divided by the chosen scale that exceeds the format's finite maximum. FP32
rounding can put a peak just past this boundary even with current-sample
calibration. Zero counts include only nonzero inputs rounded to zero.

| Training compute | Moment bits | E4M3 values | E4M3 saturated | E4M3 to zero | E5M2 values | E5M2 saturated | E5M2 to zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 dynamic | 32 | 3,670,016 | 83 | 76 | 1,245,184 | 125 | 0 |
| FP8 dynamic | 8 | 3,670,016 | 84 | 76 | 1,245,184 | 130 | 0 |
| FP8 delayed | 32 | 3,670,016 | 651 | 74 | 1,245,184 | 145 | 0 |
| FP8 delayed | 8 | 3,670,016 | 631 | 90 | 1,245,184 | 152 | 0 |

## Interpretation

All twelve runs improved held-out loss. Training losses, gradients and
weights stayed finite across 384 updates. Every update triggered clipping.
Packing changed mean held-out loss by less than 0.004 nats per target
within each compute mode. Delayed scaling increased E4M3 saturation in
both optimizer configurations. Current-sample FP8 scaling had slightly
lower mean validation loss here.

These are short synthetic runs with two initialization seeds and a shared
evaluation set. They exercise convergence and numerical stability on CPU.
The [RTX 4080 comparison](fp8-training.md#rtx-4080-results) measures fused
CUDA updates, throughput and peak allocator use. A real corpus with
independent validation data is still needed to assess model quality.
