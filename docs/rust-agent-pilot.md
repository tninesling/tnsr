# First local Rust pilot

**Result, 2026-12-17.** The 126M decoder learned from real Rust on a
single RTX 4080. After one small pass it roughly matched a token frequency
model on held-out crates. A bigram model still scored substantially better.
Keep the longer training run on hold until a larger pilot demonstrates
better prediction of unseen code.

## What the checks establish

A separate one-layer model (width 64, 512-token vocabulary) repeatedly
trained on a single 64-position Router infill row. Its pre-update loss
fell from 6.28506 to 0.00016 over 1,024 updates. Greedy generation from
the prefix and suffix recovered all 19 missing tokens (56 bytes). This
checks masking, optimization and decoding on a memorized example. The
generator received the answer length as its budget. EOS timing was untested.

The two full-model runs started independently from seed 42. Each used the
same 16,384-entry byte BPE fitted only on training documents, 1,024 positions,
149 AdamW updates of two rows each and the [pilot schedule](rust-coding-agent.md#training-recipe-to-test).
Training covered 204,472 supervised targets, including 98,193 from Router
and 106,279 from eight dependency families. Validation used 163,721 targets
from seven separate dependency families. One family (Axum) accounts for
55% of validation targets. The corpus was limited to Rust, selected by a
per-source byte cap and local cache availability. Router history after
the [training cutoff](../integrations/rust_agent/router-split.json) stayed out
of the experiment. No agent task success rate was measured.

### Held-out cross-entropy

Lower is better. Values are natural-log loss per supervised target,
including EOS. The overall mean weights each target equally.

| Model | All 163,721 | Next-token 150,778 | Infill 12,943 |
|---|---:|---:|---:|
| 126M at initialization | 9.7501 | 9.7511 | 9.7378 |
| 126M, original order | 8.7264 | 8.7219 | 8.7784 |
| 126M, balanced pairs | 8.7005 | 8.6969 | 8.7420 |
| Unigram | 8.7008 | 8.6982 | 8.7307 |
| Bigram | 8.0405 | 8.0413 | 8.0307 |

The [frequency baselines](../integrations/rust_agent/baseline.py) count
only training targets selected by the same loss mask. Unigram counts receive
0.1 smoothing per ID. Bigram predictions interpolate the conditional counts
with that unigram estimate using one backoff count per distinct successor.
The full validation split was scored at initialization and after the update
pass. Both runs had identical starting losses.

### Batching and throughput

The original order produced 12–2,048 targets per update. Pairing rows with
the fewest targets with those with the most reduced the range to 1,026–1,725.
The tokenizer, provenance and validation files matched byte for byte. Sorting
the training files produced identical rows. The comparison changes both
order and grouping, including the token count at each schedule step.
A difference of 0.026 nats in one seed is weak evidence for choosing an order.

Each pass computed 361,472 positions across 353 independent segments.
104,978 positions (29%) were padding and 52,022 were masked prompt positions.
The original pass took 22.57 seconds of training time, about 9,061 supervised
targets/s or 16,018 processed positions/s. Balanced pairs took 22.39 seconds.
These timings exclude setup, checkpoints and validation. Each validation
sweep took about 16 seconds because the current graph also computes gradients.

Next, freeze the tokenizer and validation examples, expand the selection of
training families and compare against baselines refit on the expanded data.
Track both objectives and measure multiple seeds. For throughput, profile
length bucketing and forward-only validation before projecting a longer run.

## Reproducing the checks

Use fresh output directories. Keep the pinned Router clone and cached
crate versions fixed. The example paths assume the same local cache that
provided 178 of 817 reachable registry packages. Check actual row counts
with `inspect` if the inventory differs.

```bash
cargo build --release --features cuda --example rust_agent
agent=target/release/examples/rust_agent
python3 -m integrations.rust_agent.corpus --router "${ROUTER_REPO:-../router}" \
  --output data/small --max-bytes 24576 --sequence 64 --vocab-size 512 --validation-percent 20
python3 -m integrations.rust_agent.overfit "$agent" data/small data/repeat --row train-29 --steps 1024

for variant in original balanced; do
  extra=()
  if [[ $variant == balanced ]]; then extra=(--balance-rows 2); fi
  dataset=data/pilot-$variant
  run=data/run-$variant
  python3 -m integrations.rust_agent.corpus --router "${ROUTER_REPO:-../router}" \
    --output "$dataset" --max-bytes 1048576 --fit-bytes 2097152 --sequence 1024 \
    --vocab-size 16384 --validation-percent 20 "${extra[@]}"
  "$agent" inspect "$dataset"
  python3 -m integrations.rust_agent.baseline "$dataset"
  "$agent" train "$dataset" "$run" --full --steps 149 --rows-per-update 2 \
    --validate-initial --validation-rows 219 --metrics "$run/metrics.jsonl"
done
```
