# Scaling Rust agent training on a 16 GiB card

The most promising capacity change is fused packed AdamW. At 500M and
1,024 positions with per-block checkpointing it brings the BF16 plan from
17.10 to 11.58 GiB. Try that shape after validating the 126M trainer.
FP8 merits a separate speed comparison. Dynamic FP8 still retains master
weights and adds packing workspace. Keeping weights packed across eight
microbatches could avoid 4,242 scheduled launches per 500M update. That
count assumes one cold pass followed by seven hits on identical masters.

## Measured 250M training at 8,192 positions

The RTX 4080 completed six synthetic updates at 248,026,112 parameters
with one sequence per update, BF16 computation, fused packed AdamW and
one checkpoint per block. Of the 18 layers, 14 used a 512-position window
and four used full attention. All 18 streaming pairs and SwiGLU pairs
were recognized. The input has a masked first quarter. The rate below
counts positions, including masked ones. The memory columns use the
CUDA pool high-water marks over the full process.

| Policy | Used MiB | Reserved MiB | Median positions/s, updates 3–6 |
|---|---:|---:|---:|
| Retain attention, dense projection | 11,715 | 11,808 | 12,039 |
| Replay attention, 1,024-position projection chunks | 9,381 | 9,408 | 10,695 |

The baseline streaming estimate was 20.25 GiB. It conservatively charges
views and omits some fusion and allocation reuse. Use measured device
peaks to decide whether a configuration fits. Leave room for the CUDA
context, validation, other applications and allocator variation.

```sh
cargo build --locked --release --features cuda --example rotary_decoder_probe
probe=target/release/examples/rotary_decoder_probe
set -- 8192 --model 250m --agent-loss --streaming-swiglu --window 512 \
  --global-every 4 --checkpoint-blocks 1 --fused-packed-adamw --steps 6
"$probe" "$@"
"$probe" "$@" --replay-attention --logit-chunk-size 1024
```

Use `--plan-only` on either invocation for a host check. The two memory
controls are independent. Attention replay rebuilds Q/K/V and the
streaming output during backward. Both forwards suppress quadratic
score tensors. Loss chunking splits positions after the last decoder
layer and replays the vocabulary projection in backward. It keeps the
original attention context, masking and update-wide loss denominator.
The probe requires `--agent-loss` for chunking. At most 16 chunks can
be unrolled per microbatch. A smaller bucket can still use a single
dense projection. Different BF16 accumulation orders can change gradients.

## What fits on paper

These are **CPU estimates in GiB** for one resident optimizer and one
sequence bucket. All columns use fused packed AdamW, streaming attention,
fused SwiGLU and one row per microbatch. A block interval of one means
recomputing inside each block. See [all 18 plans](benchmarks/agent-schedule-plans.json)
for two-row cases, alternative intervals, FP8 projection counts including
recomputation, and dense AdamW controls.

| Model | Context | Block interval | BF16 | FP8 | FP8 with cached weights |
| --- | ---: | ---: | ---: | ---: | ---: |
| 126M | 1,024 | off | 5.07 | 5.10 | 5.33 |
| 250M | 4,096 | 1 | 12.21 | 12.47 | 12.81 |
| 350M | 2,048 | 1 | 11.04 | 11.30 | 11.78 |
| 350M | 3,072 | 1 | 13.59 | 13.89 | 14.37 |
| 350M | 4,096 | 2 | 15.96 | 16.33 | 16.79 |
| 500M | 1,024 | 1 | 11.58 | 11.88 | 12.56 |
| 500M | 1,536 | 1 | 13.19 | 13.51 | 14.19 |
| 500M | 2,048 | 1 | 14.80 | 15.15 | 15.83 |

The optional `500m` preset has 496,825,600 parameters in 24 layers with
20 heads, width 1,280, SwiGLU hidden width 3,456 and a tied 16,384-token
vocabulary. All projection widths are divisible by 32. It shares the
agent's decoder and checkpoint format.

The probe still reports the original graph plan in `estimated_bytes` and
uses it for the existing budget check. The second estimate,
`streaming_estimated_bytes`, uses the actual closed attention pairs,
suppresses their internal matrices, extends input lifetimes, and publishes
all three gradients together. It reserves three FP32 statistics per row
and a possible BF16 V copy through backward. Other views are charged as
materialized. The table adds the resulting graph peak to the same master,
gradient, moment and scratch bytes as the original plan. The streaming
graph component is shared across precision and optimizer settings at each
shape. FP8 packing and cache space are in scratch.

Other fusions can reduce use. CUDA graph capture, allocator slack, tuning
scratch and other processes can increase it. For initial screening allow
at least 2 GiB of headroom and check actual free memory before testing.
There is little margin at 350M/4K or 500M/2K.

## Reproduce the comparison

Build the release binaries and run the host planner. The commands use
the 126M agent's 512-token local window with every fourth layer global.
The synthetic objective masks the first quarter of each lane and normalizes
over all supervised targets in the update. Each step repeats the same
ordered data. It excludes corpus parsing and validation.

```sh
cargo build --release --locked --features cuda,fusion --example rotary_decoder_probe
cargo build --manifest-path ../rust-agent/Cargo.toml --release --locked --features cuda,fusion --example rust_agent
tool=../tnsr-research/integrations/transformer_bench/compare_rotary.py
python3 "$tool" --agent --plan-only --model 126m --sequence 1024 --accumulations 8 --fp8-weight-cache
python3 "$tool" --agent --plan-only --model 500m --sequence 1024 --accumulations 8 \
  --checkpoint-blocks 1 --fused-only --fp8-weight-cache
```

To reproduce any other row, use its model, sequence, microbatch rows and
accumulations. Omit the checkpoint option for a null interval. Omit the
weight cache with one accumulation. Compare `streaming_estimated_mib` in
the driver output. The unadjusted estimates remain available separately.

### Device checks for the next exclusive GPU turn

Start with the [300-candidate sweep](compiler-kernel-inventory.md#benchmarking-the-discovered-gemms)
and the [paired training checks](compiler-kernel-inventory.md#reusing-measured-schedules).
After confirming the GPU is idle, use the shared GPU lock for each experiment.
Use a fresh cache directory to distinguish initial search from reuse.

```sh
(cd ../rust-agent && flock -n "$GPU_LOCK" python3 -m integrations.rust_agent.qualify target/release/examples/rust_agent --native-fp8)
export TNSR_AUTOTUNE_CACHE_DIR="$(mktemp -d target/agent-tuning.XXXXXX)"
flock -n "$GPU_LOCK" python3 "$tool" --gpu --agent --model 126m --sequence 1024 \
  --accumulations 8 --fp8-weight-cache --autotune-matmuls --steps 12 --warmup 2
```

The driver runs the tuned BF16 fused case twice in separate processes
when the cache directory is set. Compare setup time, disk hits, installed
replacements and median positions/s. Check loss and norm deltas against
untuned BF16. Repeat with two rows and four accumulations for the same
8,192 positions per update. For FP8, compare both weight-cache modes
to BF16 using the same optimizer. Repeat close results in reverse order.
[Earlier device results](fp8-training.md#rtx-4080-results) used much
shorter 128-position microbatches.

For a capacity check, start with one BF16 update at 500M before running
the matched FP8 comparison above with the 500M planner options and
`--gpu` in place of `--plan-only`. Inspect peak reserved memory first.

```sh
flock -n "$GPU_LOCK" target/release/examples/rotary_decoder_probe 1024 --model 500m \
  --agent-loss --window 512 --global-every 4 --streaming-swiglu --checkpoint-blocks 1 \
  --fused-packed-adamw --accumulations 8 --steps 1
```

Before selecting a longer run, compare held-out Rust loss, compile rate
and supervised targets per second on the same real-data prefix. Use
fresh output directories, the same initialization and a fixed validation
split. Compare quality at equal targets and equal wall time. The probe
alone cannot establish convergence or the value of scaling up.
