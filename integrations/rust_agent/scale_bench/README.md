# Hybrid checkpoint scaling sweep

Measure each replay policy against the same optimizer, preset, sequence,
synthetic input, and seed. The default preview prints 48 cases. It starts
no processes. The sweep covers 126M, 250M and 350M at 1K, 2K, 4K and 8K.
Every fourth layer is global. Other layers use a 512-position window.
Each group starts with replay disabled, followed by FFN replay and block
intervals of one and two. Use separate outputs for AdamW and Muon.

From the repository root, use Python 3.11+ and fresh output directories.

```bash
python3 -m integrations.rust_agent.scale_bench
cargo build --locked --release --features cuda --example rotary_decoder_probe
probe="${CARGO_TARGET_DIR:-target}/release/examples/rotary_decoder_probe"
python3 -m integrations.rust_agent.scale_bench --probe "$probe" --models 126m --host-only --output data/scale-host
python3 -m unittest integrations.rust_agent.scale_bench.test_scale integrations.rust_agent.long_context.bench.test_bench
```

Host mode checks every requested graph, including the expected fusion and
local attention counts. It invokes only the trusted probe's `--plan-only`
path. A successful plan does not demonstrate device fit or parity.

## Host memory estimates

Use the built probe for one proposed microbatch, checkpoint policy and optimizer.
The budget and reserve are in MiB. The probe keeps these options on the host path.

```bash
"$probe" 1024 --model 126m --plan-only --streaming-swiglu --window 512 --global-every 4 \
  --microbatch-rows 2 --checkpoint-blocks 2 --packed-moments --budget-mib 16384 --reserve-mib 2048
```

`logical_plan` counts one executor's graph values in scheduled order, current
and staged FP32 master weights, gradient accumulation, current and staged
optimizer state, plus packed codec and Muon matrix scratch. The graph estimate
counts views as materialized and can overstate fused or streaming execution.
Allow extra headroom for reductions, runtime allocations, allocator slack,
other cached executors and other processes. Check actual peak usage separately.

For several alternatives, build a `tnsr_training::memory::TrainingFootprint`
for each graph after checkpoint selection. Pass them in preference order to
`MemoryBudget::select` to get the first candidate index within the estimate.
This API takes bytes. It never switches optimizer or precision automatically.

## Opt-in device measurement

Use only after the existing training queue has completed. Run the device
gradient tests separately before interpreting the results. For a shared
GPU, set TNSR_GPU_QUEUE to the existing handoff directory as described in
the [Muon notes](../muon/README.md). Each case takes one exclusive turn
through the same lock and releases it after the child exits. These commands
launch actual updates on physical GPU 0. No weights are persisted.

```bash
python3 -m integrations.rust_agent.scale_bench --probe "$probe" --run --output data/scale-adamw
python3 -m integrations.rust_agent.scale_bench --probe "$probe" --run --muon --output data/scale-muon
```

The guard starts with [historical dense pool measurements](../../../docs/rust-agent-scaling.md#hardware-sweep).
Unmeasured lengths extrapolate from the previous two lengths. It gives no
advance credit for optimizer or replay savings. Free memory must cover the
greater of the pool estimate plus 384 MiB outside the pool or the observed
baseline device increase, with an extra 1 GiB reserve. A larger measured
baseline pool raises the estimate. If the control is skipped, its replay
arms are skipped too. This deliberately leaves some potentially feasible
configurations untested. Sampling and estimates cannot prevent every OOM.

`results.jsonl` records status, per-step loss and gradient norm, median
positions/s after two warmups over ten timed updates, reserved and used pool
peaks, sampled total device memory, and replay savings. Every update must
match the control's loss and gradient norm at printed precision, including
warmups. A mismatch, invalid run or loss of the reserve stops the suite.
Inspect the associated logs before retrying in a new folder. Synthetic
throughput is separate from corpus target rate and held-out Rust quality.

## Block replay and packed state

The training command accepts one of `--checkpoint-ffn` or
`--checkpoint-blocks N`. The interval counts logical blocks, including
repeated layers. CUDA keeps streaming attention intact and recomputes other
block intermediates. The general graph API also supports full block replay
when fused attention is unnecessary. Neither option changes the saved model
architecture. The optimizer metadata locks the training policy on resume.

Add `--packed-moments` to the probe, this sweep, or the Rust trainer to
opt into 8-bit moments. The sweep uses AdamW unless passed `--muon`.
The trainer instead selects Muon with `--optimizer muon`. Run each choice
in a fresh directory. Compare against full precision at the same exposure
and wall time. Compression changes the optimizer trajectory. Replay parity
is checked within the same precision and optimizer only.

One scale per 256 entries and four codes per word cost 260 bytes per full
block instead of 1,024. Scratch covers the largest parameter for each
moment, both as input and output. Committed and staged moments stay packed.
This implementation disables small-parameter batching in packed mode. It
adds encode, decode and scale-check launches. A speedup is not guaranteed.
The finite-float checkpoint format stores each word as two exact 16-bit
halves and each scale verbatim, requiring 516 bytes per full block.
Existing AdamW and Muon archives keep their original layout by default.

The `reuse` object records independent high-water marks in bytes during
memory planning. Pinned storage, future consumers by dtype and peak live
storage describe why allocations survive. These numbers exclude CUDA
rounding, the optimizer and externally owned buffers. Do not sum the peaks.

### Hardware validation

Use an exclusive GPU turn for each hardware check. The ignored tests are
deliberately separate from CPU checks. The first two tests exercise signed
and unsigned packing, partial blocks, invalid values, resume and rollback.
The third compares loss and every raw gradient before clipping at 1K and
2K, with dense and hybrid attention, FFN replay and both block intervals.

```bash
cargo test --locked --features cuda -p tnsr-cuda --lib quantized_codec_device_parity -- --ignored --test-threads=1
cargo test --locked --features cuda -p tnsr-cuda --lib packed_adamw_and_muon_restore -- --ignored --test-threads=1
cargo test --locked --features cuda --test ffn_checkpoint -- --ignored --test-threads=1
```

After those checks, compare continuous and resumed training on the same
short real-data prefix, then run the synthetic sweep. Retain full precision
until a matched validation run establishes that packed state is useful.
