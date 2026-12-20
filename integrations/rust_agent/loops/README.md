# Looped Rust decoder study

Can repeating the middle four transformer blocks help the model change its Rust code when the instruction changes? The primary measurement is **both correct** after paired supervision. For each development pair, the model has to pass the hidden checks for a paraphrase and a revised behavior. Also inspect how often it returns identical code across a pair.

| CLI model | Physical parameters | Blocks stored | Blocks applied | Comparison |
|---|---:|---:|---:|---|
| `32m` | 32,514,560 | 8 | 8 | Baseline |
| `32m-loop2` | 32,514,560 | 8 | 12 | Middle four twice |
| `32m-loop3` | 32,514,560 | 8 | 16 | Middle four three times |
| `45m` | 44,577,280 | 12 | 12 | Independent layers at the depth of loop2 |

The loop order is blocks 0–1, blocks 2–5 repeated in order, then blocks 6–7. Each pass has separate activations and KV cache positions. Optimizer state follows physical weights. Equal depth is an approximate arithmetic control. The optimizer and memory traffic still differ.

## Prepare

Use the integration checkout on a CUDA host. Rebuild the CUDA example after changes to either the decoder or the cached CPU path. This study calls that same binary for training, cached generation, Apollo reference loss and the first-token cross-check. Reusing earlier evaluator binaries can silently skip the loop.

```bash
set -eu
umask 077
store="$HOME/Documents/tnsr"
data="$store/night-2026-12-18/followup"
py="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"
export PYTHONPATH="$PWD:$store/runs/rust-day/deps"
export PYTHONDONTWRITEBYTECODE=1 RAYON_NUM_THREADS=3
mod=integrations.rust_agent.loops
"$py" -m unittest "$mod.test_study"
cargo build --offline --release --features cuda --example rust_agent
trainer="$PWD/target/release/examples/rust_agent"
"$trainer" models
"$py" -m "$mod.study" "$data" "$store/loops-42" --trainer "$trainer"
```

The final command runs the **read-only preflight** and prints the twelve training commands. It checks the preset orders and parameter counts, runs Rust dataset integrity checks, verifies the Apollo development suite and compiles trusted contrast references with the existing sandbox. It leaves the output path available. Linux, rustc, bubblewrap, and permission for the local checker to create user namespaces are required for full evaluation.

Inputs are the [follow-up packs](../rl/FOLLOWUP.md), plus `dev.jsonl` and `manifest.json` from the frozen Apollo development suite inside the follow-up directory. Keep data and results local. Allow roughly 20 GiB for full checkpoints, logs and evaluation outputs. Use a fresh sibling directory per trial. Leave the executable and input files unchanged during the run.

## Launch on an available GPU

A quick execution check uses two updates per stage, one validation example, and one cached generation request per checkpoint endpoint. It skips real development scores. Choose a dedicated directory and keep it separate from scientific comparisons.

```bash
"$py" -u -m "$mod.study" "$data" "$store/loops-smoke" --trainer "$trainer" --smoke --run
```

Launch the full study only when the card is allocated to this experiment.

```bash
"$py" -u -m "$mod.study" "$data" "$store/loops-42" --trainer "$trainer" --run
```

GPU stages run serially. Each stage checks occupancy and stops on a busy GPU, training or evaluation errors, nonfinite losses, incomplete validation, or checkpoint identity failures. The occupancy check does not lock out a job started later. There is no automatic resume. Inspect the latest logs and validated checkpoints on interruption. The command has a fixed training budget and no wall-clock cutoff. Use a supervising service if a hard end time is required.

## Read the results

Each arm initializes from scratch with seed 42, the same tokenizer, data order and cosine target schedule. Every stage starts fresh AdamW moments. Later stages initialize only from the preceding checkpoint of that arm.

| Stage | Positions | Rows/update | Updates | Targets | Peak learning rate |
|---|---:|---:|---:|---:|---:|
| scale | 1,024 | 8 | 14,000 | 74,065,483 | 0.0003 |
| curriculum | 512 | 16 | 374 | 358,626 | 0.00002 |
| paired-pack | 512 | 16 | 306 | 148,813 | 0.00001 |

- **Same data.** Compare validation losses and Apollo negative log likelihood at the same stage. Training target counts must agree across arms. A shorter `--steps N` caps *each* stage while preserving the original full learning-rate schedule. Repeat with a new output directory and another `--seed` to estimate variation.
- **Same time.** The scale stage also saves the first update crossing 600 seconds of synchronized training time. Set `--snapshot-seconds N` before running to change it. Compare these validation losses only if every arm reaches the milestone. Time includes the training update, excludes cooldown, startup, validation, and saves, and may overshoot by one update. Training continues to the fixed data endpoint. Wall seconds include those costs and exclude downstream CPU evaluation. Sampled VRAM can miss short spikes.
- **Behavior.** Score the [contrast panel](../rl/contrast.py) with the same 48 cases before and after paired supervision. These are greedy first attempts. Development feedback informed the paired curriculum. Keep the transfer panel and final test sealed during model selection. Apollo loss measures reference prediction. It cannot establish executable correctness.

`plan.json` records data and executable digests and the layer orders. `results.json` and `STUDY.md` update after training and evaluation. Check each stage's completion flag before interpreting its scores. Raw stage logs, per-update JSONL metrics, loss files and contrast responses remain alongside them.

## Decoder compatibility and GPU verification

Set `RotaryDecoderConfig.layer_loop` to `Some(LayerLoop { start: 2, end: 6, repeats: 2 })` for two total passes over the zero-based half-open range `2..6`. Use `None` for a dense model. Existing exhaustive Rust struct literals need the new field. Serialized dense configs without it still load. The Rust agent writes version 1 for dense checkpoints and version 2 for looped checkpoints. Use the updated binary for all looped operations, including policy updates and scoring.

On an idle CUDA device, check shared gradients against the sum of gradients in an expanded decoder with independent copies of each block.

```bash
cargo test --offline --release --features cuda --lib cuda_looped_decoder_sums_shared_gradients_with_streaming_and_fusion -- --ignored
```
