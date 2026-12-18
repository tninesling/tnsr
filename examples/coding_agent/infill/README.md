# Rust span pretraining on CUDA

This model learns to reconstruct missing source between a prefix and suffix.
It is a starting point for the code generation part of an agent. It takes
code context as input and has no instruction tuning, repository access or test
runner. The comparison editor uses a separate model and checkpoint format.

## Prepare and train

Run from the repository root with Python 3.11+ and the CUDA backend. Use
fresh directories for the corpus and each training run.

```sh
python3 examples/coding_agent/prepare.py data/rust-source-v1
cargo build --release --features cuda --example coding_agent
agent=target/release/examples/coding_agent
run=data/rust-infill-v1
"$agent" pretrain --corpus data/rust-source-v1 --output "$run" \
    --batch 16 --steps 680000 --lr 0.0002 --interval 7500 \
    --seconds 53940 --patience 12
```

The preparation script reads Rust files in this checkout's source, tests,
examples and benches, plus one cached crates.io release per eligible package
under `~/.cargo/registry/src`. It filters on package license metadata, skips
very small, large and some generated files, and deduplicates identical file
contents. See `manifest.jsonl` for paths, license labels, splits and SHA-256
hashes. Dependencies are split by crate and workspace files by path.
The corpus stays local under the Git-ignored data directory. Keep the exact
binary splits for restarts. Regenerating after changing source or updating
the cache can change the sampled data.

The first corpus contained 114,059,534 training bytes in 9,191 files,
3,161,834 validation bytes in 234 files and 2,865,297 test bytes in 179 files.
The sampler takes a fresh 256-byte window inside one file per row, hides
1–64 bytes and sometimes chooses an entire ASCII identifier. The causal
input order is prefix, suffix, missing span, with four control tokens.
Training weights missing bytes and their terminator at 1, ordinary context
bytes at 0.25, and padding and prompt delimiters at zero. Validation scores
only missing bytes and the terminator. The two losses measure different tasks.

## Monitor and restart

The initial run uses a transient user service named `tnsr-rust-infill-v1`.
It started with a 15-hour limit and a one-minute allowance for final
validation and saving. It can finish earlier at the step limit or after
12 validations without improvement. Keep the host awake and the user
manager running. A reboot or forced stop requires a manual restart.

```sh
tail -f data/rust-infill-v1.log
systemctl --user status tnsr-rust-infill-v1
```

To request a graceful stop, create the file `data/rust-infill-v1/STOP`.
The trainer checks every 10 steps, validates and writes a checkpoint.
It validates after the first 100 updates and every 7,500 updates thereafter.
The `latest` and `best` files hold checkpoint directory names. Each checkpoint
contains model weights, both Adam moments, optimizer step, schedule settings
and fingerprints of the training and validation data. The trainer publishes
a completed directory before rotating out old checkpoints. It retains the
best and latest, about 292 MiB each, plus space for a checkpoint in progress.

To resume, use a fresh output directory and the same total step count,
learning rate, batch size, source splits and sampler. Sampling is seeded
by update number. The wall-clock limit, best tracking and patience counter
start over in the new directory. CUDA arithmetic can vary between runs.

```sh
agent=target/release/examples/coding_agent
run=data/rust-infill-v1
"$agent" pretrain --resume "$run/$(cat "$run/latest")" \
    --output data/rust-infill-resumed --batch 16 --steps 680000 \
    --lr 0.0002 --interval 7500 --seconds 53940 --patience 12
```

## Evaluate and generate

```sh
best="$run/$(cat "$run/best")"
"$agent" score "$best" --data data/rust-source-v1/valid.bin
"$agent" fill "$best" --prefix 'fn square(x: i32) -> i32 { ' --suffix ' }'
# Reserve test.bin for the final selected checkpoint.
"$agent" score "$best" --data data/rust-source-v1/test.bin
```

For 32 fixed batches the scorer checks each next token on the true prefix.
A span is exact only when every greedy prediction including the end token
matches. Filling uses cached greedy decoding and rejects invalid UTF-8,
unexpected control tokens or context overflow. Neither command runs code.

## Framework measurements

The 25,484,288-parameter GPT uses eight layers, width 512, eight heads,
2,048 feed-forward units, a tied 260-token vocabulary and learned positions.
Training uses f32 PTX with CUDA graph replay, tree reductions, compact softmax
gradients, GPU-resident Adam, norm clipping at 1, a 2,000-update warmup and
cosine decay to 10% of the peak rate for this schedule.

On the RTX 4080, the pilots at batch sizes 8 and 16 both sustained roughly
51–52k sequence positions/s, counting padding. Batch 16 used about 3.6 GiB
of device memory including desktop use. The first long run uses 4,096
positions per optimizer update. The measured throughput is for training
between checkpoints. The same captured forward/backward graph computes
validation losses, discarding gradients before the next update. A separate
forward-only evaluation graph could reduce that overhead. The resident
optimizer now supports restoring moments by parameter ID after mapping
stable GPT names onto freshly loaded weights.
