# Muon pilot for the 126M Rust model

Measure validation loss at equal training targets and at equal active time.
A faster drop per target can justify a slower optimizer. Report both rates,
sampled device memory and elapsed time. Treat one seed as a screen for a
longer experiment. Check Rust and infill first, then look for regressions
on English, school and papers. A lower loss alone cannot establish better
code generation.

## Experiment

Start each run from seed 42 on the same frozen mixed pack and tokenizer.
Use eight 1,024-token rows per update, a 512-token local window, global
attention every fourth block, global gradient clipping at 1 and peak LR
0.0003. The warmup and cosine schedule use the full pack's target count.
The runner compares three configurations.

| Arm | Decoder matrices | Tied embedding and norms |
|---|---|---|
| adamw | AdamW | AdamW |
| muon | Muon at 1× | AdamW |
| muon-1.5 | Muon at 1.5× | AdamW |

The 1.5× multiplier tests sensitivity. It changes only the matrix update.
The default uses Nesterov momentum 0.95, five quintic Newton–Schulz steps,
and the [Moonshot shape adjustment](https://arxiv.org/abs/2502.16982)
of 0.2 times the square root of the longer dimension. Decoupled decay uses
the base learning rate. Packed QKV is one matrix. The GPU path keeps FP32
state, permits TF32 products and reuses one workspace across matrices.

The 80 routed matrices contain 113,246,208 weights. Omitting one FP32
variance per weight saves 432 MiB per checkpoint and 864 MiB across the
active and staged device buffers before roughly 18 MiB of scratch space.
Measure the actual peak. Launch overhead and matrix products may reduce
throughput. The runner samples total device use about once per second,
which can miss brief peaks.

## Prepare and inspect

Use Linux, Python 3.11+ and a CUDA-enabled build. From the repository root,
set DATA to a frozen pack with a 16,384-token vocabulary, eight rows per
update and equal-sized named validation groups. Reserve 25 GiB of disk for
the default gate and study. Choose a new output directory.

```bash
cargo build --locked --release --features cuda --example rust_agent
target_dir=${CARGO_TARGET_DIR:-target}
trainer="$target_dir/release/examples/rust_agent"
tests=$(cargo test --locked -p tnsr-cuda --features cuda --lib --no-run --message-format=json |
  python3 -c 'import sys,json; print(next(r["executable"] for r in map(json.loads,sys.stdin) if r.get("executable") and r["target"]["name"]=="tnsr_cuda"))')
out=data/muon-pilot
python3 -m integrations.rust_agent.muon.gate "$trainer" "$DATA" "$out/check" "$tests"
python3 -m integrations.rust_agent.muon "$trainer" "$DATA" "$out/study"
```

Both commands inspect the dataset and print plans without acquiring the GPU.
For a shared GPU, set TNSR_GPU_QUEUE to the existing directory containing
gpu.lock. The runner uses tnsr.waiting and yields to forty-five.waiting
between runs. It also takes the local TNSR_GPU_LOCK, checks physical GPU
0 for other compute processes and requires 12 GiB free. A known display
helper under 64 MiB can be identified explicitly with TNSR_DESKTOP_GPU_PID.

## Run after the current job finishes

```bash
python3 -m integrations.rust_agent.muon.gate "$trainer" "$DATA" "$out/check" "$tests" --run &&
python3 -m integrations.rust_agent.muon "$trainer" "$DATA" "$out/study" --gate "$out/check/gate.json" --run
```

The gate runs three CUDA tests, trains four updates, resumes from update
two and verifies the loss difference stays below 0.002. It checks the
cursor, state and compact optimizer archives. A passing report must match
the trainer and dataset manifest hashes. Resume requires identical optimizer
settings. Existing AdamW checkpoints keep their original schema.

Each arm gets 900 seconds of active training, plus startup, validation
and checkpoint I/O. The runner releases the GPU after the gate and each
arm. See study/RESULTS.md for validation on the initial model, updates
128 and 512, and the first completed update at 300 and 900 seconds. If the
slowest arm misses a milestone, use a fresh study directory and adjust
`--checkpoint-steps` or `--checkpoint-seconds` for all arms. Each arm
retains its command in the study plan, log, metrics and checkpoints.
