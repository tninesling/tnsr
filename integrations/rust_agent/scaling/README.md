# Single-GPU Rust scaling study

The experiment asks which decoder gives better Rust performance for a fixed
amount of training time on one 4080. The [results and decision criteria](../../../docs/rust-agent-scaling.md)
distinguish hardware capacity, training speed and coding quality.

## Existing local freeze

Run these commands from the repository root. The local study directory
`data/scaling-v1/` contains private inputs and checkpoints. The comparison
command reads completed runs and requires no GPU.

```bash
python3 -m integrations.rust_agent.scaling compare data/scaling-v1 --profile smoke
```

Each training command is opt-in, uses one GPU and refuses to replace a run.
The following launches **one** 180-second study cell plus setup, checkpoint
writes and full validation sweeps. Select 32m, 64m, 126m, 250m or 350m and
seed 42 or 123. Run serially, alternating the order across seeds. The
350m checkpoint archives can exceed 4 GB each.

```bash
python3 -m integrations.rust_agent.scaling run data/scaling-v1 --profile study --model 126m --seed 42
python3 -m integrations.rust_agent.scaling compare data/scaling-v1 --profile study
```

Use the trainer binary captured by the freeze. If the default binary was
rebuilt, use `--binary data/scaling-v1/rust_agent` with the saved copy. The
runner verifies hashes of the trainer, dataset manifest, tokenizer, hardware
matrix and rendered dev suites. The trainer verifies shard and provenance
digests. Use a fresh root to change the inputs.

| Profile | Seeds | Time checkpoints, seconds | Equal-update checkpoints | Validation rows |
|---|---|---|---|---|
| smoke, 126m and 250m | 42 | 12 | 4 | first 16 |
| study | 42, 123 | 30, 90, 180 | 8, 32 | all |
| hours, future larger corpus | 42, 123 | 3600, 14400, 28800 | 1024, 4096, 16384 | all |

At 1,024 positions the models use the same fixed order of eight rows per
update, masks, tokenizer, supervised-token warmup and cosine schedule over
the entire corpus. Initialization seed varies independently of data order.
The clock measures training updates including batch loading, forward,
backward, clipping, AdamW and device synchronization. It excludes validation,
checkpoint writes and setup. `complete.json` also records total wall time.
Milestones round up to an update boundary. Compare actual times and
counts. A single checkpoint can satisfy both types of milestone.

Training stops at the final time milestone or the end of the one-pass
data stream, whichever occurs first. Incomplete batches are omitted. The
`hours` profile requires at least 16,384 complete batches even to start.
Plan for substantially more fresh data for 8 hours, especially for 32m.
Exhaustion produces no label for an unreached time. Incomplete runs do
not appear in the CSV. Raw logs and optimizer checkpoints remain local.
The trainer accepts `--resume PATH` with the original timed flags, remaining
step limit and a fresh metrics path. The comparison CLI only collects
uninterrupted, completed runs.

## Functional evaluation

Select an actual completed checkpoint by step from the CSV. The examples
below refer to the short calibration. Router mode checks exact held-out edits
without compiling repository code. Rust mode requires working Bubblewrap
namespaces and uses the [isolated harness](../evaluation/README.md) for
infill, repair and paired context tasks. There are two retries for public
failures and none for hidden failures. The frozen distances are 128 and
512 tokens for 1K training. No final-test task enters the study.

```bash
python3 -m integrations.rust_agent.scaling evaluate data/scaling-v1 --profile smoke --model 126m --step 4 --suite router
python3 -m integrations.rust_agent.scaling evaluate data/scaling-v1 --profile smoke --model 126m --step 4 --suite rust
```

The reference generator recomputes each prefix on CPU. The harness imposes
a 30-second per-process timeout, so report timeouts and invalid outputs
alongside successful edits. Compare serving speed separately once incremental
GPU decoding is available. The small suites are for development.

## Recreate from offline inputs

Start from the [original 1K pilot](../../../docs/rust-agent-pilot.md) and
the same local Router clone and cache. The per-source cap below includes
all currently eligible cached Rust. This pilot mixer holds ordered rows
in memory. Larger runs will need streaming or external shuffling.

```bash
cargo build --release --offline --features cuda --example rotary_decoder_probe --example rust_agent
root=data/scaling-new
mkdir "$root"
cp target/release/examples/rust_agent "$root/rust_agent"
python3 -m integrations.rust_agent.scaling.bench "$root/bench"
python3 -m integrations.rust_agent.corpus --router /home/taylor/code/router \
  --output "$root/corpus" --max-bytes 64000000 --freeze-from data/rust-agent-1k-v1 \
  --sequence 1024 --validation-percent 20 --balance-rows 8
python3 -m integrations.rust_agent.baseline "$root/corpus" > "$root/baselines.json"
python3 -m integrations.rust_agent.evaluation mine --repo /home/taylor/code/router \
  --limit 100 --output "$root/router-dev.jsonl"
python3 -m integrations.rust_agent.scaling freeze "$root"
python3 -m integrations.rust_agent.scaling run "$root" --profile smoke --model 126m
python3 -m integrations.rust_agent.scaling run "$root" --profile smoke --model 250m
python3 -m integrations.rust_agent.scaling compare "$root" --profile smoke
```
