# Rust retention pilot

[Results and benchmark comparison](../../../docs/rust-agent-retention.md)

This experiment tests the transition from a [pretrained 32M model](../../../docs/rust-agent-workday.md) to Rust instruction tuning. Everything runs locally. GPU jobs run sequentially. A CPU watcher scores atomically published checkpoints while the trainer continues. The source data directory is read-only to the experiment. Use fresh, dedicated output directories.

## Pilot protocol

[The recipe](pilot.json) sets four pairs of peak learning rate and replay percentage. A runs at 3e-5 with no replay, B at 3e-5 with 10%, C at 1e-5 with 10% and D at 3e-5 with 30%. Each arm starts at the same 96,000-update foundation checkpoint with a fresh optimizer. The original 5,383,677-target cosine horizon and 53,837-target warmup are preserved. A short prefix therefore avoids compressing an entire cosine schedule into 1,000 updates. The token counter advances slightly faster with more replay. The full training split determines the default horizon if `--schedule-targets` is omitted. A supplied horizon may extend the schedule, never shorten it. Checkpoint resume requires a matching peak and horizon.

All runs have 16 rows per update, 128 positions per row and the same short-window validation groups. Replay replaces selected exercises with 127-target crops from the training portion of the token banks. Every ten crops cover four English, three Rust, two school and one CS paper spans. The mixer compensates for the target counts of replaced exercises. This holds positions and update count fixed, while the number of supervised targets and the number of exercises differ. At 1,000 updates, 10% replay replaced 272 of 16,000 rows and 30% replaced 1,000. The same-rate comparison can reveal practical tradeoffs but cannot isolate replay from these exposure differences.

Eligibility requires at least 90% on both Rust development and grammar and at most a 15% increase in each of English and Rust source loss relative to step zero of the same run. Eligible checkpoints are ranked by Rust passes, then the lesser worst-case loss increase, then grammar, then earlier step and arm name. The 32 hand-written paired word choices are a supplementary diagnostic. Their small size and the base's 21/32 score limit interpretation. Selection does not consult any final Rust results. The same development sets were used in the earlier study.

## Run from the worktree root

Use Python 3.12 with the [workday dependencies](../day/README.md), rustc, bubblewrap and the CUDA toolchain. Set `day` to the prior experiment's directory. It must contain the foundation, validation and task banks, tokenizer, binary span banks, `eval_cpu` and `language_cpu`. The CPU decoders serve cached generation and next-token scores respectively.

```bash
set -eu
day=/home/taylor/code/tnsr/data/rust-day
out=data/new-pilot
mkdir -p "$out"
cargo build --release --offline --features cuda --example rust_agent
cp target/release/examples/rust_agent "$out/trainer"
mod=integrations.rust_agent.retention
python3 -m "$mod.evaluate" "$day" "$out" &
eval_pid=$!
python3 -m "$mod.cloze" "$day" "$out" &
cloze_pid=$!
python3 -m "$mod.run" "$day" "$out"
wait "$eval_pid"
wait "$cloze_pid"
python3 -m "$mod.audit" "$day" "$out"
```

The audit checks the trainer, weights, tokenizer, dataset manifest, model hashes for the probes, identical task digests and replay counts. Its `results.json` contains every checkpoint and `results.md` gives the comparison. A successful selection also writes `SELECTED` relative to the output directory. Run final scoring only after locking that choice.

```bash
cp_dir="$out/$(cat "$out/SELECTED")"
python3 -m "$mod.final" "$day" "$out"
python3 -m integrations.rust_agent.night.ask --root "$day" --checkpoint "$cp_dir" "Compute x times 7 plus 4"
```

## Prepare the longer curriculum on CPU

```bash
python3 -m "$mod.long_tasks" --prior "$day" --out data/long-tasks
python3 -m "$mod.pack" data/long-tasks "$day/tokenizer.json" data/long-512
for pct in 10 30; do
  python3 -m "$mod.replay512" "$day" data/long-512 "data/long-512-$pct" --percent "$pct"
  "$out/trainer" inspect "data/long-512-$pct"
done
```

The verified bank covers 16 training algorithms and four reserved algorithms. Development reserves parameter pairs, while the 128 test prompts are excluded from both training and validation. The answers include a concise explanatory comment. All 2,304 references passed 46,374 compile-time assertions with sandboxed rustc. These are parameterized variants of 20 algorithms. The task generator checks normalized answers against the prior banks. The 512-position packer masks inputs and never puts check cases into the model prompt.

The optional longer replay packs preserve every supervised example and insert causal rows, rounding the added row count up to whole batches. This changes the number of updates per epoch. Both have six validation groups of 128 rows each, comprising long Rust tasks and five source probes. The original supervised pack has only the 128 long development rows. Use `--init-from` with the desired weights and a fresh schedule when changing dataset and sequence length. Evaluate a 512-position checkpoint with `python3 -m "$mod.long_score" "$day" data/long-tasks CHECKPOINT --split dev`. The scorer accepts a restricted Rust body with comments, runs metadata-only checks in bubblewrap and never executes generated binaries.
