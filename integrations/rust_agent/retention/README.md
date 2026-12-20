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
day="$PWD/data/rust-day"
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

## Instruction-dependent Rust data

Use `data/grounded-512-10` for the next comparison. The earlier `long-tasks` generator remains available as a control. Preparation is CPU only and uses the prior tokenizer, training banks and held-out source probes. Run from the worktree root with the same dependencies as above. Choose unused output paths.

```bash
set -eu
day="$PWD/data/rust-day"
mod=integrations.rust_agent.retention
python3 -m "$mod.instructions" "$day" data/grounded
python3 -m "$mod.pack" data/grounded "$day/tokenizer.json" data/grounded-512
python3 -m "$mod.replay512" "$day" data/grounded-512 data/grounded-512-10 --percent 10
python3 -m "$mod.check_instructions" "$day" data/grounded data/grounded-512-10
target/release/examples/rust_agent inspect data/grounded-512-10
```

The old function names identified the algorithm. A lookup fitted to the most common training family per exact function header picked the right family on all 128 development cases. Renaming every function to `solve` reduced that to 64/128 on the same problems. Input and return types still carry information. On the expanded development set the lookup got 68/352. This measures how much the header gives away. It does not measure generated code quality.

| Partition | Existing algorithms with neutral names | New combinations | Total | Rust assertions |
|---|---:|---:|---:|---:|
| Train | 2,048 | 3,584 | 5,632 | 97,681 |
| Development | 128 | 224 | 352 | 6,112 |
| Test | 128 | 256 | 384 | 6,589 |

Every new training group fixes the signature, numeric parameters and hidden inputs. Each of its 56 requests must produce a distinct vector of expected results. For example, changing “below 5” to “at most 5” matters on the input 5. The four input types are integers, optional integers, results and slices. Each combines eight conditions with eight actions. Eight condition/action pairs per type are reserved across all constants. The development tasks use alternative wording and reserved parameters. Test uses familiar constants with unseen combinations, plus four unseen algorithms. The 240 training families include combinations across types and share code patterns. They do not represent 240 independently designed algorithms.

The build checks normalized Rust bodies against earlier task banks, rejects duplicate inputs, verifies all reference functions with sandboxed rustc and keeps checks outside the prompt. The audit regenerates the training interleave including text replay, checks decoded supervision, excludes test IDs and verifies the 32 paired examples. In the negative control, all 32 rotated answers compiled with the same signature and all failed hidden assertions. The original 21 handwritten problems remain separate.

The December 18 pack has 5,728 training rows including 96 replay rows, 478,492 supervised tokens and 358 updates at 16 rows each. The longest training prompt plus body spans 195 of 512 positions. The manifest SHA-256 is `fd94ec8679c417b9d34e470540baef7b38093198ec369e479fdf47a5d3812e6b`. This is one pass. Repeated passes require a longer shuffled stream. No training is performed by the commands above.

### Evaluate a future checkpoint

Use development results for selection. Run the second command only on a locked checkpoint from this pack. Both commands use CPU decoding and isolated metadata-only Rust checks. Use a fresh checkpoint directory for each experiment because scores are written once.

```bash
python3 -m "$mod.long_score" "$day" data/grounded "$checkpoint" --split dev
python3 -m "$mod.long_score" "$day" data/grounded "$checkpoint" --split test --paired
```

Report the four novel algorithms separately from the combination tests using `by_domain`. The 32 independently worded requests reuse test signatures, answers and assertions. Report both-pass, original-only, reworded-only and neither counts separately from the 384 test scores. A drop on rewording signals sensitivity to phrasing. These synthetic tasks still do not measure open-ended repository editing.
