# 45M control and independent training data

Run from the isolated checkout on a CUDA host. Keep the source records, tokenizer, model and derived data local. Use the verified CUDA Rust agent binary from the loop study. This workflow uses Python to orchestrate training and build the packs. The model trains on English, technical reading and Rust. Generated exercises target Rust only.

## Control run

The dense decoder has 12 blocks and 44,577,280 parameters. Seed 42 fixes initialization and the existing data files fix order. Starting from scratch, train the four pretraining shards with one cosine schedule, then initialize each subsequent stage from the preceding endpoint and reset the optimizer. The 15% cooldown applies between updates.

| Pack | Targets | Steps | Context | Peak learning rate |
|---|---:|---:|---:|---:|
| Foundation | 583,435,523 | 96,000 | 1,024 | 0.0003 |
| Focused | 80,183,567 | 15,575 | 1,024 | 0.00003 |
| Curriculum | 358,626 | 374 | 512 | 0.00002 |
| Paired | 148,813 | 306 | 512 | 0.00001 |

The foundation transitions from English to school, technical reading and Rust at steps 32,000, 52,000 and 66,000. The same validation groups recur within a pack. The focused mix changes the validation sample and includes Apollo Compiler and Parser in training. Use its development suite for the focused stage. Do not interpret the old foundation validation family as unseen after this transition.

```bash
set -eu
umask 077
store="$HOME/Documents/tnsr"
py="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"
export PYTHONPATH="$PWD:$store/runs/rust-day/deps" RAYON_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
trainer="$store/dense45-2026-12-19/trainer"
"$py" -m integrations.rust_agent.loops.dense "$store" "$store/fresh-control" "$trainer"
```

Default mode prints commands. Add `--run` only for a new experiment on a free GPU. The launcher refuses an existing directory. Check the per-stage logs and metrics for live progress. At stage completion the launcher checks the model size, training cursor, data hash and validation groups. After all training it measures Apollo reference loss at each endpoint and scores the development contrast panel after the supervised stages. See `results.json` for stage summaries. The service does not restart automatically. The Rust trainer supports resuming a saved checkpoint with the same configuration and the remaining number of updates.

## Additional data

Build [exercises](exercises.md), [repairs](repairs.md) and [Apollo functions](apollo.md) using those instructions and fresh destinations named `exercises`, `repairs`, and `apollo` in a collection directory. The following commands create the independent training-only reward set and pack the supervised inputs. The pack excludes the retired Apollo validation family and substitutes alternate examples. It filters exact normalized matches against reserved prompts and answers, drops overlength rows without clipping, and keeps pairs intact. Similar algorithms and wording can recur across task families. The transfer and final test panels stay sealed.

```bash
data="$store/fresh-collection"
tok="$store/runs/rust-day/tokenizer.json"
"$py" -m integrations.rust_agent.expansion.reward "$tok" "$data/reward"
"$py" -m integrations.rust_agent.expansion.pack "$store" "$data" "$store/fresh-expanded"
"$trainer" inspect "$store/fresh-expanded"
```

The candidate pack contains answer-only supervision, including EOS, and 30% replay by target count. It copies the control validation file exactly. The control service never trains on this pack. For the follow-up use the same focused parent and compare at matched supervised target counts as well as the full endpoints. Evaluate both versions of each instruction and check general reading retention. Treat development results as feedback for the recipe.

## Reward probes

The rollouts module accepts `--split train --reward-bank "$data/reward"` for 10,000 generated training tasks or `--split train --bridge` for 576 instruction variants using the original 48 reserved training parameter pairs. Both modes regenerate trusted tasks locally. Only rendered requests reach the model. The scorer uses isolated Rust compilation with public and hidden assertions. Never run generated binaries. Example with a previous checkpoint and a fresh output directory follows.

```bash
parent="$store/night-2026-12-18/followup/paired/step-306"
"$py" -m integrations.rust_agent.rl.rollouts "$trainer" "$parent" "$tok" "$store/fresh-probe" \
  --split train --bridge --limit 48 --samples 4 --workers 2 --seed 1219
```

Without `--update` this samples and scores only. Groups with both passes and failures can supply a reward signal. Always resample on the checkpoint being trained. Never reuse 32M policy traces for 45M updates.
