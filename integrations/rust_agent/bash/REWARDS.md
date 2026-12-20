# Bash rewards and the first supervised continuation

The [research plan](../../../docs/rust-agent-bash-rl.md) proposes an
interactive agent. This pilot covers one read-only command per request.
Use a separate output directory at every stage. No job starts automatically.

## What is scored

`--bash-bank` selects [the adapter](reward.py) in both the CPU sampler and
the bounded GRPO loop. The controller regenerates the exercises, checks
both fixture files against the verification report and reconstructs the
SFT partition before admitting the 320 reserved training prompts. It
interleaves training templates deterministically. Dev is scoring-only.
Test is sealed. The request contains the prompt and framing tokens. File
maps, expected stdout, reference programs and grader results stay private.

[The interpreter](simulate.py) computes results on two synthetic file maps.
It never passes a completion to a shell or reads the host filesystem. It
supports a limited set of literal command forms for navigation, searching,
text pipelines, quoting and Rust source inspection. It accepts some
equivalent pipelines such as `sort -u` and `sort | uniq`. Arbitrary flags,
escaping, redirects, variables, expressions, scripts and interactive shells
are outside its scope. A valid shell answer can be unsupported. Passing
these exercises does not demonstrate general terminal competence.

| Status | Meaning | Reward |
|---|---|---:|
| pass | Exact stdout on both inputs | 1 |
| public | Correct on the first input only | 0 |
| wrong | Incorrect on the first input | 0 |
| invalid | Empty, undecodable or nonprinting output | 0 |
| unsupported | Unsupported syntax or execution outside the simulated subset | 0 |

Only mixed training groups can produce updates. The audit replays each
eligible action from token IDs, verifies the prompt, reward, terminal
action and reference log probabilities, and checks the bank fingerprint.
Tied groups still advance the window. Resume cannot exceed the reservation.
The simulator is a proxy. Before trusting gains, independently validate
a sample of accepted and rejected programs in a qualified guest. Never
send model text to the reference fixture runner.

## Staged supervised pass

The first experiment isolates command SFT. Keep the optional manuals for
a separate comparison. The [preparation command](continuation.py) builds
a new pack from the 1,600 demonstrations and 48 training-only Rust crops,
using 43,342 Bash targets and 18,575 Rust targets. It preserves the
paired control's 288 validation rows and appends 48 Bash development
probes. Evaluation rows receive no optimizer updates. No reward examples
enter the training pack.

The staged plan under `~/Documents/tnsr/bash-2026-12-19/follow-on/plan.json`
records a fresh AdamW schedule from the 45M paired checkpoint at step 306,
512 positions, 16 rows per update, 103 updates, peak learning rate
`1e-5` and checkpoints at 51 and 103. Keep the original checkpoint.
Before executing the recorded argument vector, confirm the control finished,
the GPU is free, the planned input digests still match and the parent
state has the expected step, dataset and tokenizer. Measure baseline
behavior before the continuation. Compare Rust dev pairs and Rust source
loss on both children before selecting one.

## CPU commands

Use the same environment as [the local curriculum](README.md) and a
trainer with cached generation, reference scoring and persistent GRPO.
Run these from the Bash worktree. The example uses the last child after
supervision. Change the checkpoint to compare against the paired parent.
Use fresh report paths for each checkpoint.

```bash
set -eu
umask 077
store="$HOME/Documents/tnsr"
root="$store/bash-2026-12-19"
trainer="$store/rl-2026-12-19/trainer"
tok="$store/runs/rust-day/tokenizer.json"
checkpoint="$root/follow-on/run/step-103"
python3 -m unittest discover -s integrations/rust_agent/bash -t .
python3 -m integrations.rust_agent.rl.rollouts "$trainer" "$checkpoint" "$tok" "$root/sampled-dev-103" \
  --bash-bank "$root" --split dev --limit 300 --samples 2 --workers 2
python3 -m integrations.rust_agent.rl.rollouts "$trainer" "$checkpoint" "$tok" "$root/signal-103" \
  --bash-bank "$root" --split train --offset 288 --limit 32 --samples 8 --workers 2
python3 -m integrations.rust_agent.rl.loop "$trainer" "$checkpoint" "$tok" "$root/grpo-103" \
  --bash-bank "$root" --rounds 2 --limit 32 --samples 8 --workers 2
```

The last command only previews. The sampled dev report separates familiar
and held-out templates as levels 1 and 2. It is not a greedy evaluation.
The signal probe consumes the last 32 prompts for diagnostics. The first
two GRPO rounds would use the first 64. Do not reuse a probe batch as
optimizer input. If fewer than four groups out of 32 have both passes and
failures, inspect the outcomes before attempting RL.

To reproduce preparation into a fresh folder without training, use
`python3 -m integrations.rust_agent.bash.continuation "$store" "$root/follow-on-rebuild"`.
The local control plan supplies the exact trainer and validation pack.
