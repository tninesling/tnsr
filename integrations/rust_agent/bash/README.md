# Bash curriculum for the local Rust agent

[Reward adapter and continuation](REWARDS.md) · [RL proposal](../../../docs/rust-agent-bash-rl.md) · [Reading material](materials/README.md) · [Exercise generator](exercises/README.md)

The December 19 preparation run uses the existing 16,384-entry Rust
tokenizer. Local data lives in `~/Documents/tnsr/bash-2026-12-19/`.
These are separate inputs for a controlled experiment. Neither pack
includes Rust replay or changes a running job.

| Local path | Contents | Use |
|---|---|---|
| `sources/bank/train.jsonl` | 178 selected reference chunks, 34,233 raw tokens | Language modeling only |
| `sources/bank/reference/` | Installed Bash and GNU manuals | Reference only |
| `prose-512/` | 181 rows, 34,411 targets with stops | Optional reading stage |
| `commands-512/` | 1,600 rows, 43,342 supervised targets | Command demonstrations |
| `commands-512/reward-ids.json` | 320 IDs drawn from the training partition | Future reward pilot only |
| `exercises/` | 1,920 training-pool, 300 dev and 300 test requests, each with a second filesystem | Private controller inputs |
| `reports/` | Verification digests, family counts and token audit | Reproducibility |

Read only the declared dataset shards when training. The original training
pool includes reference solutions for the reward prompts. Never feed the
raw exercise bank to the model. Join reward IDs to the two training fixture
files by ID inside the controller. The model receives just the prompt
wrapped in the command format. The supervised loss covers only the Bash
answer and EOS. Fixture contents, answer keys and hidden results stay out
of the prompt. The reference material has a different causal objective.
It contains documentation examples with placeholders. Never execute them.

The generator uses 20 training templates with 96 instances each. The
seeded partition keeps 80 demonstrations and 16 reward prompts per template.
Each evaluation split has 240 variations on training templates and 60 tasks
from five additional templates unique to that split. Report both scores.
No official Terminal-Bench tasks, solutions or traces are included.

## Verify and pack

First reproduce the source and exercise banks using the links above. Use
an unused destination. Run from the repository root on Linux with Bash,
GNU utilities, Bubblewrap, util-linux and Python 3.11+. The runner expects
a merged /usr, /usr/lib64 and permission to create isolated user namespaces.
Use the existing offline Rust agent inspector.

```bash
set -eu
umask 077
root="$HOME/Documents/tnsr/bash-2026-12-19"
tokenizer="$HOME/Documents/tnsr/runs/rust-day/tokenizer.json"
out=$(mktemp -d "$root/prepare-XXXXXXXX")
mkdir "$out/reports"
python3 -m unittest discover -s integrations/rust_agent/bash -t .
python3 -m integrations.rust_agent.bash.verify "$root/exercises" "$out/reports/verification.json" --workers 2
python3 -m integrations.rust_agent.bash.pack "$root/exercises" "$out/reports/verification.json" "$tokenizer" "$out/commands-512"
python3 -m integrations.rust_agent.bash.prose "$root/sources/bank" "$tokenizer" "$out/prose-512"
target/release/examples/rust_agent inspect "$out/commands-512"
target/release/examples/rust_agent inspect "$out/prose-512"
ln -s "$root/exercises" "$out/exercises"
ln -s "$root/sources" "$out/sources"
python3 -m integrations.rust_agent.bash.audit "$out" > "$out/reports/audit.json"
```

Use the verifier only with the reviewed, synthetic generator output. Each
reference command executes twice in separate read-only Bubblewrap namespaces
with no network or host project mounted. Both runs must exit cleanly, emit
no stderr and match the expected stdout exactly, including final newlines.
The alternate filesystem must change the expected output. A failure stops
publication of the verification report.

The audit rebuilds each supervised row, checks reserved IDs and input
digests, searches the reading bank for complete prompts and commands after
whitespace normalization, and checks the 512-position budget with a
128-token answer allowance. This is an exact overlap check. Familiar shell
patterns and concepts will naturally recur.

**Do not pass untrusted model output to this runner.** A separate runner
qualification and Bash-specific training adapter are prerequisites for
policy sampling. The reference checks establish fixture correctness only.
