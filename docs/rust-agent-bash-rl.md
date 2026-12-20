# Training the Rust agent to use Bash

**Research plan · December 19, 2026 · 45M decoder · One GPU**

Can the agent inspect a workspace, use command output and recover from
an error to solve a new request? Start with one Bash command
on a synthetic filesystem. Require success again after the data changes.
Only then introduce interactive sessions and reusable tools.

The budgets and decision thresholds below are proposals. The
[existing coordinator](../integrations/rust_agent/rl/LOOP.md) samples Rust
completions, checks Rust-specific rewards and audits each update. Its
[GRPO trainer](../examples/rust_agent/GRPO.md) accepts one prompt per
group with multiple responses and supports reference scores and persistent
Adam. The sampler can cache generation. The [Bash adapter](../integrations/rust_agent/bash/REWARDS.md)
scores a restricted language in memory and audits eligible trajectories.
General shell execution still requires a qualified guest. The budgets
below describe research milestones, including that later stage.

See the [preparation guide](../integrations/rust_agent/bash/README.md) for
the current data and replay procedure. The first bank has 1,600 supervised
commands, 320 separate reward prompts and 300 prompts in each evaluation
split. The 320 reward prompts share training templates with the demonstrations.
They test changed inputs within familiar tasks. Each evaluation split also
includes 60 examples from five templates absent from training.

## 1. Establish an executable target

A private exercise contains `id`, `split`, `family`, `prompt`, `files` (relative
paths mapped to text), `answer` (one Bash command) and `stdout` (exact
expected bytes in UTF-8). The model receives only the prompt. Only the runner
materializes files. Keep reference commands, expected output, verifier
code and task metadata out of the workspace.

For example, ask for the lexically sorted names of distinct crates in the
first column of a tab-separated file with no header.

```bash
cut -f1 timings.tsv | sort -u
```

Change the names, duplicates and row order for a private rerun. Derive both
answers from the generated records with an independent reference function.
Require different expected outputs and identical instructions. The same
command must solve both variants. A literal print of the first answer
should fail the second. Accept any permitted implementation that passes.

- Freeze source and exercise digests, generator versions, split rules,
  environment image, locale, tokenizer and checkpoint. Keep data local.
- Group related fixtures and paraphrases before splitting. Audit overlap
  after normalizing names and values. Report familiar templates separately
  from held-out structures. Shared families measure interpolation.
- Reserve distinct training instances for demonstrations and rewards.
  Generate more training variants if necessary. Dev guides selection.
  Test stays sealed until the policy, budgets and baselines are frozen.

## 2. Teach the command format before RL

Start from a copy of the 45M Rust instruction checkpoint and its existing
16K tokenizer. Measure the untouched parent first. Compare supervised
fine-tuning alone with a second arm that first reads up to 250,000 tokens
of approved, deduplicated Bash references for one pass. Exclude materials
marked reference-only. Use fewer tokens if the corpus is smaller. Include
an equal-token Rust replay control to isolate the contribution of manuals.

Teach navigation and quoting, then file search, text pipelines and
read-only Rust repository investigation. Verify every demonstration.
Start with one supervised pass at a peak learning rate of `1e-5`, mixing
30% ordinary Rust replay by target tokens. Track actual targets and elapsed
time. Keep pack order and optimizer settings consistent across arms.

Use the [v1 row contract](../integrations/rust_agent/README.md#tokenizer-and-dataset).
The formatter inserts control IDs. A command segment is
`BOS user prompt assistant tool_call encoded_answer EOS`. Only the encoded
answer and EOS receive loss. For 512 positions reserve up to 128 sampled
tokens including stop. Log out-of-budget prompts separately. Never truncate
commands or remove required evidence. Use 1,024 positions in a separate
arm only with a compatible checkpoint.

## 3. Qualify the runner before executing model output

Reference replay proves a fixture is usable. Model commands need a stronger
boundary. Use a fresh disposable, isolated Linux guest for untrusted trials,
with a pinned minimal tool image and read-only exercise tree. Prefer
restoring a clean snapshot between commands. Run unprivileged without
network, host mounts, credentials, GPU, container sockets or inherited
shell state. Keep grading in the host controller. A successful
[Bubblewrap](https://github.com/containers/bubblewrap) fixture run alone
does not qualify a runner for arbitrary commands.

Set `LC_ALL=C`, a fixed PATH and working directory. Use Bash with
`--noprofile --norc -o pipefail -c`. Allow one UTF-8 line without NUL or
control tokens. Compare stdout byte-for-byte including final newlines.
For each command, start with 2 seconds wall time, 1 CPU second,
256 MiB RAM, 16 processes and 16 KiB combined output capped while reading. Enforce
limits across the whole process tree and discard the guest on violation.

Before rollout, test an equivalent command, a hardcoded output, a wrong
sort, a failing pipeline, a time limit and an output limit. Check that
fixtures cannot change and host files and scoring metadata are absent.
Fail closed if isolation or accounting is unavailable. An infrastructure
error invalidates the batch. Report policy timeouts and rejected actions
as failed attempts. Never silently resample.

## 4. Run a bounded single-command study

Add a Bash counterpart to the
[Rust adapter](../integrations/rust_agent/rl/loop_data.py).
Replace its task selection, prompt rendering, scorer and audit rules. Reuse
the sampler and trainer protocol. Keep the Rust reward bank intact.

1. **Probe on CPU.** Sample eight candidates per training prompt on 32
   prompts, two workers, temperature 0.8, distinct seeds. Run each candidate
   unchanged on the original and private fixture in separate clean guests.
   Award 1 only for two permitted, zero-exit, exact-output passes. All other
   outcomes earn 0. Keep diagnostics outside policy observations.
2. **Check signal.** Skip tied groups and groups containing timeouts.
   If fewer than four of 32 groups are eligible, inspect failures before
   training. Add demonstrations for mostly wrong groups or harder fixtures
   for mostly correct ones.
3. **Pilot.** After CPU qualification and GPU availability, sample two fresh
   rounds with the same settings. At most 512 candidates, 1,024 executions,
   65,536 sampled tokens and two optimizer updates. Use one epoch per
   round, learning rate `1e-6`, ratio clip 0.2, KL coefficient 0.01, persistent
   Adam and a frozen supervised reference. Require the existing CUDA
   qualification tests before a CUDA update.
4. **Audit.** Bind each group to its prompt, fixture hashes, behavior policy,
   verifier and seed. Check reward and token-aligned behavior and reference
   log probabilities, including any sampled stop. Resume only complete,
   verified rounds. Record eligible groups, divergence, tokens, wall time,
   timeouts and full development outcomes. Two rounds test mechanics.

## 5. Learn from observations

Move to two calls, then four. Use an explicit working directory tracked
by the controller. A validated directory action changes it within the
fixture root. A shell call starts a fresh process there. Variables and
background processes do not persist. Return exit status, directory and
bounded stdout and stderr as untrusted `tool_result` data. Mark truncation
and keep the original request in context. Allow the policy to finish with
a final answer. Score the final result. Intermediate commands provide evidence.
Re-run the policy from scratch on the changed fixture so later
decisions can respond to new evidence.

Start by supervising one decision per row, masking all previous actions
and observations. For the first interactive RL trial, branch eight actions
from the same observed state and finish each branch with a frozen greedy
continuation. Update only the sampled decision using the downstream result.
This keeps the existing common-prompt objective valid. Full trajectory
training needs per-turn prompt reconstruction, episode-level advantages
and explicit action masks. Never score shell output as a sampled action.

## 6. Decide whether to scale

Use the same dev requests, deadlines and token limits for the untouched
parent, supervised model, additional supervised training at matched
compute and GRPO. Report greedy success on both variants, success after
one public-feedback retry, failures by family, calls, tokens and p95
latency. Resample whole fixture families for uncertainty where enough
families exist. Keep hidden answers out of retries.

- Advance to interactive tasks at 85% paired greedy success on basic
  navigation and 75% on pipelines. Expand RL only after a five-point
  improvement in paired dev success over the matched supervised control,
  repeated with a second seed. Reject a regression exceeding two of the
  48 Rust dev pairs or a 5% rise in Rust validation loss versus the parent.
- Compare Bash alone, Bash plus fixed tools, and the same catalog with
  self-authored Rust tools on related request sequences. Charge compilation
  and lookup time. Reset mutable state between sequences. Require equal
  correctness before comparing latency. Test near-matches and one-offs.
- After 60% success on local multi-step repository tasks, freeze the agent
  and evaluate through [Harbor](https://docs.harborframework.com/) on
  [Terminal-Bench 2.1](https://www.tbench.ai/news/terminal-bench-2-1), then a
  pinned [3.0 release](https://www.tbench.ai/news/terminal-bench-3-0).
  Reserve official tasks, solutions, traces and verifiers for evaluation
  only. Reset memory and mutable tools between trials. Record benchmark
  version, allowed tools, network settings, budgets, attempts and exclusions.
  Label restricted runs and subsets separately from full benchmark scores.
