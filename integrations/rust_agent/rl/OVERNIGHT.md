# December 18 Rust training plan

Use the local integration worktree on a CUDA host. The [collection](../collection/README.md), [pilot](README.md), [transfer panel](TRANSFER.md) and [GRPO trainer](../../../examples/rust_agent/GRPO.md) have separate reproduction instructions. All data and training artifacts are for local use.

## Launch

The preflight reads the data, checks the sandbox and prints the commands. It does not train. The prebuilt executables are in the ignored data directory. To rebuild, compile the release example once with the CUDA feature and once without, copying each executable immediately after building.

~~~bash
cd "$HOME/code/tnsr-night-integrate"
umask 077
store="$HOME/Documents/tnsr"
night="$store/night-2026-12-18"
py="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"
export PYTHONPATH="$PWD:$store/runs/rust-day/deps"
export RAYON_NUM_THREADS=3
"$py" -m integrations.rust_agent.rl.overnight "$night"
~~~

After the GPU handoff, the launch command is

~~~bash
"$py" -m integrations.rust_agent.rl.overnight "$night" --run
~~~

A new run creates a fresh directory under the night folder. The default name is `run`. Supply `--out` for another directory. Inspect the JSONL metrics and stage logs there. A guard checks device occupancy before each training segment. It cannot reserve the GPU against another process starting later. The GPU check samples utilization again for up to three seconds if the previous segment just released its memory. It still blocks on a busy device or another training process.

If the launcher stops between focused segments, add `--resume-focused STEP` with the last fully validated step. For example, `--resume-focused 250 --run` rechecks the evaluation files, checkpoint and validation results through step 250 before resuming with the saved optimizer at step 251. This preserves the original loss baseline. The flag is limited to the focused stage before the next segment starts. For other interruptions, identify the last fully validated checkpoint and inspect its metrics before using the next resume command from the plan. Each metrics path and destination checkpoint must be fresh.

## Experiment

1. Start both 32M continuations independently from foundation step 96,000. Process each pack once at 1,024 positions and eight rows per update. Each arm has 15,575 updates with an AdamW peak rate of 0.00003. Evaluate at steps 0, 250, 1,000, 5,000, 10,000 and 15,575. Resume retains Adam state and the original full-pack schedule.
2. Compare the Apollo-focused pack with the prior Rust control. Both have 124,600 rows, including 18,690 identical replay rows, and identical validation. They match on updates and context. They differ in supervised targets (80,183,567 focused and 85,502,999 control) and Rust content. Compare per-target loss, record wall time and avoid attributing the difference to one repository.
3. Give a separate child of the focused checkpoint the 1,000-update supervised warm-up used by pilot C. It uses 128 positions, 16 rows per update, 10% replay by targets, a peak rate of 0.00001 and a 5,383,677-target schedule. Save the direct continuation for comparison. The warm child does not replace its parent.
4. Check validation at every boundary. Stop on missing or nonfinite results or an English or Rust loss increase over 15% relative to that stage's start. This is a conservative guard chosen for this run. The trainer also checks finite training loss.
5. After each stage, score the frozen 100-task Apollo development suite by teacher-forced loss, then sample eight completions on each of 12 level-one and 12 level-two development prompts. The short warm-up may exclude Apollo examples. Compare only common task IDs and token-weight their losses. Report hidden-test success separately from loss. Leave the sealed test and the 96-task transfer panel untouched.

## One optional RL update

Review reward variation on **training** prompts for both direct and warm checkpoints before scaling up. With the variables above, run the following once per selected checkpoint, using a fresh directory and new seed for successive batches. Omit the update flag to measure rewards only.

~~~bash
"$py" -m integrations.rust_agent.rl.rollouts "$PWD/data/night-cpu" \
  "$night/run/warm/step-1000" "$store/runs/rust-day/tokenizer.json" \
  "$night/run/warm-batch-0" --split train --level 1 --samples 8 --limit 12 --update
~~~

This performs at most one CPU GRPO update with binary pass rewards. Keep the same seed and task IDs for paired arms. The sampler excludes groups with no variation or a checker timeout. The optimizer receives the prompt, sampled actions including EOS, behavior log probabilities and rewards. It never receives development answers, assertions or compiler diagnostics. Evaluation should use the same development prompts and seeds before and after. Adam moments reset on each invocation. Keep multi-step RL and GPU GRPO outside the automatic run until optimizer persistence and hardware validation are addressed.

## Pack rebuild

To create another copy of the matched packs in a new directory, retain the pinned local reading scripts and use

~~~bash
"$py" -m integrations.rust_agent.rl.night_pack "$store" \
  "$store/night-collection-v1/bank" "$store/night-rebuild" "$PWD/data/night-trainer"
~~~

The launcher also expects a verified pilot under the new directory's `pilot/problems` path. Generate it with the pilot preparation command in the README.
