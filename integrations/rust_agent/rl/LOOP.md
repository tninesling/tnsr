# Bounded GRPO runs for the Rust decoder

This coordinator uses the local trainer for cached CPU or CUDA generation, binary verifier rewards and a persistent Adam update. Every round uses the last promoted policy. The original checkpoint stays fixed for reference scoring. Keep raw trajectories, task data and checkpoints on this machine.

## Pilot

Start from a new supervised or pretrained checkpoint with at least 512 context positions, its tokenizer and a trainer built from the integrated changes. The following example previews a two-round plan without writing files. Change the checkpoint to the appropriate parent for each experiment. Use separate output directories for controls.

```bash
set -eu
umask 077
store="$HOME/Documents/tnsr"
py="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"
export PYTHONPATH="$PWD:$store/runs/rust-day/deps" RAYON_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
trainer="$PWD/target/release/examples/rust_agent"
parent="$store/dense45-2026-12-19/control/paired/step-306"
tokenizer="$store/runs/rust-day/tokenizer.json"
bank="$store/dense45-2026-12-19/collection/reward"
out="$store/rl-2026-12-19/paired-pilot"
"$py" -m integrations.rust_agent.rl.loop "$trainer" "$parent" "$tokenizer" "$out" \
  --rounds 2 --limit 32 --samples 8 --workers 2 --seed 1219 --reward-bank "$bank"
```

Add `--run` to execute on CPU. Add both `--run --cuda` to train on an available CUDA device with a CUDA build. The launcher checks GPU activity before the first sample batch and again before each CUDA update. It does not reserve the device. CPU smoke tests can use `--limit 7 --samples 4`. These small samples verify mechanics only. Do not run both backends in one experiment.

Defaults are temperature 0.8, learning rate 0.000001, ratio clip 0.2, reference penalty 0.01 and one epoch per eligible batch. Each sampling round uses at most 32 prompts by default. An 8-candidate, 100-round run produces up to 25,600 samples. The upper bound covers attempts, including skipped updates. Budget about 535 MB per successful round for 45M FP32 parameters and two optimizer moments, plus logs and trajectories. There is no wall-clock time limit. Measure a short pilot before budgeting compute.

## Batched CUDA inference

Build with `cargo build --release --features cuda --example rust_agent` and make the matching cuBLAS shared library available to the dynamic loader. Add `--cuda-inference 64` to either the loop or the rollout command to move generation and frozen-reference forward passes to CUDA. The separate `--cuda` option on the loop controls optimizer updates. Preview the plan before using `--run`. Keep an exclusive GPU reservation through both forward passes and any optimizer step. Changing the decoder binary, backend or batch setting changes the run identity.

The decoder handles one batch of 1–128 requests per forward stream. Repeated prompts within a batch share their initial cache. Each response has its own history and random generator. Sampling, full-vocabulary log normalization, and sandboxed Rust checks stay on the CPU. `--workers` still controls the Rust verifier pool. The model and KV state stay on the GPU for the duration of each command. Each logical layer has a separate cache, including repeated layers. Storage is reserved for the full configured run context even for windowed layers. Allow `8 × batch × context × logical_layers × kv_heads × head_dim` bytes for the FP32 cache plus weights and scratch. Reduce the batch for long contexts.

For offline JSONL clients, `generate --cuda` and `score-actions --cuda` read up to `--batch-size` requests or EOF before replying in input order. Set the batch size to one for interactive use. Use fixed action sequences to compare log probabilities across devices. Floating-point reduction order can change sampled continuations even with identical seeds.

## Reuse CUDA workers across rounds

For a new experiment, append these options to the preview command above. The loop still requires `--run` to apply updates.

```bash
--cuda --cuda-inference 64 --resident --resident-reference 16
```

- `--resident` launches a GRPO process at the first eligible update. It retains the policy, Adam moments and one training graph. A change in padded sequence width rebuilds the graph. Tied rounds skip the update. Every successful update still writes a complete checkpoint and verifies its parent. A worker failure aborts the provisional round.
- `--resident-reference 16` adds a frozen CUDA scorer that processes up to 16 distinct trajectories at once. Its KV allocation is additional to the optimizer and generation process. Omit this flag to release the scorer after each round. Policy generation still reloads the most recent published weights each round.
- Hold the device reservation from loop launch through worker exit. The idle guard recognizes only the subprocess IDs owned by this loop. To share the card, bound the turn with `--rounds` and resume at the next turn with the same configuration and a higher total. Rebuilding the trainer or changing worker settings changes the run identity.
- Both workers are optional. To measure startup costs, warm updates, numerical differences or device kernels on saved batches, see [worker profiling](BENCH_WORKER.md).

The separate [adaptive temperature experiment](SAMPLING.md) is off by default. Compare compiled-but-wrong candidates and pass counts as well as eligible groups before deciding whether to enable it.

## Adaptive difficulty

Start with the middle pool. After a batch with a pass fraction below 25%, move down one pool. Above 75%, move up one. Otherwise stay on the same pool while useful variation exists. A mid-range batch with no eligible group steps down or, from the easiest pool, up. At an endpoint, outward moves stay at the endpoint.

1. The reserved original training pool starts after all 960 supervised tasks. It contains 576 tasks with 48 held-back training parameter pairs.
2. The bridge pool contains 576 changes to requirements based on those reserved parameters.
3. With `--reward-bank`, the 10,000 verified training tasks add four more pools in level order, each with 2,500 tasks.

Sampling progresses through each pool separately. A partial batch consumes the tail before cycling. Each round starts at seed `seed + (round - 1) * limit * samples`. IDs, prompts, reward statuses, generator file digests, the trainer and checkpoint digests are checked before promoting an update. All-tied groups and groups with timeouts produce no update. The score is one for a hidden pass and zero otherwise. A batch without an eligible group still consumes its round and seed range.

## Inspect and continue

- `plan.json` fixes all settings except worker count and the total round cap. The output path and input paths are part of this identity.
- `round-0001/report.json` records per-prompt outcomes. A mixed, timeout-free group is eligible. `groups.jsonl` stores eligible on-policy trajectories and aligned reference scores, including sampled stops. The update log and `updated/` are present only when an optimizer update occurred.
- `progress.json` records the latest promoted checkpoint, number of completed rounds, successful update batches, optimizer steps, timings, pass fractions, and per-round metadata. The sampled KL estimate uses behavior and reference log probabilities on eligible responses before each update. It is conditional on selection. Training pass rates change with the selected pool and cannot establish transfer.
- On interruption, re-run the command with the **original** parent, `--run --resume` and the desired total `--rounds` cap, up to 100. Increasing 2 to 10 adds eight rounds. A file lock prevents concurrent writers. A whole round is promoted by directory rename before publication of progress. Resume reconstructs the latest complete round and checks provenance and the latest checkpoint. Unpublished work is ignored and resampled using its original seed window. Do not edit completed rounds.
- Run separate evaluation on a fixed development panel at each chosen checkpoint. Keep validation, development and final test outputs outside the optimizer. Compare the initial and updated policies on both versions of changed requirements, first-attempt passes, diverse attempts and language retention.

See [single-batch details](../../../examples/rust_agent/GRPO.md) and [training data](../expansion/README.md).

## Development evaluation and local pilot launcher

[Design PDF](../../../output/pdf/tnsr-rust-rl-design.pdf) · [Figure source](../../../docs/render_rust_rl.py)

On the December 19 workstation, the [launcher](pilot.sh) expects this checkout at `~/code/tnsr-dec19-rl-pilot`, the pinned trainer, CUDA test binary and their checksum file under `~/Documents/tnsr/rl-2026-12-19`. Running it without arguments previews the plan. Wait for the paired checkpoint and an available GPU. Run `pilot.sh parent`, then `pilot.sh run`, then `pilot.sh child` to measure both checkpoints around the two-round trial. The GPU path requires both hardware tests to pass. Use `pilot.sh resume 2` after an interrupted run that has already created a plan. Nothing runs automatically.

For other experiments the assessment module can be used independently. The following command takes the paths defined in the pilot example above and writes to a fresh output directory.

```bash
"$py" -m integrations.rust_agent.rl.assess "$trainer" "$parent" "$tokenizer" "$store/rl-2026-12-19/dev-baseline" \
    --workers 2 --samples 8 --apollo "$store/night-2026-12-18/followup"
```

The evaluator uses only the development split. It records greedy compilation and success for original, paraphrased and changed requirements. A second attempt can see a public check failure or a compiler diagnostic on the proposed body. No private failure triggers an additional turn. The sampled panel covers only the 96 paraphrased and changed prompts. The agreement probe covers 96 subject/verb choices and optional Apollo reference scoring uses 100 development tasks. Summaries and individual responses stay in the evaluation directory. No optimizer input is generated.
