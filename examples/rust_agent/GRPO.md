# One GRPO update on a scored batch

Build with `cargo build --release --example rust_agent`. To sample actions from
the behavior checkpoint, send one JSON object per line to
`target/release/examples/rust_agent generate CHECKPOINT TOKENIZER --cached`.
For example, with a compatible tokenizer and context window

```json
{"version":1,"id":"p-0","prompt_ids":[257,97],"max_new_tokens":16,"stop_ids":[258],"sampling":{"temperature":0.8,"seed":42},"return_logprobs":true}
```

Use different seeds for each response. Score `generated_ids` with an external
verifier. Record `response_ids` and `old_logprobs` from that same reply, including
a sampled stop action. Group candidates by prompt and temperature. Keep evaluation
prompts separate. The following line illustrates the file format with dummy scores.

```json
{"version":1,"id":"p","prompt_ids":[257,97],"temperature":0.8,"candidates":[{"response_ids":[98,258],"old_logprobs":[-1.0,-2.0],"reward":1},{"response_ids":[99],"old_logprobs":[-0.5],"reward":0}]}
```

Use unique group IDs, at least two candidates each, and the checkpoint and tokenizer
used for sampling. The CLI checks tokenizer identity, context length, ID bounds,
finite values and alignment. It cannot verify the provenance of scores or probabilities.

```sh
target/release/examples/rust_agent grpo CHECKPOINT TOKENIZER GROUPS.jsonl NEW_CHECKPOINT \
  --lr 0.000001 --clip 0.2 --epochs 1
```

Each update standardizes rewards by group population standard deviation, skips
ties across a whole group, and averages the clipped surrogate over response
tokens, then candidates, then active groups. Prompt targets and padding get zero
weight. Each epoch accumulates the batch before one Adam step with global norm
clipping at 1. Up to eight epochs can reuse the frozen behavior probabilities.
With positive `--beta`, supply `ref_logprobs` for every candidate from a frozen
reference at the same temperature. The sampled KL term is
`exp(delta) - delta - 1`, where `delta = ref_logprob - current_logprob`.

The CPU path uses FP32. The optional `--features cuda` build adds `--cuda` for
mixed precision with 64-wide heads and sequence padding to full 64-token tiles.
Before using this path on a new GPU, run the opt-in hardware test.

```sh
cargo test --release --example rust_agent --features cuda cuda_grpo_raises_rewarded_log_odds -- --ignored
```

If all groups tie, the command emits counts and exits without a checkpoint.
By default each invocation starts Adam from scratch and writes a model-only
checkpoint. All outputs support generation and `train --init-from`. Supervised
`train --resume` is reserved for supervised checkpoints.

## Persistent GRPO on successive rollout batches

Use `--persistent` from the first update through the end of a run. Begin with a
supervised checkpoint and sample a fresh batch from each newly published
policy. On a free device add `--cuda` to both commands to train on CUDA.

```sh
agent=target/release/examples/rust_agent
"$agent" grpo SFT TOKENIZER FIRST.jsonl POLICY_1 --persistent --lr 1e-6
# Sample and score SECOND.jsonl from POLICY_1 before continuing.
"$agent" grpo POLICY_1 TOKENIZER SECOND.jsonl POLICY_2 --persistent --lr 1e-6
```

A supervised parent starts a new Adam trajectory. A GRPO parent must have the
same backend, learning rate, clipping ratio and KL coefficient. A model-only
GRPO checkpoint cannot resume Adam. After a tied batch, keep using the last
published policy. Never pass an existing directory as the output.

Each persistent checkpoint contains model weights, an `optimizer/` archive of
first and second moments keyed by tensor name, and `state.json`. The
`grpo.json` SHA-256 checksums bind these files together. The whole directory
is published after the updates succeed. `step` counts cumulative GRPO Adam
updates, including multiple epochs. `next_row`, `valid_tokens` and
`padded_positions` are cumulative, while `rows_per_update` and
`dataset_sha256` describe only the latest batch. The caller must track
which prompts have been sampled and retain the frozen reference for KL scoring.

A continuity test compares two steps on a fixed synthetic batch with saving and
restoring after the first step. Only run the second command on an idle GPU.

```sh
cargo test --release --example rust_agent persistent_cpu_matches_two_uninterrupted_steps
cargo test --release --features cuda --example rust_agent persistent_cuda_matches_two_uninterrupted_steps -- --ignored
```
