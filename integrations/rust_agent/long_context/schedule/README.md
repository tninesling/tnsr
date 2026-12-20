# Matched 45M context pilot

This is a CPU preflight and JSON command generator. It never invokes a training
command. Use the current Rust trainer, built with CUDA support, when running
the pilot later. Use a verified build from the context worktree because the
earlier trainer lacks the new flags.

From the repository root, set `PACKS` to the directory containing
`2048/`, `4096/` and `8192/`, and `FOUNDATION` to a completed dense 45M
checkpoint. The training output path must be fresh and independent of the
new plan file.

```sh
python3 -m integrations.rust_agent.long_context.schedule \
  --datasets "$PACKS" --foundation "$FOUNDATION" \
  --trainer target/release/examples/rust_agent --inspect \
  --output "$EXPERIMENT/pilot" --plan "$EXPERIMENT/pilot-plan.json"
python3 -m unittest integrations.rust_agent.long_context.schedule.test_schedule
```

The preflight checks the tokenizer, Router split, dataset, lineage and shard
hashes, family isolation, pilot row order, available targets, exact model
shape, weight file size and context settings. It records the initial
weights hash and the executable hash when present. Use `--inspect` for
the trainer's full row checks. Omitting that flag allows planning before
building the trainer. Regenerate the plan if the data, checkpoint, binary or
paths change. Do not run a pilot until the GPU correctness and memory probes
succeed and the card is free.

The default plan contains six sequential argv arrays. Both arms start from
the same initial weights. At each context increase each arm loads its own
previous checkpoint via `--init-from`, which resets AdamW and the schedule.
Each stage uses its own full shard target count as the cosine horizon.
The first 100 updates follow the full schedule, so they may include warmup.
The peak is 3e-5 with seed 42. Each update processes 8,192 positions in
four, two or one rows. Padding and unsupervised EOS positions affect the
target count. Both arms see the same prefixes, including validation.
The hybrid arm uses a 512-token local window and every fourth layer is global.
Add `--checkpoint-ffn` to apply recomputation to both arms. Leave it off
until device measurements establish a benefit. The planner does not import
weights into a grouped-query architecture.

For a partial stage, replace `--foundation` with `--resume`, choose a fresh
output and plan, and pass the same settings including `--steps` (the desired
total per stage). This produces only the matching arm and stage with its
remaining step count. Recovery verifies the optimizer archive, data cursor,
target and padding counters, attention, optimizer, FFN and learning rate
settings. If later commands in the original plan depended on the interrupted
stage, update their initialization paths to the new checkpoint. The checkpoint
does not record a parent weight hash, so preserve the plan and checkpoint
history to establish ancestry.
