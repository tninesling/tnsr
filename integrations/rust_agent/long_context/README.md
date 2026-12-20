# Long-context Rust pilot

Measure the cost and quality of a 512-token sliding window with every fourth
layer global. Start both 45M arms from the same dense weights. Keep the
tokenizer, input order, supervised targets, optimizer, seed and 8,192 positions
per update matched. Use 4, 2 and 1 rows per update at 2K, 4K and 8K.
One row contains one continuous document. The trainer executes packed
segments separately, so joining unrelated short rows does not teach retrieval
across them.

The [design](../../../docs/rust-agent-context.md) covers the attention
schedule and FFN recomputation. Grouped queries change the weight shapes
and need a separate experiment. The six work areas are [packing](packing/),
[dependency sources](sources/), [linked examples](examples/),
[quality evaluation](eval/), [device measurements](bench/) and
[checkpoint preflight](schedule/).

## Rebuild locally

From the checkout root, use a new local output directory. The external inputs
are the existing screened archives in Documents. Never add the data, weights
or generated prompts to Git. The code below does CPU preparation only.

```sh
set -eu
umask 077
store="$HOME/Documents/tnsr"
out="$store/long-context-rebuild"
mkdir "$out"
export PYTHONPATH="$store/runs/rust-day/deps"
export RAYON_NUM_THREADS=2
m=integrations.rust_agent.long_context
tokenizer="$store/runs/rust-day/tokenizer.json"
policy="$store/rust-data/split-v2/policy.json"
python3 -B -m "$m.inventory" "$store" "$out/base"
python3 -B -m "$m.sources.collect" "$store" "$out/sources"
python3 -B -m "$m.sources.supplement" "$out/base" "$out/sources" "$out/sources/supplement"
helper=integrations/rust_agent/long_context/examples/Cargo.toml
cargo build --offline --locked --release --manifest-path "$helper" --target-dir target/rust-links
python3 -B -m "$m.examples.build" "$store" target/rust-links/release/tnsr-rust-links "$out/examples"
python3 -B -m "$m.packing" --policy "$policy" --tokenizer "$tokenizer" --output "$out/control" \
  --input "$out/base/train.jsonl" "$out/base/validation.jsonl"
python3 -B -m "$m.packing" --progressive --policy "$policy" --tokenizer "$tokenizer" \
  --output "$out/stages" --input "$out/examples/train.jsonl" "$out/base/train.jsonl" \
  "$out/sources/supplement/train.jsonl" "$out/base/validation.jsonl"
python3 -B -m "$m.audit" "$out" > "$out/audit.json"
python3 -B -m "$m.eval" build --tokenizer "$tokenizer" --output "$out/eval"
python3 -B -m "$m.bench" --output "$out/bench"
```

The inventory recovers complete documents by path, family and digest from
the approved bank. It checks the Router revision and excludes development
answers. The v2 policy retires Apollo Compiler and Parser from validation.
Those repositories are training sources only. Existing weights have already
seen some of this material. Use the held families and frozen distance tests
for comparisons.

* **control/** contains alternate packings for independent experiments. They
  reuse the same underlying files across lengths. Never add those token
  counts together as unique training material.
* **stages/** is the progressive curriculum for both dense and hybrid arms.
  It reserves paired files, assigns each remaining training document to the
  longest full context it fits, and drops short tails. This trades some
  coverage for a clear accounting of source exposure.
* **audit.json** checks matched validation data and verifies source file
  digests do not recur across training stages. File hashes and line overlap
  cannot detect every semantic clone.

## Before allocating the GPU

Build the trainer and probe from the same worktree. Set `foundation` to the
chosen immutable 45M checkpoint. The plan command validates the data and writes
a JSON plan without starting any update.

```sh
cargo build --release --locked --offline --features cuda --example rust_agent --example rotary_decoder_probe
python3 -B -m "$m.schedule" --datasets "$out/stages" --foundation "$foundation" \
  --output "$out/pilot" --plan "$out/pilot-plan.json" --inspect
```

Use the [device procedure](bench/README.md) only when the card is free.
Confirm the real oracle runs, compare memory headroom and throughput, and
check loss and gradient norm parity within each attention policy. Apply
`--checkpoint-ffn` symmetrically if the measurements justify it. Use
`--init-from` when context, data or attention changes. Use `--resume` only
for a matching interrupted stage.

The initial 100 updates per arm and length are a pipeline and stability
check. Compare held-out validation loss within each length and score the
[retrieval panel](eval/README.md) at matched checkpoint lengths. A positive
result still needs separate free-generation, compile and Rust test pass rates.
