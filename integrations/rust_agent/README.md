# Rust agent interfaces v1

These interfaces connect the [training design](../../docs/rust-coding-agent.md)
to local tools. Run Python modules from the repo root with Python 3.11+.
Keep generated artifacts under ignored `data/`. Use UTF-8 JSON and one
object per line in JSONL. Versioned JSONL objects contain integer `version: 1`.
All SHA-256 values are lowercase hex over exact file bytes. Fail on
incompatible versions, changed digests, invalid IDs and inconsistent shapes.
The synthetic [fixtures](fixtures/) exercise interchange without any private data.

See the [126M Muon pilot](muon/README.md) for the optimizer comparison and GPU checks.

## Splits and provenance

[router-split.json](router-split.json) pins first-parent Git history.
Use only the committed `train_revision` tree and its lockfile for training,
tokenizer fitting and retrieval during training. Reserve the 100 commits
in `train_revision..dev_end` for dev, the next 100 in `dev_end..test_end`
for test. Both ranges exclude their left endpoint. Ignore local working
tree edits. Read historical task contexts from the change's first parent.
No solution blobs, hidden tests, diffs, future docs or assessment feedback
enter prompts, tokenization training or retrieval. Exclude Router forks and
mirrors from general inputs. Split other sources by repository or crate
family before fitting. Deduplicate across splits and keep the provenance of
each retained document. Reject secrets, review licenses and keep source local.

## Tokenizer and dataset

`contracts.py` defines the exact special IDs, valid merge rules and reference
codec. Raw bytes map to 0–255. IDs 256–267 are reserved in this order.

    pad bos eos repo file fim_prefix fim_suffix fim_middle user assistant tool_call tool_result

Only the formatter inserts control tokens. Use byte BPE without normalization
or pretokenization. Each ordered pair in `merges` creates ID 268 + its zero-based
index, up to 16,384 total entries. Apply the lowest rank first, leftmost on
ties. Tokens may contain up to 4,096 bytes. Small pilots may have fewer entries.
Use the tokenizer's actual `vocab_size` for the tied model embedding.

The data producer writes a directory with `tokenizer.json`, `dataset.json`,
JSONL shards and a provenance manifest. File names below are relative to
that directory and must be simple basenames. An illustrative dataset follows.

```json
{"version":1,"sequence":1024,"vocab_size":16384,
 "tokenizer_sha256":"<digest>","split_sha256":"<digest of router-split.json>",
 "shards":[{"split":"train","file":"train.jsonl","sha256":"<digest>","rows":42,"valid_tokens":39000}]}
```

Allow extra provenance fields. Shard order then line order fixes sample order.
Split values are `train` and `validation`. Evaluation tasks stay separate.
Each row has a unique string `id`, `version`, `tokens`, `loss_mask` and `starts`.
See [rows.jsonl](fixtures/rows.jsonl) and `contracts.validate_row`.
For sequence length S store S+1 integer IDs and S binary weights. Weight i
scores target tokens[i+1] given input tokens[i]. Every segment starts with
BOS and ends with EOS, listed by ascending zero-based BOS offsets in
`starts`. Right-pad with PAD. Never predict PAD or BOS. Every segment must
have at least one supervised target. For infill the order is BOS, fim_prefix,
prefix, fim_suffix, suffix, fim_middle, answer, EOS. Supervise the answer
and EOS for completion tasks. Split long files into complete framed chunks.

Packing is a storage format. Give each segment independent causal attention
and restart positions at zero. The reference loader expands segments to
separate right-padded batch rows. Never assume a loss mask isolates attention.

## Training and restart

The framework exposes
`RotaryDecoder::weighted_loss(tokens: IndexTensor, targets: IndexTensor, weights: TensorExpr<f32>, precision: ValueDType) -> Result<TensorExpr<f32>>`.
All three inputs have shape [batch, sequence]. This returns the **sum**
of indexed cross-entropy times weights. For an update with N supervised
targets across all microbatches, feed each weight as mask[i]/N. Reject
N = 0 before starting the update. Clip once and apply one AdamW step.
The default recipe uses token-based warmup and cosine decay. Count
supervised targets for scheduling. Record padded positions separately.

Publish immutable checkpoint directories by rename after a successful update.
Include `model/` as the existing NamedParameters archive with the serialized
`tnsr_lm::ModelConfig`, `optimizer/` as an archive with `first.<name>` and
`second.<name>` FP32 tensors, and `state.json`. State must identify version,
tokenizer_sha256, dataset_sha256, split_sha256, optimizer settings and groups,
schedule, sequence, initialization seed, completed step, cumulative valid_tokens
and the next data cursor. Sequential v1 sampling has no mutable RNG.
Reject mismatches before continuing. Generation needs only model and state
plus the matching tokenizer. The early byte-infill checkpoints are separate.

Dense checkpoints use v1, looped checkpoints use v2 and explicit attention
settings use v3. See the [long-context experiment](../../docs/rust-agent-context.md)
for model compatibility and the training flags required on resume.

## Evaluation and generation

Each private task in JSONL contains `version`, unique string `id`, `split`
(dev or test), `kind` (infill, repair or repository), `prompt` (UTF-8
instruction/context), `prefix` and `suffix` (UTF-8 around a single edit),
and `max_new_tokens` (positive integer). Additional private fields are owned
by the evaluator. Render BOS, user, encoded prompt, fim_prefix, encoded
prefix, fim_suffix, encoded suffix, fim_middle. Omit user and prompt if
empty. Keep answer and hidden checks private. Never silently truncate.
A generator reads one JSON request per line on stdin, emits one JSON
response per line on stdout and logs to stderr. Use greedy decoding.

```json
{"version":1,"id":"example","prompt_ids":[257,261,268,262,263],"max_new_tokens":3,"stop_ids":[258]}
{"version":1,"id":"example","generated_ids":[40,41]}
```

The response echoes the exact ID and omits the prompt and stop token.
Reject unrecognized controls, invalid bytes for a Rust edit and excess output.
Keep the initial attempt separate from at most two repair attempts.
Only compiler and public test diagnostics may enter a repair prompt. Report
all denominators, failures, timeouts, token counts and wall time. Execute
generated code only in an isolated runner. Never run arbitrary repository
commands from a task file.

## Running the local checks

Build a small dataset with the [offline corpus tool](corpus/README.md).
The [evaluation harness](evaluation/README.md) has separate commands to
test scoring, freeze Router tasks, and evaluate a generator. Use an output
directory outside the Git worktrees for durable local artifacts.

```sh
cargo run --release --example rust_agent -- inspect data/pilot
cargo build --release --features cuda --example rust_agent
python3 -m integrations.rust_agent.qualify target/release/examples/rust_agent
python3 -m unittest discover -s integrations/rust_agent -t .
```

The CUDA qualification uses a temporary synthetic dataset and one-layer
network. Two updates use a different target count in each batch. It resumes
from update one in a fresh process and compares the second loss, norm,
validation loss, cursor, weights and optimizer state. Weights and metadata
must match byte for byte. The allowed absolute difference for FP32 Adam
moments is 1e-9. The check also exercises greedy decoding and rejects a
different seed and a changed shard. All synthetic checkpoints are discarded.

On SM89 or newer, append `--native-fp8` to the qualification command to
compare uncached FP8 training with a cached FP8 restart. The check verifies
the six FP8 projections and both gradients per projection, two cache hits,
one miss and zero complete executions during forward-only validation.

### Bounded training example

```sh
target/release/examples/rust_agent train data/pilot data/run --steps 2 --rows-per-update 2 --interval 1
target/release/examples/rust_agent train data/pilot data/run --steps 1 --rows-per-update 2 --resume data/run/step-2
target/release/examples/rust_agent generate data/run/step-3 data/pilot/tokenizer.json
```

These commands are opt-in. The default model has one layer and width 64.
Pass `--full` to select the 16-layer architecture with the dataset vocabulary.
Use a sequence length divisible by 64, up to 8,192. The trainer uses the
BF16 streaming path. `--rows-per-update` controls how many dataset rows
contribute to one optimizer step. `--microbatch-rows` sets the number of
independent segments per graph execution and defaults to one. For example,
`--rows-per-update 8 --microbatch-rows 2` executes four graphs for eight
single-segment causal rows while keeping one update and one clipping step.

Training and validation preserve segment order. Each execution contains
only causal segments or only infill segments, so the loss for each
objective stays separate. At objective changes and group boundaries the
trainer fills unused lanes with zero-weight padding. The metrics field
`positions` includes these lanes. The checkpoint cursor and padding counters
retain their dataset semantics. Keep the same microbatch width on resume
because it affects floating-point reduction order. Older checkpoints use
width one. Wider batches consume additional device memory.

By default the cosine schedule uses the supervised targets in a single pass.
Use `--schedule-targets` to give a short pilot the same horizon as a longer
run. The trainer rejects requests that exceed the remaining complete batches.
Resume requires the same configuration, split, dataset and tokenizer.

### Opt-in execution settings

For a dataset of width 1,024, try `--sequence-buckets 512,1024`. Each
microbatch runs at the smallest listed length that fits its longest segment.
This removes trailing padding while preserving order and segment boundaries.
Lengths must increase in multiples of 64 and end at the dataset width. Every
length gets its own compiled executor and workspace. All share one optimizer.
Start with two lengths and check peak memory before adding more.

At each checkpoint the trainer reports loss on the first four validation
rows if available. Set `--validation-rows` to change the prefix.

| Flag | Effect |
| --- | --- |
| `--autotune-matmuls` | Time eligible BF16 matrix kernels at setup. This can change on resume. |
| `--native-fp8` | Use [dynamic FP8 projections](../../docs/fp8-training.md) on SM89+. Repeat on resume. These projections bypass the BF16 tuner. |
| `--fp8-weight-cache` | Requires `--native-fp8`. Reuse packed weights across microbatches in the same bucket and update. This can change on resume. |
| `--defer-loss-readback` | Collect losses on the device. Read them together and check finiteness before the optimizer update or at the end of a validation group. |
| `--forward-only-validation` | Run the kernels needed for validation loss and defer its readback. By default validation also runs backward and discards gradients. |
| `--async-checkpoint` | Allow one detached snapshot to publish on a background thread. Copying state to the host stays synchronous. The trainer waits for outstanding writes before exiting. |

When tuning or running FP8, inspect `execution_plan=` on stderr or
`execution_plans` on the first training row of `--metrics`. Each bucket
reports setup seconds, FP8 projection and cache sizes, BF16 program count,
tuning decisions, in-memory cache hits and replacements. To reuse decisions
across runs, set `TNSR_AUTOTUNE_CACHE_DIR` to a writable directory. Check
`autotune_reports` for `disk=hit`. When tuning is enabled an empty array
means no BF16 products reached search. Native FP8 may cover all eligible
projections. The agent streams attention and has no separate softmax kernel
to tune.

With FP8 weight caching, `fp8_weight_cache_hits` and `fp8_weight_cache_misses`
count complete graph executions across buckets for each update or validation
group. Forward-only validation reports zero for both. A single microbatch
per update generally pays for the extra cache memory without any reuse.

Keep the same bucket list and forward-only setting on resume. Both can affect
graph lowering. Readback and publication timing can change independently.
When qualifying these options, keep the seed, dataset prefix, rows per
update and validation examples fixed. Compare target counts, losses, gradient
norms and resumed weights before comparing supervised targets per second.

### Estimate memory before running

This command builds with CUDA support and only plans a graph on the host.

```sh
cargo run --features cuda --example rotary_decoder_probe -- 1024 --model 126m \
  --plan-only --streaming-swiglu --window 512 --global-every 4 \
  --budget-mib 16384 --reserve-mib 2048
```

Repeat with `--checkpoint-blocks 2 --packed-moments` to estimate the
combined effect of replay and lower-precision optimizer storage. The budget
covers logical tensors for one graph. Actual device memory also depends on
kernel fusion, allocation reuse, extra bucket workspaces and runtime overhead.
Packed moments change optimizer numerics. Compare validation loss separately.

The experimental `tnsr_lm::Decoder::chunked_weighted_loss` API splits the
vocabulary projection along the token axis. Apply
`tnsr_nn::checkpoint_linear_logits` after differentiation to replay logits for backward.
It uses a separate replay schedule and cannot yet be combined with FFN or
block replay. The trainer still uses the standard weighted loss.

### Generation

`generate` reads JSONL. The default CPU FP32 reference recomputes the prefix.
Use `--cached` for incremental CPU decoding or `--cuda --batch-size 8` for
batched GPU decoding in a CUDA build. Set the evaluator context to the
checkpoint sequence length. See the [inference interfaces](../../docs/inference-architectures.md).

## Measuring real-data pilots

The [pilot report](../../docs/rust-agent-pilot.md) includes commands for
one-example reconstruction, train-only unigram and bigram baselines and
a matched full-model comparison. Use `--validate-initial` to run the same
validation prefix before the first requested update, including on resume.
Set `--validation-rows` to cover the full split when comparing to the baselines.
Pass `--metrics PATH` to create a new JSONL log. Each record includes
step, split, elapsed seconds, processed positions, mean loss, and the
target count and mean loss for each objective. An absent objective has
zero targets and null loss. Training loss precedes the numbered update.
Validation loss follows the indicated number of completed updates.

## Scaling study

The [study runner](scaling/README.md) freezes the data, dev suites, trainer
and hardware measurements, then collects checkpoints at equal update
counts and elapsed training-time thresholds. The [experiment record](../../docs/rust-agent-scaling.md)
includes measured memory, throughput and calibration results.
