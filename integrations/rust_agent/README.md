# Rust agent interfaces v1

These interfaces connect the [training design](../../docs/rust-coding-agent.md)
to local tools. Run Python modules from the repo root with Python 3.11+.
Keep generated artifacts under ignored `data/`. Use UTF-8 JSON and one
object per line in JSONL. Versioned objects contain integer `version: 1`.
All SHA-256 values are lowercase hex over exact file bytes. Fail on
incompatible versions, changed digests, invalid IDs and inconsistent shapes.
The synthetic [fixtures](fixtures/) exercise interchange without any private data.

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
RotaryDecoderConfig, `optimizer/` as an archive with `first.<name>` and
`second.<name>` FP32 tensors, and `state.json`. State must identify version,
tokenizer_sha256, dataset_sha256, split_sha256, optimizer settings and groups,
schedule, sequence, initialization seed, completed step, cumulative valid_tokens
and the next data cursor. Sequential v1 sampling has no mutable RNG.
Reject mismatches before continuing. Generation needs only model and state
plus the matching tokenizer. The early byte-infill checkpoints are separate.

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
