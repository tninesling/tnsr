# A small coding agent trained in tnsr

For longer GPU runs on real source, see [Rust span pretraining](infill/README.md).
The smaller experiment below asks a GPT to edit one marked span, inspect the updated snippet
and decide when to stop. The starter dataset covers four Rust comparison
instructions (`equal`, `different`, `at most`, `at least`). It isolates edit
generation and stopping from the separate problems of finding a bug, choosing
a file and running tests. All changes happen in memory.

## Run from the repository root

```sh
cargo build --release --features cuda --example coding_agent
agent=target/release/examples/coding_agent
"$agent" train --output target/my-agent
"$agent" edit target/my-agent --task 'at most' \
    --prefix 'if size ' --before '>=' --suffix ' cap { return; }'
"$agent" eval target/my-agent
"$agent" eval target/my-agent --data examples/coding_agent/longer.jsonl
"$agent" eval target/my-agent --data examples/coding_agent/test.jsonl
```

The CUDA build requires a working PTX backend. Omit `--features cuda` to use
CPU. The checkpoint works on either backend. Choose a fresh output directory
for each run. The archive stores model weights and configuration only. Every
`train` invocation initializes a new model and optimizer.

## Supply edits

Pass `--data path/to/examples.jsonl` to train or evaluate. Each line represents
a single change, with whitespace preserved.

```json
{"task":"equal","prefix":"let ok = x ","before":"!=","suffix":" y;","after":"=="}
```

The model sees the instruction, prefix, suffix and current span separated by
control tokens outside the byte vocabulary. At inference the reference `after`
is available only to the scorer. A replacement consists of UTF-8 bytes followed
by an end token. A separate done token ends the episode. The next turn starts
with a fresh KV cache and the updated span. Invalid UTF-8, malformed actions,
unchanged replacements and failure to finish within three turns count as
failures. A score requires both exact text and a done action.

The model has 19,072 parameters, one layer, two heads, width 32, and a
64-token context. It uses learned absolute positions. We pad the combined
prefix and suffix to at least 32 bytes with a dedicated token to reduce shifts
in the edit position across snippets. The padding is visible to attention.
Training requires `task.len + max(32, prefix.len + suffix.len) + before.len +
after.len + 4 <= 64` in bytes. Oversized records fail with a line number.

Each record teaches two decisions, a replacement on the original span and
done on the corrected span. Loss is mean indexed cross-entropy over action
tokens only, including the end and done tokens. Padding in the last batch
has zero weight. The 24 training edits give 48 rows. Adam runs 40 epochs by
default with batch size 8, learning rate 0.004 and shuffle seed 42.

## Baseline and limitations

The CPU and RTX 4080 checkpoints both gave the following exact edit and
finish counts after reloading.

| Dataset | What changed | Completed |
| --- | --- | ---: |
| `eval.jsonl` | New single-letter variables | 12/12 |
| `longer.jsonl` | Longer identifiers | 12/12 |
| `test.jsonl` | New surrounding syntax, including loops and assertions | 11/12 |

The first two sets guided development. The original short-snippet model
scored 0/12 on longer identifiers. Adding more varied edits and aligning
the span helped. On the separate test set, the model stopped without changing
`while n != stop { n += 1; }` for the instruction `equal`. The task checks a
local operator change. It does not verify program behavior. All instructions
and replacement operators occur in training.

## Feedback for tnsr

Only 96 of 2,352 positions per epoch contribute to the loss. With
`Gpt::forward_with_logits_from`, the transformer sees the entire 49-token
sequence, then narrows to the final 7 positions before normalization and
vocabulary projection. The first retained logit predicts the earliest
possible action. Remaining prompt and padding positions still have zero
loss weight. Compare against the full projection with a fresh archive.

```sh
"$agent" train --full-logits --output target/full-agent
```

Release build, 240 updates, elapsed time inside the training loop including
first execution, gradient downloads and host Adam. Checkpoint I/O and runtime
initialization are excluded.

| Backend | Full projection | Last 7 positions |
| --- | ---: | ---: |
| Ryzen 7 3700X, one paired run | 9.977 s | 7.695 s |
| RTX 4080, median of seven runs after warmup | 0.428 s | 0.430 s |

CPU weights were byte-identical. On GPU the ranges overlapped (0.418–0.670 s
and 0.424–0.637 s respectively). The first GPU training run with the shorter
projection took 1.072 s. Repeated GPU runs with the same shuffle seed gave
slightly different final losses, but all seven shorter-projection runs made
the same test error. Timing and determinism should be rechecked at larger
batch and context sizes.

Two follow-up measurements would help decide where to optimize.

- Compare host Adam with `ptx::resident::ResidentAdam`. Reading gradients and
  updating on the host took about 58 ms in a typical 430 ms GPU run. Measure
  end-to-end time including synchronization and checkpoint readback.
- Compare cached GPU decoding at batch size one with grouped prompts. The
  12 test episodes took about 90 ms on a warm GPU versus 48 ms on CPU, and
  first-use compilation can dominate small evaluations.
