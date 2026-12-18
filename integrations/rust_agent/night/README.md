# Rust overnight study

The goal is to see how well locally trained rotary decoders can fill a
short Rust function body from a user instruction and a signature. Every
training example and task targets Rust. The existing Python integration
handles data preparation, job control, scoring and reporting.

## December 18 run

The 32M checkpoint selected on development data passed 480 of 560 main
cases. All 480 familiar cases passed, while all 80 reserved combinations
failed. It also passed 112 of 112 expanded-template cases and none of
21 handwritten requests. The strongest 126M stage endpoint passed 476 of
560 main cases and one handwritten task. Neither size solved a reserved
combination. The selected 32M step preceded the end of focused training
by 20 minutes. The last checkpoint regressed to 450 of 560.

Removing the final instruction from the same 480 familiar requests cut
passes to 145. Rewording the requests dropped the count to 174. Next,
vary instruction style and operation structure independently and require
transfer to fresh, handwritten functions before a longer run. See the
local report in `data/rust-night/rust-overnight.pdf` and the offline
viewer in `data/rust-night/explore.html`.

## Evaluation contract

- The byte BPE comes from the earlier 1K Rust corpus. The vocabulary has
  16,384 entries. Each 128-position row contains one instruction, a
  prefix and suffix, an answer and EOS. Only the answer and EOS are scored.
  The trainer labels this user-prefixed format causal in its JSONL. Use
  the aggregate loss for this study.
- The pilot pool contains 25,200 tasks, a development set of 84 and a
  main test of 560. Operand pairs are partitioned within each category
  before generation. Development and test prompts have distinct lead-ins.
  Six test families use familiar templates. The last 80 cases use two
  reserved compositions. Repeated training draws are logged as exposures.
- The broader pool adds 42,000 examples, 70 development tasks and 112
  final phrasing and function-name variants. A separate 21-item probe
  uses handwritten prompts, including the sum-even example. It is a
  diagnostic set. The probe is small, and some operations were practiced.
- Each reference is compiled in a batch of independent Rust modules with
  constant assertions against independently computed answers. The
  generated tasks include representative E0425 and E0308 diagnostics.
  This is a single-response repair test. Error messages are templated
  after checking representative compiler errors. The model does not
  actually invoke a compiler.
- Model outputs are greedy, with a fresh KV cache per request. Each
  expression or block passes a lexical and delimiter filter before
  isolated metadata-only compilation with hidden assertions. Bubblewrap
  and rustc are required. No generated binary is executed. Invalid edits,
  compilation errors, assertion failures and timeouts count as failures.
  Sampled input cases cannot prove correctness on all inputs.
- 32M and 126M start from scratch at seed 42 with 16 examples per AdamW
  update. Both train on the same stream for 30 update minutes, also
  recording 1,000 and 4,000 updates. Each size's best development
  checkpoint initializes its own 90-minute larger mixture run. The
  weights-only `--init-from` starts a fresh optimizer, cursor and
  schedule. Use `--resume` only for a true restart of an unchanged run.
- The best of both broader runs receives a final stage of up to 110
  minutes. Group weights are one plus the number of development failures
  divided by three, rounded up and capped at four. Repair receives weight
  four, combinations at least two. All broader and focused checkpoints
  are eligible for final selection by combined passes on 154 development
  cases, then smaller size, then lower loss on the original development
  set. The winner is frozen in `SELECTED` before any model sees the
  final tests. Both 30-minute endpoints are scored for context.

## Local artifacts

The default directory is `data/rust-night`. Its scripts use paths
relative to the repository root. Run from there and keep the directory
local. Training logs, model weights, prompts and outputs are ignored by
Git. The published measurements are computed from saved per-task scores
and training logs. They are checked against the corpus, binaries, model
weights and recorded checkpoint identities.

```sh
python3 -m integrations.rust_agent.night.ask "Find x times 7 plus 4"
python3 -m integrations.rust_agent.night.ask --name sum_even --argument 'values: &[i32]' "Return the sum of all even numbers."
```

These commands print generated code only. The default appends the
training instruction requesting a missing expression. Add `--raw` to
use the original request verbatim. The CLI also accepts
`--checkpoint data/rust-night/<stage>/step-<update>` and `--returns`.

## Reproduction on another local root

Use an empty root. These commands use many GPU hours and tens of GiB.
The original overnight job kept a copy of the previous study's trainer
for both fresh pilots. Only the later stages needed the new init flag.

```sh
set -e
d=data/rust-night-new
mkdir "$d"
cp data/scaling-v1/corpus/tokenizer.json "$d"
cp data/scaling-v1/rust_agent "$d/trainer"
cp data/scaling-v1/eval_cpu "$d/eval_cpu"
cargo build --offline --release --features cuda --example rust_agent
cp target/release/examples/rust_agent "$d/finetune"
python3 -m integrations.rust_agent.night.build "$d" --rows 400000
python3 -m integrations.rust_agent.night.extended "$d"
python3 -m integrations.rust_agent.night.challenge "$d"
python3 -m integrations.rust_agent.night.run "$d"
python3 -m integrations.rust_agent.night.stages "$d" --deadline "$(date -d '+5 hours 30 minutes' +%s)"
```

The deadline limits how much time the last stage can request. The
overnight deployment additionally put a hard runtime limit on the user
service. The scoring and publication steps are CPU-only. Rebuild the
PDF with the runtime that has ReportLab, pypdf, Liberation fonts and
Poppler installed.

```sh
python3 -m integrations.rust_agent.night.endpoints data/rust-night
python3 -m integrations.rust_agent.night.sensitivity data/rust-night
python3 -m integrations.rust_agent.night.report data/rust-night
python3 -m integrations.rust_agent.night.dashboard data/rust-night
```

The optional first command scores the last broader and focused checkpoints
only after the primary comparisons finish. This adds a paired endpoint
analysis to the report. It cannot change model selection.
The optional second command runs post-selection diagnostics on 480
familiar requests and 21 handwritten ones. It changes names and wording
while keeping behavioral checks fixed. The last command creates
`explore.html`, a self-contained local viewer of answers and failures.
Re-run the report before rebuilding the viewer when adding new scores.

The PDF builder reads `finished.json`, audits checkpoints, writes
`measurements.json` and renders `rust-overnight.pdf` and PNG proofs under
`pages/`. The optional `night.publish` waits for the completion marker
with a bounded deadline. It never starts another training job.
