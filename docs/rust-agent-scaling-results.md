# Rust decoder quality at three minutes per run

**RTX 4080, 17 December 2026.** 32M had the lowest held-out
loss in both seeds (6.32 on average). It was the only size to beat a
bigram model trained on exactly the same code. For the original 126M
versus 250M choice, 126M processed 46% more targets and scored better
in both seeds. None of the ten checkpoints produced a compiling Rust
answer. Use 32M to test the edit recipe cheaply and keep 126M as the
candidate for a larger, longer-context comparison.

## Equal training time and equal data

We ran the [frozen study](rust-agent-scaling.md) on one 16 GB RTX 4080.
Each model started from scratch twice. Initialization seeds 42 and 123
shared the same ordered Rust training data, 1,024-position context, a vocabulary of
16,384 tokens, batches of eight rows and learning-rate schedule. We ran
126M then 250M for seed 42 and reversed that order for seed 123. We then
ran 32M, 64M and 350M and reversed the order for the second seed.

Lower loss is better. The figures are nats per supervised target on the same
163,721 held-out targets from seven crate families. About 55% are from Axum.
Each column averages the seeds except the last two. The first two checkpoints
match training exposure exactly. The time checkpoints use the first complete
update at or past the deadline.

| Model | 46,666 targets | 187,237 targets | 30 s | 90 s | 180 s | Seed 42 at 180 s | Seed 123 at 180 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32M | 9.6345 | 8.5797 | 8.3195 | 7.0781 | 6.3237 | 6.3568 | 6.2906 |
| 64M | 9.5641 | 8.5809 | 8.4475 | 7.8498 | 6.9203 | 6.9193 | 6.9212 |
| 126M | 9.4826 | 8.6066 | 8.5367 | 8.3780 | 7.7473 | 7.7552 | 7.7394 |
| 250M | 9.3676 | 8.5993 | 8.5971 | 8.4849 | 8.0795 | 8.0695 | 8.0896 |
| 350M | 9.3024 | 8.6066 | 8.7237 | 8.5346 | 8.4267 | 8.4217 | 8.4317 |

The 126M advantage over 250M at 180 seconds was 0.3143 nats for seed 42 and
0.3502 for seed 123. The next-token advantages were 0.3146 and 0.3502.
The infill advantages were 0.3101 and 0.3511.
At 187,237 targets, 126M led by 0.0046 on seed 42 and trailed by 0.0192
on seed 123. These are paired observations from two initializations on
one data order. They do not establish a ranking at billions of targets.

## Training exposure and baselines

Steps and supervised target counts are shown in seed order (42 / 123).
The other columns average the two final checkpoints. Positions include
padding and masked prompts. Targets count just the predictions used in the loss.
The next-token and infill columns use 150,778 and 12,943 validation targets
respectively. Both frequency models score the entire validation set after
fitting only the supervised targets seen by the corresponding checkpoint.

| Model | Steps | Target count | Positions/s | Targets/s | Next token | Infill | Unigram | Bigram |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32M | 1,080 / 1,082 | 6,320,471 / 6,332,115 | 54,316 | 35,121 | 6.3257 | 6.3006 | 8.5068 | 6.6012 |
| 64M | 587 / 587 | 3,435,006 / 3,435,006 | 29,575 | 19,057 | 6.9192 | 6.9326 | 8.5110 | 6.8062 |
| 126M | 335 / 335 | 1,960,253 / 1,960,253 | 16,846 | 10,876 | 7.7468 | 7.7536 | 8.5238 | 7.0084 |
| 250M | 229 / 229 | 1,339,794 / 1,339,794 | 11,388 | 7,424 | 8.0792 | 8.0842 | 8.5339 | 7.1748 |
| 350M | 149 / 149 | 872,049 / 872,049 | 7,395 | 4,819 | 8.4279 | 8.4130 | 8.5437 | 7.3504 |

Both 32M runs beat their matched bigrams on both objectives. Overall,
they improved on the bigram by 0.2452 and 0.3097 nats. The 64M runs
were still 0.1130 and 0.1150 nats behind. The initial 350M lead at
46,666 targets disappeared by the next shared checkpoint, when the
five model averages were within 0.027 nats.

The learning rate warmed up for 79,138 targets and decayed on a cosine
schedule over the full 7.91M-target corpus. At equal time, faster runs
advanced farther along that schedule as well as seeing more code. The
comparison measures these effects together.

At the measured 1K rates, 14 days of uninterrupted updates would process
about 13.2B targets at 126M or 9.0B at 250M. Processing 20B at 126M would
take about 21.3 days and 10B at 250M about 15.6 days. These are arithmetic
estimates. Longer contexts, data loading at scale, checkpointing, validation
and downtime change the budget. Only 126M and smaller have demonstrated
8K training in the [hardware sweep](rust-agent-scaling.md#hardware-sweep).

## Can the models edit Rust?

Each final checkpoint received the same eight synthetic Rust development
cases and seven historical Router edits. Each row therefore covers 16 Rust
and 14 Router evaluations, with repeated tasks across seeds. The Rust
checker accepts a restricted expression, checks compilation and assertions
inside Bubblewrap, and allows up to two retries with public compiler
diagnostics. Invalid expressions produce no compiler feedback. Router
scoring compares the replacement text exactly. No final test was opened.

| Model | Rust attempts | Applied at first try | Compiled after repairs | Passed at first try | Passed after repairs | Exact Router edits | Timeouts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32M | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| 64M | 20 | 2 | 0 | 0 | 0 | 0 | 0 |
| 126M | 36 | 12 | 0 | 0 | 0 | 0 | 0 |
| 250M | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| 350M | 25 | 5 | 0 | 0 | 0 | 0 | 0 |

Across the 80 initial Rust responses, 19 passed the expression filter.
Including 33 retries, 66 attempts failed the filter and 47 failed to
compile. All context variants scored zero, so this gives no evidence
about retrieval or the value of longer context. All 70 Router replacements
differed from the reference. A separate sandbox smoke test produced the
expected three initial passes out of five and four after repair.

Every one of the 113 Rust attempts used all 32 generated tokens and all
70 Router attempts used all 256. No response emitted EOS before the cap.
All 15 development prompts use the user marker. The full training pool
contains zero such markers. Among 3,568 training infills, the median
missing span was 218 tokens and only 286 were at most 18 tokens. The
reference Rust expressions were 2–11 tokens and the Router edits were
11–18. This mismatch suggests a concrete training experiment. It cannot
by itself explain the failures.

The default CPU decoder recomputed the entire prefix. One 126M request
with a 27-token prompt took about 12 seconds to generate a single token,
making the 30-second process limit impractical. For these development
checks we used a separately built, single-threaded FP32 decoder with a
per-request KV cache. Tests compare prefill and incremental logits against
the reference on small models with a tolerance of 0.00001. A 126M checkpoint
also produced the same first token on a spot check. The frozen training
and validation binary remained unchanged. The CPU evaluation ran at low
priority alongside later GPU jobs. These are development checks, and GPU
serving latency remains unmeasured.

## Cost and next experiment

Ten runs took 53 min 17 s in the trainer. Training updates used
30 min 4 s, validation used 18 min 20 s, and setup, checkpointing
and other overhead used 4 min 53 s. The final update crossed 180 seconds
by 0.115–1.020 seconds. The 50 local checkpoints occupy about 92 GiB.
The validation path computes gradients that are subsequently
discarded. A forward-only validation path with loss parity checks would
address the largest measured overhead. Validation frequency here was
intentionally high to capture the learning curves.

First compare two 32M continuations from the same checkpoint. Give
both the same additional supervised-target budget. Feed one the existing
Rust mixture and the other short, verified edits with the same prompt
format as the harness and explicit EOS supervision. Keep examples disjoint
from the development tasks. Measure stopping before the limit, expression
acceptance, compilation, hidden passes and any regression in held-out
loss. This isolates the effect of the new edit recipe as a whole.
Before committing weeks of GPU time, expand the training corpus and
repeat a longer equal-time comparison with 126M.

[Reproduction and audit commands](../integrations/rust_agent/scaling/README.md#audit-completed-results)
read the local study under `data/scaling-v1`. The study manifest SHA-256 is
`8aeca9231dc282d6516bd0167fe9c0ee100651d6e67d6181bec407d950083f7f`.
The CPU evaluation binary SHA-256 is
`31a55200b4fcbc30a5e19eca454ca9a5431eef5b6fb02e2a065be64394924dd0`.
Raw examples, checkpoints and task-level output stay local.
