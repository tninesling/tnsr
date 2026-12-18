# From English to Rust on one 4080

December 18, 2026 · Local 32M workday experiment · [Reproduction guide](../integrations/rust_agent/day/README.md)

## What the model learned

The varied examples let a 32M model solve held-out arithmetic and branch combinations. They did little for handwritten requests. Keep the pretrained checkpoint for another round of supervised training. Use the selected fine-tune for short, constrained completions only.

### Pretraining on a single RTX 4080

The single-GPU queue ran from 09:15 to 16:11 Central. Pretraining occupied 09:47–14:37 and processed 583,435,523 supervised tokens in 786,432,000 positions, about 33,500 supervised tokens per wall second. CPU scoring ran independently. There were 32,514,560 parameters and 96,000 pretraining updates. Context was 1,024 positions, with one sequence resident at a time during accumulation.

| End of stage | English | School | Papers | Rust continuation | Rust infill | Agreement / 96 |
|---|---:|---:|---:|---:|---:|---:|
| Initialization | 9.740 | 9.737 | 9.732 | 9.726 | 9.717 | — |
| English | 3.558 | 4.145 | 5.912 | 6.256 | 6.296 | 95 |
| School | 3.667 | 2.520 | 5.505 | 6.138 | 6.208 | 95 |
| Technical | 3.614 | 2.618 | 3.089 | 2.016 | 1.832 | 93 |
| Rust | 3.758 | 2.825 | 3.361 | 1.545 | 1.404 | 93 |

Loss is average cross-entropy in nats per supervised token on 64 fixed validation rows per domain. Compare each column down the table. The agreement check asks whether the model prefers “is” or “are” across 24 singular/plural subject pairs, with and without an intervening noun of the opposite number. It measures one narrow grammatical behavior.

| Pool | Training documents | Available span tokens | Supervised targets consumed |
|---|---:|---:|---:|
| English | 255,361 | 325.1M | 275.6M |
| School | 172,675 | 117.1M | 115.8M |
| CS papers | 7,851 | 83.5M | 50.6M |
| Rust | 12,437 | 49.1M | 141.4M |

The school pool included 14,434 early, 155,867 middle and 2,374 high-school texts. The Rust pool included 849 Router files and 11,588 dependency files. The model saw about 3.5 passes over Rust spans. Infill accounted for 3.64M Rust targets. Its median input length was 902 tokens in the final phase, with a 98-token median gap. A systematic 10% sample of the varied supervised stream had median prompt and answer lengths of 48 and 16 tokens. Those short examples leave a substantial mismatch with real file edits.

### Which intervention helped?

Counts below are first-attempt passes. The main 560 comprise 480 familiar cases and 80 old held-out combinations. The fresh 256 are separate. The bare test removes a constant instruction suffix from the same 560 main prompts.

| Arm | Dev / 218 | Main / 560 | Familiar / 480 | Old combinations / 80 | Fresh / 256 | Transfer / 112 | Bare / 560 | Handwritten / 21 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random-repeat | 138 | 329 | 329 | 0 | 0 | 88 | 384 | 1 |
| random-diverse | 196 | 449 | 377 | 72 | 250 | 102 | 441 | 1 |
| warm-repeat | 152 | 462 | 454 | 8 | 68 | 112 | 455 | 3 |
| **warm-diverse** | **218** | **540** | **480** | **60** | **255** | **112** | **543** | **2** |

At 500 updates, warm-diverse passed 210/218 development tasks versus 55/218 for random-diverse. After one epoch the comparison was 215 versus 182. At the final endpoint warm-diverse earned selection by development score. All 80 main repair cases passed. Those repairs concern a missing identifier under a fixed diagnostic template.

The effect of changing the data is clearest with random initialization. With equal numbers of examples and updates the fresh score rose from 0 to 250. Holding the varied stream fixed, pretraining helped on the main set but lost 12 cases on the old combinations. For pretrained models the fresh score rose from 68 to 255 when varying the trees. The data intervention changed formula coverage, repetition, wording and operand distribution together. This single-seed study does not establish a capacity ceiling for 32M.

No full prompt with signature, or complete reference function, matched a supervised training item exactly. Answer text alone recurred for three wide development cases, four transfer cases and one handwritten case. The handwritten case was the even-number sum, one of the two warm-diverse successes. The other success repaired an undefined variable in a multiplication. The handwritten result is weak evidence for novel coding ability.

### Language retention and next experiment

Warm-diverse fell from 93/96 agreement choices before fine-tuning to 56/96 after 500 updates. The selected model answered “Double the argument” with `x - 26 - 26`. All four final models scored 48/96 and got zero complete singular/plural pairs right. The warm-diverse short-window English validation loss went from 4.18 to 9.00. These short-window probes differ from the pretraining probes above. The supervised stage produced severe forgetting on the measured skills.

Start from `data/rust-day/foundation/step-96000` again. Compare the current peak learning rate with 0.00003, with and without 10% of supervised targets drawn from earlier language and Rust text. Save steps 100, 250 and 500. Measure grammar and unseen-repository edits alongside exercise success. Expand training to multi-line functions, independently written requests and actual compiler feedback before increasing model size.

The final warm-diverse model passed all 512 sampled development attempts on the two reserved development patterns. Random-diverse had 60 all-pass and four all-fail prompts. Warm-repeat had 11 mixed prompts. Random-repeat had none and never passed. The current development set gives the selected model no within-prompt binary reward variation. Build harder verified training problems before attempting RL.

The preserved local artifacts include `data/rust-day/scorecard.json`, `data/rust-day/examples.md`, `data/rust-day/tokenizer.json` and the selected checkpoint at `data/rust-day/warm-diverse/step-17100`. The selected checkpoint is specialized for short Rust completions. Keep the 1,024-position base for future experiments.

## Decision to test

Can a 32M model learn reusable Rust operations from a wider variety of examples? Does prior language and code modeling add anything once the supervised data is held fixed? The overnight 32M model passed 480 familiar tasks but failed all 80 held-out combinations. The 126M model also missed those combinations. This motivates changing the data while holding size fixed.

The working target is a short Rust expression or block given an instruction and a function signature. It is a precursor to a repository agent. Tool use, editing multiple files, long-context retrieval and end-to-end Router changes are outside these scores.

## Training recipe

Start with fresh weights and a new 16,384-entry byte BPE. The tnsr 32M decoder has eight layers, width 512, eight attention heads, rotary positions and a 1,280-wide SwiGLU feed-forward layer. Use 1,024 positions for pretraining, eight rows per optimizer update. A 15% pause relative to update duration and low process priority leave some desktop capacity. The single GPU runs one model at a time. CPU preparation and compiler checks run alongside it.

| Phase | Updates | English | School | CS papers | Rust |
|---|---:|---:|---:|---:|---:|
| Read English | 32,000 | 100% | | | |
| School reading | 20,000 | 25% | 75% | | |
| Technical reading | 14,000 | 25% | 25% | 35% | 15% |
| Rust specialization | 30,000 | 15% | 10% | 5% | 70% |

Percentages are shares of rows, each with the same position budget. Actual supervised targets differ because tails are padded and infill only scores the missing span and its terminator. Earlier material stays in the mix. The 96,000 updates share AdamW state, a 1% linear warmup and a cosine decay from 0.0003 to 0.00003 based on supervised targets. AdamW uses betas 0.9 and 0.95, gradient clipping at 1 and matrix weight decay 0.1. No independent weight merge is involved.

This is an experiment-specific mixture. [SmolLM2](https://arxiv.org/html/2502.02737v1) illustrates a staged approach with a smaller early code allocation and more code later. Here the final stage leans harder into Rust. Holding language and textbook material through that stage lets us track forgetting. There is no claim that the ratio is optimal.

### Sources and exclusions

- [FineWeb-Edu-Dedup and Cosmopedia v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) provide educational English and synthetic school texts. The English filter requires English confidence of at least 0.85 and an integer education score of at least 3. The school subset uses audience and textbook tags, plus children's stories. It skews toward middle school. It does not represent a verified grade-by-grade syllabus.
- [arXiv text mirror](https://huggingface.co/datasets/t14n/arxiv-complete-with-pdf-text) supplies papers with a primary CS category and a CC BY 3.0, CC BY 4.0 or CC0 1.0 license. Filters remove common TeX scaffolding, bibliography, listings and diagrams. Expressions and residual markup remain. The first archive shard inspected had no CS papers and was excluded.
- Rust comes from the pinned Apollo Router tree and its reachable registry archives. All 817 archives were verified against Cargo.lock. Filters exclude duplicates, missing license metadata, possible secrets, generated files and dominant Windows and web bindings. Only Rust is used for coding tasks. Prose filters reduce obvious non-Rust code listings but cannot exclude every snippet.
- Splits use English host, school prompt hash, paper ID or Rust repository family. Tokenizer fitting uses training data only. Deduplication cannot rule out semantic overlap, especially where synthetic texts drew on public web sources. Keep the study local.
- Each pretraining row is part of one document. Spans are at most 1,020 tokens. Tails shorter than 192 are discarded. A cut boundary has no EOS loss. About one Rust row in five hides an interior span of 8–192 tokens with visible context on both sides. Source pools reshuffle when depleted. Repeated exposure is counted separately from unique material.

## Controlled Rust fine-tuning

| Arm | Starting weights | Additional 24,000 composition examples per epoch |
|---|---|---|
| random-repeat | Random | Repeat existing templates |
| random-diverse | Random | New combinations |
| warm-repeat | Final pretrained checkpoint | Repeat existing templates |
| warm-diverse | Final pretrained checkpoint | New combinations |

All arms share a tokenizer, a seed, 67,200 ordinary verified examples, order of common rows and three epochs of 91,200 examples. Each epoch randomly removes the fixed instruction ending about half the time. The new trees vary operators in short arithmetic and conditional expressions. Two old, two development and two fresh operator patterns stay out of the supplemental generator. The diverse arm also sees a different distribution of operand values and wording. Comparing these arms estimates the value of that whole data change.

Use a fresh AdamW schedule for each arm, 16 rows per update at 128 positions and 17,100 updates. Only answer tokens and EOS receive loss. The 128-token window is for this short-answer diagnostic. The foundation checkpoint retains its 1,024-position training window. Despite identical row budgets, the diverse examples produce 5,383,677 answer targets versus 5,209,782 for repetition. Each warm and random pair sees byte-identical inputs. The warm comparison includes the whole pretraining curriculum, so it cannot assign gains to English, school, papers or raw Rust separately.

Evaluate greedy completions against independent constant assertions under isolated rustc. Each prompt gets up to 64 new tokens capped by remaining context. All references fit. Earlier overnight numbers used another tokenizer and smaller generation limits. Compare the four new arms directly. The old benchmark was seen in previous evaluations. The 256 new cases cover only two new patterns. A hundred variants of the same expression are dependent evidence.

## Reinforcement learning gate

[DeepSeek-R1](https://arxiv.org/abs/2501.12948) describes R1-Zero applying RL directly to a pretrained base. R1 instead used supervised cold-start data, RL, rejection sampling, supervised training and further RL. These are distinct experiments. For this small model, first measure how often repeated attempts at the same development problem receive different compiler rewards. At temperature 0.8, sample eight answers per problem on 64 development combinations. If all samples fail, improve the demonstrations. If all pass, increase difficulty. If many prompts split between success and failure, try filtering verified successful samples into another supervised stage and compare with online RL on a separate training split. Never train on development responses.

The workday recipe includes neither a reasoning-trace stage nor policy optimization. Compiler acceptance rewards specific behavior. It cannot establish general reasoning ability.
