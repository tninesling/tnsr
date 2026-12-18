# From English to Rust on one 4080

December 18, 2026 · Local 32M workday experiment · [Reproduction guide](../integrations/rust_agent/day/README.md)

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
