# Retaining language skills during Rust fine-tuning

December 18, 2026 · 32M parameters · single RTX 4080 · [Recipe and commands](../integrations/rust_agent/retention/README.md)

## Decision

Use the 1e-5 peak learning rate and 10% replay mixture from C as the first candidate for training on longer functions. C at step 1,000 passed all 218 Rust development tasks and retained 93 of 96 English agreement choices. Held-out English loss rose from 4.177 to 4.281 and Rust source loss from 2.050 to 2.152. The checkpoint is in `data/pilot/C/step-1000`. Its SHA-256 for the FP32 weights is `4e6ee9c07d575e06b4e97ac026bec021d94f9266b6e13b62bb16d62ea063fc3b`.

This is evidence for better retention on the measured skills. The supplementary paired word-choice score fell from 21/32 to 18/32. Avoid treating an agreement test as evidence of fluent English. The small differences among eligible checkpoints may change with another seed.

## Results at matched updates

All four runs restarted AdamW from the same [workday](rust-agent-workday.md) foundation model. Updates used 16 sequences of 128 positions. The prior 5,383,677-target schedule was preserved. Each mixed run replaced a small number of exercise rows with training-only English, school, CS and Rust text. The fixed batch size held positions constant. Supervised target counts and the number of short exercises varied. The replay percentage is a share of supervised tokens.

- A used a 3e-5 peak and zero replay.
- B used a 3e-5 peak and 10% replay.
- C used a 1e-5 peak and 10% replay.
- D used a 3e-5 peak and 30% replay.

| Arm | Step | Replay % | Rust / 218 | Agreement / 96 | Words / 32 | English loss change | Rust loss change | Eligible |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| A | 100 | 0.00 | 149 | 94 | 21 | +1.6% | +4.4% | No |
| A | 250 | 0.00 | 194 | 93 | 19 | +3.9% | +8.9% | No |
| A | 500 | 0.00 | 218 | 89 | 19 | +8.1% | +18.7% | No |
| A | 1000 | 0.00 | 217 | 87 | 18 | +12.7% | +27.7% | No |
| B | 100 | 10.13 | 132 | 93 | 20 | +1.2% | +3.6% | No |
| B | 250 | 9.94 | 216 | 94 | 21 | +2.7% | +5.3% | Yes |
| B | 500 | 9.99 | 217 | 91 | 17 | +5.7% | +11.9% | Yes |
| B | 1000 | 10.00 | 218 | 86 | 18 | +9.1% | +16.6% | No |
| C | 100 | 10.13 | 44 | 93 | 21 | +0.7% | +2.4% | No |
| C | 250 | 9.94 | 177 | 93 | 20 | +1.2% | +3.3% | No |
| C | 500 | 9.99 | 217 | 93 | 20 | +1.6% | +3.4% | Yes |
| C | 1000 | 10.00 | 218 | 93 | 18 | +2.5% | +5.0% | Yes |
| D | 100 | 30.06 | 123 | 93 | 21 | +1.1% | +2.3% | No |
| D | 250 | 30.02 | 189 | 91 | 18 | +3.2% | +6.4% | No |
| D | 500 | 30.00 | 212 | 85 | 17 | +5.5% | +9.7% | No |
| D | 1000 | 30.00 | 217 | 87 | 16 | +8.8% | +14.5% | Yes |

The baseline for loss changes was measured at step zero in the same short context. Eligibility required at least 90% on Rust development and agreement, with at most 15% relative loss growth on each of English and ordinary Rust. Ranking used Rust passes, then the smaller worst relative loss increase, then grammar and earlier step. Five checkpoints qualified. The 32 word choices were tracked separately. Their 16 paired contexts are a diagnostic with limited coverage.

At 500 updates the previous 3e-4, no-replay run got 210/218 on Rust and 56/96 on agreement. Holding the same short exercises fixed and reducing peak rate to 3e-5 produced 218/218 and 89/96, but Rust source loss was up 18.7%. B brought this increase to 11.9%. C brought it to 3.4% with the same replay data as B. The lower-rate run took longer to learn the exercises, with only 44/218 at step 100. These runs did not include a 1e-5 no-replay control, so they cannot establish that replay is necessary at that rate.

## Rust benchmarks after selection

The same CPU decoder, task hashes, generation limits and isolated compile-time checks were used for both models. The older comparison checkpoint had completed 17,100 supervised updates. This measures the practical tradeoff between two recipes with different training durations. The test families have been used in past experiments. They are separate from the training sets but are no longer blind benchmarks.

| First-attempt Rust passes | Earlier warm-diverse | Pilot C |
|---|---:|---:|
| Main set | 540/560 | 525/560 |
| Familiar tasks within main | 480/480 | 480/480 |
| Repairs within familiar tasks | 80/80 | 80/80 |
| Older held-out combinations within main | 60/80 | 45/80 |
| Fresh combinations | 255/256 | 256/256 |
| Transfer | 112/112 | 111/112 |
| Handwritten prompts | 2/21 | 1/21 |

All 15 lost passes on the main set came from the older held-out combinations. This difference between two sets of composition problems is a reason to track performance separately by algorithm in the next experiment.

The only handwritten success in C was the even-number sum, whose reference body also appeared in the earlier training set. The prompt “Double the argument” produced `x * 2 - 1`. These tasks remain an important failure mode.

## Prepared next dataset

The new bank contains 2,048 training tasks across 16 algorithms, 128 development cases and 128 test cases from four additional algorithms. Reference code passed 46,374 assertions. The new training answers average 106 tokens and range from 71 to 134. Each includes a brief comment. The largest training prompt and answer together span 197 tokens, so 512 is a capacity limit. The source tasks include rolling windows, optional readings, byte sequences and fixed arrays. They do not exercise multi-file repository edits.

The local 512-position packs with 0%, 10% and 30% replay passed tnsr inspection. The 10% version preserves all supervised tasks, adds 48 text rows and has 243,883 supervised targets in 131 updates. The next stage has not been trained. Its tasks are in `data/long-tasks` and the 10% mixture is in `data/long-512-10`. Compare the same 512-position mixture from the untouched base and the selected checkpoint to test whether short-task adaptation helps or hinders learning richer functions.
