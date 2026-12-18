# Single-4080 decoder scaling experiment

**Question.** For the same training time, does the larger model improve
held-out Rust prediction and executable edits enough to justify its memory
and inference costs? The first comparison is 126M versus 250M. The 32M,
64M and 350M models help show where the trend changes.

The [two-seed results](rust-agent-scaling-results.md) cover all five sizes
on the same held-out Rust data. The [runner and reproduction commands](../integrations/rust_agent/scaling/README.md)
use local inputs and checkpoints. The hour-scale runs have not started.

## Hardware sweep

One RTX 4080, driver 595.112.07. Values are **median processed positions/s**
followed by **peak reserved CUDA pool MiB**. The probe used batch one,
BF16 streaming attention, fused SwiGLU and resident AdamW on one repeated
synthetic sequence, with two warmups and five timed updates. Every shape
ran in a fresh process. The pool excludes the desktop, driver and allocations
outside the pool. These rates exclude initialization and evaluation.

| Preset | Parameters | Layers × width | FFN | 1K | 2K | 4K | 8K |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32M | 32,514,560 | 8 × 512 | 1,280 | 46,100 / 1,408 | 54,144 / 1,792 | 45,563 / 2,592 | 33,023 / 4,256 |
| 64M | 63,666,560 | 11 × 640 | 1,664 | 25,008 / 2,496 | 27,377 / 3,072 | 23,782 / 4,224 | 16,881 / 6,592 |
| 126M | 125,854,464 | 16 × 768 | 2,048 | 15,100 / 4,640 | 16,426 / 5,536 | 13,859 / 7,360 | 9,737 / 11,008 |
| 250M | 248,026,112 | 18 × 1,024 | 2,816 | 9,937 / 8,544 | 11,469 / 9,856 | 9,890 / 12,544 | skipped |
| 350M | 353,354,112 | 21 × 1,152 | 3,072 | 6,552 / 12,032 | 7,556 / 13,664 | skipped | skipped |

The sweep extrapolated from the preceding two reserved peaks, leaving
768 MiB of free-device headroom. It estimated 17,920 MiB at 250M/8K and
16,928 MiB at 350M/4K. It skipped those and higher lengths. These are
estimates, and the actual out-of-memory boundary is unknown. If native
8K training is mandatory, 126M is the largest verified configuration.

## Frozen inputs

The pilot byte BPE and all 219 validation rows are byte-identical to
the [first pilot](rust-agent-pilot.md). The expanded offline collection
keeps those 142 documents first during deduplication. This prevents newly
admitted training files from displacing validation files. The 882 Router
and 3,106 dependency training documents span 111 families. None of the
seven validation families overlap. There are 7,913,753 supervised training
targets in 10,819 rows, with three incomplete-batch rows unused at eight
rows per update. There are 163,721 validation targets. The full-corpus
unigram and bigram baselines scored 8.5030 and 6.5327 nats per target on
that full validation split. Both must be refit if the training data changes.

Development evaluation is separately frozen. All seven historical Router
edits and eight synthetic Rust cases fit their initial 1K budgets. Router
scoring checks exact replacements. The compiler suite has public and
hidden assertions, two repair attempts and full, truncated and retrieved
variants at two distances. Treat these as diagnostics until many more
independent tasks have been curated. The Router final test remains sealed.

## Calibration on real Rust

These runs used seed 42 and the same first 16 validation rows (12,298
targets). Lower loss is better. The two 12-second runs stopped at the
first completed update crossing the deadline. Only elapsed update time
counts. Both used the same token-based schedule and data order.

| Preset | Initial loss | Loss at 23,410 targets | Final training seconds | Final targets | Targets/s | Final loss |
|---|---:|---:|---:|---:|---:|---:|
| 126M | 9.7438 | 9.6894 | 12.017 | 134,469 | 11,190 | 8.6953 |
| 250M | 9.7615 | 9.6338 | 12.543 | 93,538 | 7,457 | 8.7276 |

At the shared fourth update, 250M had lower loss. At the time boundary,
126M had lower loss. The small differences, different stopping times,
single seed, short warmup and tiny validation prefix preclude choosing
a model. The full-corpus baselines use much more training data and a
different validation denominator. Compare them only on the same split
and training exposure. No generated Rust edits were scored in calibration.

## Decision protocol

1. Use both seeds, a single GPU and the full validation split. Keep the
   data order, batch size, optimizer and learning-rate schedule fixed. Record
   learning curves at 30, 90 and 180 seconds and at updates 8 and 32. Check
   actual elapsed seconds and supervised token counts. Exclude unreached
   milestones from paired comparisons.
2. Compare within-seed differences in overall, next-token and infill loss.
   Use the 180-second crossing as the primary short-run measure. Report
   both seeds and the range. Recheck reversals with more seeds and a
   longer horizon. Avoid projecting a multiweek winner from these runs.
3. Compare functional pass@1, pass after repairs, context sensitivity,
   failures, timeouts and exact Router replacements at matched checkpoints.
   Keep serving latency separate from training throughput. The CPU reference
   decoder is a protocol check, so GPU inference still needs measurement.
4. Before a multiday run, expand the training pool and repeat with longer
   matched budgets. At the short-run rates, eight training hours would use
   about 322M targets at 126M and 215M at 250M. The current pool is suitable
   for short comparisons only. Preserve the current validation shard, log
   exposures separately from unique data and account for longer context.
   Prefer the smaller model if quality remains indistinguishable and the
   larger one still cannot train at the required context length.
