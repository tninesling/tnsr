# Apollo Rust continuation · local handoff

## Weighted Rust packs

Use the [reviewed registry and workspace banks](../collection/REGISTRY.md) with the frozen v2
split. The v3 sampler keeps the existing file quality, license, deduplication and holdout checks.
The Apollo dependency collector has no per-family byte budget. The frozen v2 packs remain
auditable with their original manifests.

1. **Broad** gives each eligible span one causal row, including the last partial group. Only
   the overall row count rounds to a multiple of eight. The intended mix is 60% causal Rust,
   25% Rust infill, 8% English, 5% school and 2% papers. Prose cycles if its pool runs out.
2. **Focus** replays 36,000 causal Rust spans by default. It retains every Apollo Compiler and
   Parser span and gives each other (bucket, family) pair a slot. The rest of the slots use
   weights proportional to eligible span count raised to 0.75, multiplied by four for other
   Apollo buckets, rustc and Servo, two for Oxide, and one elsewhere. These are initial
   experimental weights. Source lengths and infill masks affect the actual share of loss.
3. Both profiles allocate up to five disjoint gaps per Compiler and Parser span, then weight
   the other selected spans by the same rule, with at most one gap each. Causal examples
   already cover those hidden tokens. Count source coverage separately from loss targets.

With the same bank, seed and budget, increment `--epoch` for each new focus pack. Each family
uses a stable permutation and advances by its quota, wrapping only after all its spans have
been visited. Rows shuffle across domains within each pack. A new pack requires a new training
stage. Keep the exact dataset manifest when resuming a checkpoint. Generate a position-matched
workday control with the same arguments plus `--control` and a different output directory.

```bash
day="$STORE/runs/rust-day"
split="$STORE/rust-data/split-v2"
mod=integrations.rust_agent.apollo
for profile in broad focus
do
    python3 -m "$mod.pack" "$day" "$split" "$BANK" "$OUT/$profile" --profile "$profile" --epoch 0
    python3 -m "$mod.check" "$day" "$split" "$BANK" "$STORE/rust-data/eval/dev.jsonl" \
        "$OUT/$profile" --report "$OUT/$profile.families.json"
    "${CARGO_TARGET_DIR:-target}/release/examples/rust_agent" inspect "$OUT/$profile"
done
```

## Historical baseline

The [sprint plan](../../../docs/rust-agent-data-sprint.md) produced two inspected packs on December 18, 2026. Training has not started. Both use the 32M workday foundation at step 96,000 and its tokenizer. Keep the GPU free until Forty-Five hands it over.

## December 18 inputs

Use `data/tonight-focused` and `data/tonight-control` in the Rust data worktree. Earlier intermediate packs lack the seven reviewed files. Neither the raw corpus nor the weights belong in Git.

| Focused Rust source | Tokens across distinct selected spans | Training rows including infill | Supervised targets including terminators |
|---|---:|---:|---:|
| apollo-compiler | 719,947 | 7,650 | 1,244,561 |
| apollo-parser | 165,891 | 1,992 | 288,347 |
| Router workspace | 6,160,900 | 17,758 | 7,265,896 |
| Other Apollo | 1,021,415 | 2,802 | 1,201,801 |
| Remaining crates | 33,993,187 | 41,028 | 34,367,139 |
| All Rust | 42,061,340 | 71,230 | 44,367,744 |

Compiler and parser used to be validation-only. Together they supply 13.54% of Rust rows, 9.49% of Rust source token exposures and 3.46% of supervised Rust targets. Every one of their 1,607 selected spans has one causal example plus five disjoint infill intervals. The same passage is visible repeatedly. Infill masks all context and only scores the hidden tokens and terminator. The five gaps never overlap each other, though the causal example covers the full passage.

The whole Apollo group supplies 22.54% of supervised Rust targets. Independent of source, 60% of rows train Rust continuation, 25% train Rust infill and 15% replay existing English, school and paper data. All 83,800 rows have 1,024 positions. With eight rows per update the packs last 10,475 steps each. The focused pack has 53,956,956 supervised targets and the screened workday control has 58,852,416. Compare at matched updates and report the difference in targets. Control spans come from prior training files that cleared the current screen, reshuffled and recycled as necessary. Replay content, objective order, context length and validation are matched.

## Evidence and limits

- [Source collection](source.md) includes snapshots and historical Rust functions through the training cutoff. The 2,033 parent/child edits are unverified candidates kept apart from training. Seven exact files flagged for lexer variable names or documentation passed a digest and line-specific review. The bulk filters remain unchanged.
- The dependency audit checked 2,115 additional candidate files from 138 archives. Cross-source checks reject frozen families, normalized development target substrings, whole target documents and near-identical files. Span identity removes whitespace and the historical v2 packs limited dependency families to 1,024 causal rows. The token total includes prior exposure. Deduplication cannot rule out semantic clones, overlaps among versions or every repeated function inside larger files.
- Split v2 retires all old apollo-rs validation results. It reserves 85 other dependency families. Both packs use the same 320 validation rows across five groups. The final Router test interval stays sealed. The new dev suite contains 24 historical Router edits and 76 other function bodies from 30 families. Only two have independently executable constant assertions with negative controls. Exact reconstruction is a strict diagnostic and may reject valid alternatives.
- The foundation got 0/100 exact and 0/2 executable, with reference loss 2.3291 nats per token including EOS. All three prompt controls got zero exact. On the 76 common functions, the foundation scored 2.3696 and Run C scored 2.4925. Both got 0/76 exact. Run C's 128-token limit excludes all 24 Router edits. These baselines favor starting from the foundation.

## First experiment after GPU handoff

Run each arm separately from the same base with a fresh optimizer. A peak of 3e-5 is a starting hypothesis for continuation. It matches the foundation's final learning rate. Use the same peak and full-pack schedule for each arm. Check initial loss before the first update. Use a short prefix if resources are limited, then resume with the same manifest and peak. The initial validation and a resume check still require GPU time.

```bash
set -eu
day="$PWD/data/rust-day"
arm=focused  # or control, run separately
out="data/continuation-$arm"
mkdir "$out"
data/trainer train "data/tonight-$arm" "$out" --model 32m \
  --init-from "$day/foundation/step-96000" --peak-lr 0.00003 \
  --steps 10475 --rows-per-update 8 --cooldown-percent 15 \
  --checkpoint-steps 250,1000,2500,5000,7500,10475 \
  --validate-initial --validation-rows 320 --validation-group-rows 64 \
  --metrics "$out/metrics.jsonl"
```

Monitor the first 250 steps for nonfinite loss, memory and throughput. The previous workday rate suggests roughly 32 minutes per arm before additional checks. Compare development loss on the same reference tokens, individual domain regressions and the original language checks. Hold off on additional passes if loss stalls or language regresses. Keep instruction tuning and RL separate.

## Building from source on CPU

Use a fresh output directory layout from the worktree root, with the [workday Python dependencies](../day/README.md), Git, Rust, Bubblewrap, and a built Rust-agent example. The original day directory supplies the tokenizer and banks. Source checkouts are under `~/code`. Use an already verified archive cache or explicitly enable `--download` on the inventory command for missing public crate archives. Missing packages can reduce coverage and change the manifest. The following commands perform no training.

```bash
set -eu
umask 077
day="$PWD/data/rust-day"
mod=integrations.rust_agent.apollo
python3 -m "$mod.freeze" "$day" data/split-v2
python3 -m "$mod.eval" "$day" "$HOME/code/router"
python3 -m "$mod.source" --day "$day"
python3 -m "$mod.source_review" --day "$day"
python3 -m "$mod.deps_inventory" data/deps
python3 -m "$mod.deps" data/deps --bank "$day/rust.jsonl" \
  --prior "$HOME/code/tnsr/data/scaling-v1/corpus/provenance.jsonl" --admit-apollo-rs
python3 -m "$mod.deps_review" data/deps "$day/tokenizer.json"
python3 -m "$mod.bank" "$day" data/split-v2 data/source/train.jsonl \
  data/deps/train.jsonl data/eval/dev.jsonl data/apollo-bank
python3 -m "$mod.expand" "$day" data/apollo-bank data/review data/eval/dev.jsonl data/apollo-full
python3 -m "$mod.pack" "$day" data/split-v2 data/apollo-full data/tonight-focused
python3 -m "$mod.pack" "$day" data/split-v2 data/apollo-full data/tonight-control --control
python3 -m "$mod.check" "$day" data/split-v2 data/apollo-full data/eval/dev.jsonl data/tonight-focused
target/release/examples/rust_agent inspect data/tonight-focused
target/release/examples/rust_agent inspect data/tonight-control
```

Use `python3 -m integrations.rust_agent.apollo.eval_score "$day" "$checkpoint" --label "$label"` for greedy reconstruction. For loss, use the same arguments with `eval_loss` and pass `--release` pointing to a separate offline CPU release build. Both use the frozen dev manifest and write fresh reports in `data/eval`. Keep raw data, local helper binaries and evaluations in ignored paths.

The final dataset manifest hashes are `de8c66c6661fc72d9ec9a7d4fdf4ccb404e06a787852cda60d132f5ae212507c` (focused) and `d31a6835bac0958af39f3e1ea46130b545bcf8afb1135bef8c57633023dfb83f` (control). The development task digest is `c8f57506bd64316f0d8c4a225f81802a9e3324fd2d9c37da03aab6d276082ac1`.

## Optional textbook comparison

Use `data/reading/focused` and `data/reading/control` in place of the original two input directories for a matched comparison with Rust teaching material. Give each run a fresh output directory. Both use 10,475 updates. Their 548 identical lesson placements replace the same 548 school replay rows, leaving all original Rust, English, paper and validation rows intact. This keeps the Apollo sampling comparison intact. To isolate the effect of the books, compare the two focused versions from the same checkpoint and schedule.

| Local source | Rows | Targets including EOS | Retained Rust blocks |
|---|---:|---:|---:|
| [The Rust Programming Language](https://github.com/rust-lang/book) | 259 | 244,484 | 360 |
| [Rust by Example](https://github.com/rust-lang/rust-by-example) | 174 | 72,410 | 182 |
| [Too Many Linked Lists](https://github.com/rust-unofficial/too-many-lists) | 37 | 19,847 | 3 |
| [Rustonomicon](https://github.com/rust-lang/nomicon) | 78 | 43,619 | 0 |

The pinned Rust 1.90.0 toolchain supplies three rendered books. Only the first four list implementations enter the curriculum. The Rustonomicon contributes prose only. Rust examples marked as failures, ignored, panicking or containing unsafe code are excluded. Kept standalone blocks passed isolated edition-aware rustc metadata checks. The checker never executes examples and cannot certify behavior. Some surrounding prose refers to omitted examples. These are next-token reading passages, with no direct instruction or repair labels. License files, exact source hashes and a row index accompany the local packs.

The audit found zero normalized reference answer substrings in the lesson passages for the 100 real development cases, 352 synthetic development cases and 384 synthetic test cases. Six of the older 21 handwritten answers occurred as common expressions (double, is_even, area, square, increment and decrement). No full prompt plus signature matched. Report these six separately. Substring screening does not exclude semantic overlap.

To reproduce, use the workday Python dependencies, Rust docs, Git and bubblewrap, with a fresh reading directory and the original prepared packs. The tool reads committed Markdown directly from Git.

```bash
set -eu
umask 077
day="$PWD/data/rust-day"
mod=integrations.rust_agent.apollo
git clone --no-checkout https://github.com/rust-unofficial/too-many-lists.git data/reading/lists
python3 -m "$mod.lessons" "$day" data/reading/lists data/eval/dev.jsonl data/reading/lessons
for arm in focused control; do
  python3 -m "$mod.lesson_mix" "data/tonight-$arm" data/reading/lessons data/eval/dev.jsonl "data/reading/$arm"
  data/trainer inspect "data/reading/$arm"
done
python3 -m "$mod.lesson_check" "$day" data
```
