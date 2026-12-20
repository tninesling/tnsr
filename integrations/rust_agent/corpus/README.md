# Offline Rust corpus

Run from the project root with Python 3.11+ and Git with `--no-lazy-fetch`.
Use an existing Router clone containing the pinned commit and a local
Cargo archive cache. No checkout, Cargo invocation, build, extraction to
disk or network request is needed.

```sh
python3 -m integrations.rust_agent.corpus \
  --router "${ROUTER_REPO:-../router}" --output data/pilot \
  --max-bytes 24576 --sequence 64 --vocab-size 512 --validation-percent 20
python3 -m unittest integrations.rust_agent.corpus.test_corpus integrations.rust_agent.test_contracts
```

The command publishes a new directory after validating every row. Keep
the entire directory local, including the tokenizer. Use a new name for
each run. The [shared interfaces](../README.md) describe the files.
`dataset.json` records the actual vocabulary, inventory, source counts,
exclusions, recipe and digests. `provenance.jsonl` maps each document
SHA-256 to its path, family, split, license, byte and token counts, and
source revision or archive checksum. Each row's `spans` follows `starts`
and identifies the document and original token offset for each segment.

## Selection and leakage controls

* Read regular `.rs` blobs from `apollo-router/` and `apollo-federation/`
  at [train_revision](../router-split.json), along with package metadata,
  licenses and the root lockfile. Router always belongs to training.
* Walk all dependency edges from `apollo-router`, including dev, optional
  and platform edges. This is a lockfile inventory. Feature and target
  resolution remain separate work. Use cached crates.io `.crate` files
  with matching SHA-256, name and version. Missing archives reduce coverage.
  Set `--cache` to the archive directory for a nonstandard Cargo cache.
  Skip crates without a declared license expression. The archive itself
  stays authoritative even if an unpacked source tree was modified.
* Assign each other family by SHA-256 of `seed/family` modulo 100 before
  fitting. Group cached packages linked by normalized crate name or
  repository host and first two path components. The default seed is 42
  and validation percentage is 10. No validation shard is written when
  no independent family qualifies. Check the reported counts. Keep the
  cache, input manifest, seed and Python version fixed for repeat runs.
* Drop files over 512 KiB, blank or NUL-containing data, common vendor
  and generated files, and matches for likely keys, credentials and tokens.
  Across both splits retain the first whitespace-equivalent document.
  Also suppress near copies sharing at least 90% of the larger distinct
  line set when both have at least eight stripped lines of 16+ bytes.
  Retained bytes remain unchanged. Counts cover candidates inspected
  before budgets fill.
* These filters are heuristics. Review license terms and file overrides,
  aliases, mirrors and secret risks before any broader use. The recorded
  `local-training` scope limits intended use. It grants no rights.

## Optional text

Use `--text-manifest data/books/files.json` with explicit reviewed local
`.txt` or `.md` files under that manifest's directory. Choose `english` or
`cs`. Use the same family identifier for related works, including across
sources. Exclude Router copies and evaluation material. Replace the sample
digest with the lowercase SHA-256 of the exact file bytes.

```json
{"version":1,"files":[
  {"source":"cs","family":"example.org/course/algorithms","path":"graphs.txt",
   "sha256":"<digest>","license":"CC-BY-4.0","permitted_use":"local-training"}
]}
```

## Sampling and objectives

The default pilot reads up to 1 MiB per source per split (`--max-bytes`).
Files are retained whole. The byte BPE fit uses training documents up to
`--fit-bytes` (512 KiB), possibly ending with a partial document. Pair
counts never cross documents. Break frequency ties by ascending token
pair and merge overlaps left to right. Stop at the vocabulary cap
(default 16,384) or when no eligible pair occurs twice. Use the emitted
vocabulary size when configuring the model.

The mixer chooses the source with the fewest bytes (fit) or raw tokens
(examples) consumed per unit weight, breaking ties by source name.
Use e.g. `--weight crates=3 --weight router=2 --weight english=2 --weight cs=1`.
Weights default to one. They affect sample order and the fit sample.
A full epoch visits every retained document once, so total shares depend
on available input sizes. This in-memory implementation targets pilots.

By default 30% of eligible Rust chunks are selected for infill using a
per-document seed. Use `--fim-percent 0` for a causal run. Each infill
chunk has a nonempty prefix, middle and suffix. Only the answer and EOS
contribute loss. Other chunks predict all content and EOS. The default
sequence length is 1,024. Packed segments require **separate attention**
and reset positions as specified by the shared loader contract.

For a small pilot, `--balance-rows N` reorders training rows in memory
after packing. Set the trainer's `--rows-per-update` to the same N (at
least two). The sampler sorts complete batches' rows by supervised count,
draws one row per quantile in alternating directions, then shuffles whole
batches using the seed. Any remainder stays at the end. Validation order
and individual training rows are unchanged. This opt-in reordering changes
the dataset digest and supersedes the mixer's original row order.

To expand training data with the pilot tokenizer and validation split, use
`--freeze-from PATH` pointing at the original dataset directory. Keep the
seed, validation percentage, FIM percentage and sequence length unchanged.
The collector rebuilds the original validation files at the old cap,
reserves their fingerprints before accepting new training files, and
requires the validation shard and tokenizer digests to match. It aborts
publication if the frozen evaluation inputs differ. The tokenizer is
reused regardless of the BPE fitting flags.
