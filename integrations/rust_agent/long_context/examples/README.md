# Repository-linked Rust examples

This generator builds causal training documents from the approved local Apollo and
Oxide snapshots. It verifies the combined bank index, source files, tokenizer and
v2 split against their recorded hashes. The frozen v2 holdouts stay excluded.
Apollo Compiler and Parser belong to the retired Apollo-rs validation family.
Their rows carry `retired_validation=true` and may be used only under the v2
training policy. Preserve the source manifests and license texts locally.

The Rust helper reads source text with `syn`. It does not build or execute any
repository code. The linker matches a declaration in one file with an explicit
path or imported alias in another file under the same family, revision and
conventional Cargo source root. It skips ambiguous declarations, glob imports
and nested inline module scopes. This supplies syntactic evidence only. Features,
macros, build settings and shadowing can change what a compiler resolves.

Each document contains two complete files with path comments. The declaration
comes first. Selection prefers trait implementations and tests, then longer
distances. The reference ends more than 512 tokens after the declaration name.
Every file digest appears at most once. A paired document uses at least 75% of
its assigned window and reserves space for the end token. It belongs in a
single segment so the second file can attend to the first.

## Rebuild locally

Run from the repository root with the frozen tokenizer dependency installed.
The child Cargo project keeps the syntax parser out of the training binary.

```sh
data="$HOME/Documents/tnsr"
pkg=integrations/rust_agent/long_context/examples
export PYTHONPATH="$data/runs/rust-day/deps"
export CARGO_TARGET_DIR="$PWD/target/rust-links"
cargo build --manifest-path "$pkg/Cargo.toml" --offline --locked --release
cargo test --manifest-path "$pkg/Cargo.toml" --offline --locked --release
python3 -B -m unittest integrations.rust_agent.long_context.examples.test_build
python3 -B -m integrations.rust_agent.long_context.examples.build \
  "$data" "$CARGO_TARGET_DIR/release/tnsr-rust-links" "$data/linked-v2"
```

Choose a fresh output directory. The output contains `report.json` and
`train.jsonl`. Filter on `sequence` when building each 2K, 4K or 8K dataset.
Use `sources[].sha256` to exclude the same files from standalone training
data when counting unique source exposure. Keep the linked training rows
separate from evaluation.

`relation.declaration_byte` and `relation.use_byte` are zero-based UTF-8 offsets
in their respective source files. Token offsets refer to the joined text before
adding control tokens. For an associated call such as `Factory::build`, the
reference position marks the final path component, while the linked declaration
may be `Factory`. A distance alone does not establish that distant context is
necessary to predict the next token.
