# Apollo implementation exercises

Run this offline in the integration checkout, with the local Rust toolchain available. Set `store` to the existing tnsr data directory and choose a fresh destination. The local Python runtime needs the workday tokenizer dependency. The parser is a separate Cargo workspace.

```bash
set -eu
umask 077
store="$HOME/Documents/tnsr"
py="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"
export PYTHONPATH="$PWD:$store/runs/rust-day/deps" RAYON_NUM_THREADS=1 CARGO_BUILD_JOBS=2
manifest=integrations/rust_agent/expansion/apollo_parse/Cargo.toml
export CARGO_TARGET_DIR="$PWD/target/apollo-parse"
cargo test --offline --release --locked --manifest-path "$manifest"
cargo build --offline --release --locked --manifest-path "$manifest"
"$py" -B -m unittest integrations.rust_agent.expansion.apollo_test
"$py" -B -m integrations.rust_agent.expansion.apollo "$store" \
  "$CARGO_TARGET_DIR/release/apollo-parse" "$store/apollo-exercises"
```

## Choose one split

The December 18 focused bank admitted the apollo-rs repository after retiring it as a validation family. For comparisons with foundation validation, remove every `retired_family=true` row from `train.jsonl` and append `replacement.jsonl`. Use that strict set of 5,000 rows as the default. The original `train.jsonl` alone prioritizes Compiler and Parser for studies using the focused split only. Keep both variants local, preserve source licenses and separate them from all evaluation data.

The extractor checks the training bank digest, reconstructs the coverage of approved spans, and rejects functions crossing a gap. It excludes exact foundation validation document hashes and old crate paths using metadata. It inherits the source bank's development exclusions and reads no evaluation questions or tests. These examples are derived from existing training material and can overlap the pretraining stream.

## Interpretation

Each row has a signature, an English prompt and a body. Doc prompts use the first Rustdoc paragraph. Call hints name operations found in the reference. These prompts can underspecify behavior and may require surrounding repository types or imports. The 462-token cap covers the three fields before framing. Each source includes its Git revision, blob, path, license, and half-open byte offsets. The collector checks syntax with syn on source and reconstructed functions. It performs no macro expansion, type checking, compilation or execution of repository code. Use these records as supervised examples, outside executable reward scoring.
