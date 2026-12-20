# Contiguous dependency sources for long-context Rust

Run these commands at the worktree root with the existing day tokenizer bindings.
Both stages are CPU-only. They read local archives, never run Cargo or build
scripts, and require fresh output directories. Keep the outputs local.

```sh
umask 077
data="$HOME/Documents/tnsr"
base="$data/long-context-2026-12-19/base"
out="$data/long-context-2026-12-19/dependencies"
module=integrations.rust_agent.long_context.sources
python3 -B -m unittest "$module.test_collect"
PYTHONPATH="$data/runs/rust-day/deps" RAYON_NUM_THREADS=2 \
  python3 -B -m "$module.collect" "$data" "$out"
python3 -B -m "$module.supplement" "$base" "$out" "$out/supplement"
```

Use **`supplement/train.jsonl`** with the baseline. Each row contains the
original UTF-8 source and its SHA-256, repository family, archive path, version,
archive digest, declared license, local training designation and tokenizer
length. The larger parent inventory includes prior training material for
controlled replay. Its `prior_banks` field records exact file matches with the
scaling, foundation, focused and extension banks. The supplement excludes all
those matches and applies the Apollo dependency novelty test against both
baseline splits. This removes files equal after whitespace normalization and
files with fewer than one third new informative lines. The test cannot exclude
every shared function or semantic equivalent.

The collector verifies package identity and SHA-256 against the frozen
foundation bank or the Apollo lock inventory. It applies the existing dependency
license allowlist, rejects held, retired and development families and scans for
reference answers, generated code, private values, vendored files and benchmark
paths. It reads only regular Rust files under `src/` between 5,800 bytes and
192 KiB, then requires at least 2,048 tokens. Each family contributes at most
400,000 tokens by default. The local cache controls coverage. The report records
uncached exclusions and the checksums of the input manifests.

Each stage writes a `report.json`. Full-span counts sum the number of whole
nonoverlapping windows per file for each possible sequence length. These are
alternative upper bounds before the packer's own checks. They do not include
special tokens, validation examples, supervised task masks or padding. No
sealed test inputs are consulted.
