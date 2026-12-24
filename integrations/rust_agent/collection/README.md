# Local Rust workspace wave

The December 18 collection reads 26 cached public GitHub snapshots. [pins.json](pins.json) records each archive's embedded Git commit and compressed SHA-256. The local copies live under `~/Documents/tnsr/night-collection-v1/archives/<repository>.tar.gz`. GitHub created those archives with `<repository>-HEAD` prefixes. Use those pinned copies for exact reproduction. Fetching HEAD again after an upstream change will fail validation.

## Reproduce offline

From the checkout, use Python 3.12 and the same environment as the [workday pipeline](../day/README.md), including NumPy, PyArrow and tokenizers. The source data remains local. The parent bank is `oxide-v2/screened/apollo-oxide` and the policy is `rust-data/split-v2`. Keep the full workday and Apollo source inputs available.

```bash
set -eu
umask 077
store="$HOME/Documents/tnsr"
out=$(mktemp -d "$store/night-rebuild-XXXXXXXX")
ln -s "$store/night-collection-v1/archives" "$out/archives"
export PYTHONPATH="$PWD:$store/runs/rust-day/deps"
export RAYON_NUM_THREADS=5
python3.12 -m unittest integrations.rust_agent.collection.test_collection
python3.12 -m integrations.rust_agent.collection.scan "$out" --workers 5
python3.12 -m integrations.rust_agent.collection.bank "$out" "$store"
python3.12 -m integrations.rust_agent.collection.review "$out" "$store"
```

- **scan** reads regular tar members in memory. No repository code runs. The scanner checks archive and revision pins, repository split assignment, Cargo package and workspace license declarations, root and nested notices, SPDX headers, generated source, fixtures, bindings, potential secrets and opaque literals. License notices are retained under `scan/notices`. Exact MPL-2.0 is eligible for the local collection. Wasmtime uses an additional license exception and contributed no code.
- **bank** seeds whitespace-neutral file and informative-line deduplication with workday, Apollo and Oxide inputs. It rejects held families, aliases, reserved crate names, exact development files, normalized development answers and 48-token validation overlaps. Whole-file tokenization is round-tripped with the foundation codec. Span keys exclude whitespace-neutral matches in the parent bank and among new examples.
- **review** removes additional negative-test and fixture paths. It checks each serialized span against the corresponding source bytes, size, padding, terminal marker and span key. The checks cannot exclude all semantic duplication or generated snippets embedded in ordinary code.

## Integration

Use only the reviewed `bank/` directory. It contains **additional rows** for the existing Apollo and Oxide bank. Its `inputs.wave_parent` must equal the SHA-256 of that parent's `bank.json`. Append both `rust.bin` and `spans.jsonl` in identical order, add the `deps` counts, and regenerate digests before running the Apollo sampler. Keep the parents unchanged. Source provenance uses `origin=wave`, `bucket=deps`, `prior_file=false`, and `permitted_use=local-training`.

The reviewed result contains 60,702,286 source tokens in 66,738 spans from 15,991 files across 25 repositories. The historical v2 sampler selected 16,149,327 of these tokens in a dry run against the December 18 Oxide v2 parent. That plan was 15,575 updates. The [v3 sampler](../apollo/README.md#weighted-rust-packs) retains all eligible spans in broad training. Selected source-token counts omit repeated context for infill and differ from supervised targets. No model was trained by these commands.

## Additional Rust sources

The next workspace scan uses the same scanner with a separate pin file
and a frozen copy of the earlier combined bank as its parent. The local
scale-sources-1220 snapshot also seeds near-duplicate checks with the
earlier workspace scan. Keep this snapshot with its pinned archives and
notices. The [registry supplement](REGISTRY.md) follows the new workspace
scan. The [educational material](LESSONS.md) remains a separate candidate
pool pending content review.

Given the reviewed sibling directories under STORE and a new OUT directory,
the following commands verify the input hashes, reject duplicate span keys,
check payloads and produce a full-coverage Rust pack. The manifest reports
selected source tokens by bank. It also records exact lesson matches against
source file hashes and normalized spans. The lesson text stays out of the
pack regardless of the match count. Use the same Python environment as above.

```bash
mkdir "$OUT"
python3 -m integrations.rust_agent.collection.combine "$STORE" "$OUT/bank"
python3 -m integrations.rust_agent.apollo.pack "$STORE/runs/rust-day" "$STORE/rust-data/split-v2" "$OUT/bank" "$OUT/broad"
"${CARGO_TARGET_DIR:-target}/release/examples/rust_agent" inspect "$OUT/broad"
```
