# Registry supplement

Build a separate local training bank from crates.io dependencies in the
pinned workspaces’ root Cargo.lock files. Use the workday Python 3.12
environment with NumPy and tokenizers. Run from the repository root.
Set STORE to the training data directory, CACHE to a single crates.io
archive cache and OUT to a new directory.

```bash
umask 077
python -m unittest integrations.rust_agent.collection.test_registry
python -m integrations.rust_agent.collection.registry_inbox "$STORE/scale-sources-1220" "$CACHE" "$OUT"
python -m integrations.rust_agent.collection.registry_bank "$STORE" "$OUT"
```

The inbox defaults to local archives. Add `--download` to the inbox command
to request missing archives from the explicit package list. The newest
eligible stable release per package must match a workspace lock checksum.
Keep pins.json and archives together to repeat the second step offline
under a fresh output path. No crate code runs.

The bank step requires the existing workday, Apollo, Oxide, night collection
and scale sources trees. It reads only regular Rust source files under
src, checks declared package licenses against notices, and excludes reserved
families, fixtures, generated code, suspicious literals and evaluation
overlap. It seeds duplicate detection from prior source streams and rejects
whitespace-neutral spans already in either earlier bank. Each stored
span round-trips to source bytes. This cannot guarantee that semantically
equivalent examples are absent.

Use only the additive bank, never the raw archive directory. Read bank.json
for input and output hashes and report.json for source counts, exclusions and
notice hashes. Keep the source bank separate until the next sampler build.
Recheck overlap with any other supplements collected concurrently, then
generate the [broad and focus packs](../apollo/README.md#weighted-rust-packs). Source tokens and supervised targets differ.

## Ranking by use in pinned workspaces

Count each workspace once per crate name across stable versions in its root lock.
This measures dependency reach within the sample, including transitive, target
and development dependencies. The `workspaces` field lists those users. The
`locks` field identifies the exact artifact chosen by version and checksum.
Skip platform and binding packages and any exact archives already screened.
The threshold below controls which archives to request. It places no limit on
how much screened code each project can supply.

```bash
mod=integrations.rust_agent.collection
parent="$STORE/servo-rustc-1220/combined"
python3 -m "$mod.registry_inbox" "$STORE/scale-sources-1220" "$CACHE" "$OUT" \
    --more-waves "$STORE/night-collection-v1" "$STORE/servo-rustc-1220" \
    --min-locks 6 --exclude-pins "$STORE/scale-crates-1220/pins.json" --download
python3 -m "$mod.registry_bank" "$STORE" "$OUT" --parent "$parent" \
    --prior-scans "$STORE/servo-rustc-1220/scan"
python3 -m "$mod.combine" "$STORE" "$OUT/combined" --parent-bank "$parent" --increment "$OUT/bank"
```

Use the saved pins and archives for exact reproduction, including any extra
Apollo lockfile archives screened alongside the ranked candidates. Keep the
parent inputs and archive notices. The combined bank records both input
manifest digests. Build packs from the combined bank only.
