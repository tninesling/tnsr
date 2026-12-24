# Rust lesson candidates

These are separate prose and code pools for manual selection before packing.
The ten [public snapshots](lesson_pins.json) use GitHub codeload HEAD archives
named `owner--repository.tar.gz`. Keep the original compressed bytes, because
a later HEAD or repacked copy will fail the archive digest. Do not run build
scripts or tests from the downloaded sources.

From the repository root, use the workday Python environment with NumPy,
tokenizers, PyArrow, Bubblewrap and the same Rust compiler as earlier lessons.
Set STORE to the training data root and SOURCE to the folder containing the
archives directory. Supply a fresh destination as the last argument.

```bash
python3 -m unittest integrations.rust_agent.collection.test_lesson_sources
python3 -m integrations.rust_agent.collection.lesson_sources "$STORE" "$SOURCE" "$SOURCE/screened"
```

The tool checks archive and revision pins, the repository-family split,
known files and span digests from both prior Rust banks, normalized text
against older lesson and curriculum passages, development completions, and
48-token overlap with the frozen v2 validation set. It filters potential
private data, known broken exercises and unsafe examples. Rust examples
must pass an isolated, edition-2021 library metadata compile. No compiled
code runs. This check omits test-only and conditional branches and cannot
establish runtime behavior or semantic correctness.

Use the source revision, path, input and excerpt hashes, and per-record
license to retain attribution. Root notices and README files are copied to
the output. Text excerpts omit markup, code fences, links and some headings
and normalize whitespace. CC BY-SA prose remains separately identifiable.
Review contextual gaps, classroom directions, negative examples, any nested
license exceptions and cross-collection overlap before sampling. Reserve
fresh transfer tasks before reporting gains. The pools remain local and
unpacked. They do not modify existing splits, packs or training runs.
