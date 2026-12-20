# Long-context Rust packing

Run from the repository root on pre-screened, locally licensed UTF-8 JSONL inputs. Each record supplies `text`, its lowercase hexadecimal `sha256`, canonical repository or crate `family`, `path`, and `split` (`train` or `validation`). Pin Router to the training revision in `router-split.json`. Use the same tokenizer as the initial checkpoint. The standard-library encoder works alone. Installing the existing day pipeline's `tokenizers` dependency accelerates encoding.

```sh
python3 -m integrations.rust_agent.long_context.packing \
  --input train.jsonl validation.jsonl --tokenizer tokenizer.json \
  --sequence 2048 4096 8192 --seed 4080 --output long-context
python3 -m unittest integrations.rust_agent.long_context.packing.test_packing
```

Use `--policy path/to/split-v2/policy.json` to enforce the frozen Apollo held families. This also permits records from the retired Apollo RS holdout explicitly tagged `retired_holdout: true`. Check upstream sources against dev and test tasks before packing. Family IDs must be canonical across sources. The packer rejects cross-split families, removes whitespace-normalized duplicate documents, filters train records sharing eight consecutive nonempty whitespace-normalized lines of at least 256 combined bytes with validation, and removes duplicate exact source windows. These checks supplement upstream screening and cannot detect all code clones.

Each output subdirectory is a trainer dataset. One row carries one contiguous window of S−1 source tokens, BOS and EOS. Incomplete windows at the end of a file are discarded. The EOS target is masked unless the window reaches the actual end. Curated multi-file examples can set `sequence` to a single requested length and must contain between 75% of S and S−1 source tokens. Each curated example stays intact with supervised EOS and masked padding.

Use 4, 2 and 1 rows per update respectively to hold positions at 8192. The packer drops at most 3, 1 and 0 trailing train rows after deterministic shuffling. Validation retains every eligible row. See `dataset.json` for exclusions and target totals, and `provenance.jsonl` for source input index, one-based line number and half-open token offsets. Input order matters for deduplication. Different lengths are alternate packings of the same sources and reuse content.

For a sequential curriculum add `--progressive`. Each standalone training
document goes to its longest fitting length only. Linked records reserve
their source hashes across lengths and take precedence over standalone files.
Validation stays fixed across modes at each length. See the [end-to-end
preparation procedure](../README.md) for input order and verification.
