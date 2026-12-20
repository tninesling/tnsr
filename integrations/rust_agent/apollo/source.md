# Apollo source and history candidates

From the source worktree root, use the Python environment from
[the workday](../day/README.md), local Git with `--no-lazy-fetch`, and
the original workday bank. Defaults assume sibling clones under
`~/code` and `~/code/tnsr/data/rust-day` for `tokenizer.json` and
`rust.jsonl`. Set `--code` and `--day` on both commands to override.
Use new output directories for each run.

```sh
python3 -B -m unittest integrations.rust_agent.apollo.test_source
python3 -B -m integrations.rust_agent.apollo.source
python3 -B -m integrations.rust_agent.apollo.source_review
```

## Local outputs

* `data/source/train.jsonl` contains candidate snapshots and changed
  functions. Byte ranges are zero-based and exclude the end offset.
  `day_exact_split` compares the exact snippet or file hash against the
  workday documents. No match does not imply all tokens are new.
  Only admit apollo-rs under a split that retires its previous validation.
  The coordinator checks held-out overlap and assigns final eligibility.
* `edits.jsonl` has a same-name, single-match parent function in
  `before` and the selected snippet in `after`. Parent fields start
  with `before_`. Both versions must pass filters. The target also
  appears in the source file, so avoid counting these tokens twice.
  No commit text or regression tests are appended. These are candidates
  for unverified editing, with no claim of repair or compilation.
* `manifest.json` inventories pinned packages and licenses, counts by
  source and digests. `rejected.jsonl` holds provenance and reasons
  without copying rejected text. Counts mix file exclusions and
  function exclusions, distinguished by the presence of `function`.
  `review.jsonl` samples 20 accepted and 10 rejected records by
  bucket and kind or rejection reason.
* `data/review/audit.json` records an independent reread of all
  emitted spans from Git. `infill.jsonl` points into history snippets
  by SHA-256 with half-open byte offsets for function body or
  single-line expression targets. `supplement.jsonl` contains seven
  individually reviewed apollo-rs files. Use `source_review.reviewed`
  on exact bytes before accepting any supplement entry. The matching
  lines concern parser token variables and documentation describing
  lexer or parser output. Generated source directories remain excluded.

## Selection and review

Inventory includes all regular Rust blobs, including examples, fuzz
harnesses and tools outside the two main Router packages. History follows
only first parents, with root license changes tracked at each revision.
Exclude merge commits, Git-detected renames and whitespace-only changes.
Use added-line ranges and conservative rustfmt-style signatures and closing
indentation. A candidate needs at least four added lines and 320 bytes.
Skip explicit historical test directories and common test attributes.
Matching by indentation can miss functions or select helper methods from
test modules. Source spans have Git provenance only.

Take snapshots first and mine history from newest to oldest. Drop exact
whitespace-normalized duplicates. A historical function must supply at
least five distinct informative line triples, with at least 55% absent
from earlier retained records. This catches recurring unchanged bodies
but can miss renamed or substantially reformatted clones. Apply the
coordinator's cross-corpus duplicate and secret checks before use.

The first pass found 6,175 source records with 7,118,788 BPE tokens.
Documents without a whole-document workday match account for 2,268,150
tokens. The seven separate reviewed files add 26,173. All 2,033 edit
pairs and all source spans matched their Git objects. The accepted
sample included compiler execution, parser token handling, benchmark
code, generation examples and Redis test helpers. Rejections included
generated syntax nodes, one repeated module, short files, small diffs
and changed test functions. The reviewed compiler AST conversion file
was a false positive for a token variable. Keep these counts distinct
from final deduplicated and packed training targets.
