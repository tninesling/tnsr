# Bash reference material for the Rust agent

The offline extractor prepares a small **local-only prose bank** for learning
shell syntax, pipelines and tool vocabulary. Keep user history, repository
working copies, Terminal-Bench and evaluation traces out of this bank.

| Source | License | Selected material |
|---|---|---|
| [tldr-pages contributors](https://github.com/tldr-pages/tldr) | CC BY 4.0 | 98 English command pages, 497 selected examples including Bash, Git and Cargo |
| [Bash Handbook by Denys Dovhan](https://github.com/denysdovhan/bash-handbook) | CC BY 4.0 | 31 sections covering expansion, quoting, streams and control flow |
| [Pure Bash Bible by Dylan Araps](https://github.com/dylanaraps/pure-bash-bible) | MIT | 49 sections on strings, arrays, tests and loops |

On December 19 the pinned selection produced 178 distinct chunks, 100,810
UTF-8 bytes and 34,233 tokens before separators under the Rust workday
tokenizer. Two chunks exceed 512 tokens and one exceeds 1,024. Split long
sections at paragraph or code block boundaries when packing.

Use only `sources/bank/train.jsonl` as candidate training text. Preserve
the article URLs, source IDs, authors, licenses, change notes and notices.
The data is reference prose. The tldr double braces denote placeholders
and some flags are platform specific. Do not execute these examples or
use them as verified trajectories. The topic and keyword filters omit
many destructive or unrelated examples but cannot certify shell safety.
Check overlaps against the final development panel before mixing training
data. No training job uses this bank automatically.

## Offline reproduction

The existing `originals/` archives are cached codeload snapshots from the
three linked upstream repositories. They contain unselected material and
are strictly audit inputs. The collector pins their compressed hashes
and Git revisions, reads regular files directly from the archives and
never unpacks or runs upstream scripts. Re-fetching HEAD can give different
bytes. Keep the reviewed originals.

From the checkout root with Python 3.11 or later on the collection host, run the following checks.

```bash
set -eu
umask 077
src="$HOME/Documents/tnsr/bash-2026-12-19/sources"
out=$(mktemp -d "$src/review-XXXXXXXX")
python3 -m unittest integrations.rust_agent.bash.materials.test_materials
python3 -m integrations.rust_agent.bash.materials.build "$src/originals" "$out/bank"
cmp "$src/bank/train.jsonl" "$out/bank/train.jsonl"
cmp "$src/bank/manifest.json" "$out/bank/manifest.json"
```

The manifest records file and notice hashes and a source breakdown.
The separate `reference/` directory holds installed Bash man and GNU
Coreutils, grep, sed, find and diffutils Info manuals unchanged, alongside
license files. These manuals are **reference-only**. Changes to installed
manuals can change the manifest independently of the training rows.
