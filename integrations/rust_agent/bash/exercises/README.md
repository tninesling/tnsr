# Synthetic Bash exercises

Generate read-only tasks and alternate fixtures from the repository root.
Use the standard library and a fresh local destination. The original run
used CPython 3.14.4 on Linux. Verify the manifest when changing versions.

```bash
umask 077
out="$HOME/Documents/tnsr/bash-2026-12-19/exercises"
python3 -m integrations.rust_agent.bash.exercises.generate "$out"
python3 -m unittest -v integrations.rust_agent.bash.exercises.test_generate
```

The generator creates seven files with exclusive writes. It never executes
the reference commands or reads a user's files. `manifest.json` lists
split sizes, family and task counts, held-out names and SHA-256 digests.
All prompts, commands, input fixtures and expected answers are synthetic.
There are no external tasks or transcripts in this bank.

## Curriculum

| Family | Four templates shared across the splits | Dev only | Test only |
|---|---|---|---|
| Navigation | Recursive files, direct folders, extension count, change directory and read | Basenames by extension | Follow a manifest to a subdirectory |
| Search | Select lines, line numbers, exclude lines, find matching paths | First hit | Last hit |
| Pipelines | Deduplicate, filter failures, numeric top values, repeated names | Largest successful timing | Count distinct failures |
| Quoting | Spaces in paths, literal substrings, exact strings, leading dashes | Exclude a literal | Sort literal matches |
| Rust source | Module declarations, function locations, imports, manifest version | Public function count | Extract dependency names |

Each shared template contributes 96 training examples and 12 per evaluation
split. Each additional template contributes 12 examples to one split only.
Training has 1,920 prompts. Dev and test each have 240 shared-template
prompts plus 60 held-out prompts. Report those two partitions separately.
The five families overlap completely. Directory names, depth and opening
verbs change across splits. Unique paths make exact command strings unique
but these are still only 30 templates. Examples exercise textual source
inspection. The miniature Rust trees are not build targets.

## Supervision and scoring

Each `SPLIT.jsonl` line has an `id`, `split`, `family`, `task`, `variant`
(shared or heldout), `prompt`, `files`, `answer` and `stdout`. Give the
agent just the prompt and a standing instruction to return one read-only
Bash command from the fixture root. The training target is `answer`.
No directory listing is needed to derive a correct command.

The same line in `SPLIT.hidden.jsonl` has a matching ID, a second map
of relative paths to UTF-8 text and different expected stdout. Materialize
each file map in a fresh isolated environment as the working directory.
Evaluate the **same command** twice without revealing either answer.
Require zero exit status and exact UTF-8 stdout including trailing newlines
on both fixtures. Derive reward from behavior, so equivalent commands work.
Never expose IDs, metadata, hidden fixtures or expected outputs in prompts.
Keep the evaluation splits out of training and retrieval.

Use Bash without profiles or rc files, `-o pipefail`, `LC_ALL=C` and
`PATH=/usr/bin:/bin`. References rely on Linux grep, find with `-printf`,
sed, core utilities and Bash builtins. The unit suite checks syntax without
execution plus integrity, coverage and deterministic regeneration.
Execute only in a sandbox. Keep generated files outside the repository.
