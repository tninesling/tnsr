# Rust edit evaluation

Run from the repository root on Linux with Python 3.11+ and a local Rust
toolchain. The harness uses the [v1 tokenizer and JSONL protocol](../README.md).
It needs no downloads, GPU or Python packages.

## Verify the harness

```sh
python3 -m unittest integrations.rust_agent.evaluation.test_evaluation
python3 -m integrations.rust_agent.evaluation smoke
python3 -m integrations.rust_agent.evaluation smoke --sandbox
```

The smoke command spawns a scripted generator and checks every decoded edit
against its hand-written fixture before passing it to rustc. It accepts no
external generator or task file. The default five cases should yield four
compilations and three hidden passes at attempt one, then five compilations
and four hidden passes after repairs. The script deliberately fails the
truncated case and needs both repairs for increment. This checks accounting
and isolation. It says nothing about model quality.

## Score a local generator

```sh
python3 -m integrations.rust_agent.evaluation run \
  --tokenizer data/pilot/tokenizer.json --context 8192 --sandbox \
  --distances 256 1536 3584 7168 --retries 2 --timeout 30 \
  --generator /path/to/local-generator --its-options
```

Supply a **trusted, offline** greedy generator as the final argument and
replace the example paths and options. Each attempt starts a fresh process.
It receives one request on stdin followed by EOF and must return exactly
one newline-terminated response on stdout. The generator runs as the caller
and has access to local files. Use a generator that reads only the designated
model, tokenizer and protocol request. The harness never sends solutions,
hidden cases or their diagnostics. Bad IDs, control tokens, non-UTF-8 edits,
extra lines, oversized responses and process failures count as failures.
The context budget includes the whole formatted prompt and reserved output.
An over-budget attempt fails before generation. Set `--distances 256` for
a short run. Use `--retries 0` to disable repairs.

The executable fixtures accept a single restricted ASCII integer expression
inside a fixed Rust const function. The runner invokes rustc for metadata,
then uses separate compilations to evaluate public and hidden const assertions.
It neither links nor runs a generated binary. Only compiler and public errors
can trigger repairs. Each repair includes the original task, previous edit
and up to 512 characters of public diagnostics. A hidden failure ends the task.

For each requested approximate distance in tokens, the long-context fixtures
present the same task with a distant definition, the last few declarations
alone, or the definition retrieved next to that tail. The compiler always
sees the same full source. Hidden checks also change the constant's value
to catch hard-coded answers. The retrieved condition uses an oracle selection.
These are synthetic controls for sensitivity to context, separate from any
measurement of a real retriever.

The CLI requires `--sandbox` for generated expressions and probes Bubblewrap
before generation. The host must permit user namespaces. rustc runs with
namespaces including network and PID isolation, no capabilities, a cleared
environment, read-only toolchain and system libraries, private devices and
32 MiB temporary storage. Address space is limited to 2 GiB and open files to
128. Compiler and generator processes have wall and CPU limits, a 1 MiB
file-size limit and disabled core dumps. A missing sandbox fails the run.
No commands from task files are executed.

## Mine Router dev edits privately

```sh
python3 -m integrations.rust_agent.evaluation mine \
  --repo "${ROUTER_REPO:-../router}" --limit 5 --output data/evaluation/dev.jsonl
python3 -m integrations.rust_agent.evaluation run \
  --tasks data/evaluation/dev.jsonl --tokenizer data/pilot/tokenizer.json \
  --generator /path/to/local-generator --its-options
```

Mining validates the pinned 100-change first-parent chain, reads committed
blobs only and disables lazy fetches. It selects small replacements in
existing Rust source files, takes up to twelve unchanged lines per side from
the first parent and stores the target separately. It skips likely test files,
inline test regions, suspicious strings, answers already seen in the parent,
and duplicate answers or contexts after whitespace removal. The filters are
heuristic. Review candidates, provenance, licenses and possible secrets locally.
Store private JSONL under ignored `data/`. Files are created with mode 0600
and existing paths are refused. Keep these tasks out of training and retrieval.
Dev never traverses the test range. Only add `--final-test` to **both**
commands at final assessment with a fresh output path. Test mining excludes
duplicates against dev.

Router scoring measures **exact text including whitespace** for historical
edits. It never executes repository code or sends a repair request. Compiling
the full project and choosing independent regression tests require separate
curation. Many historical changes have multiple valid solutions.

## Read the report

One JSON object on stdout includes the split, suite and tokenizer digests,
per-task attempts, outcome counts, timings and groups. Save reports locally
with the exact model revision, command line and Rust version. Compare suite
hashes before comparing runs. `tasks` in each summary is the denominator for
exact match. `executable` is the denominator for applied edits, compilations
and hidden passes. Hidden rates are null for repository-only runs.
`first` counts successes on the first attempt. `after_repairs` counts each
task once if it succeeded at any allowed attempt. Timings sum measured
attempts including generator startup. Prompt counts include rejected
over-budget requests. Generated counts cover valid protocol responses.
Timeouts and invalid responses stay in the denominator.
