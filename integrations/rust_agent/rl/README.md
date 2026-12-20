# Rust reward pilot

The pilot asks a model to fill the body of a Rust 2021 `const fn`. Rust checks each attempt using compile-time assertions. No generated executable runs. Python generates the cases and computes the expected values independently of the Rust reference bodies.

| Level | Families | Completion budget |
|---|---|---:|
| 1 | Affine arithmetic, intervals, equality | 48 |
| 2 | Clamping, conditional offsets, optional values | 64 |
| 3 | Slice counts, sums and first matching index | 144 |
| 4 | Runs, balanced markers and adjacent pairs | 208 |

Every group of 12 tasks covers each family once for one pair of numeric parameters. Levels cycle from 1 through 4. Choose several groups for a reward-density probe. Shuffle the training tasks before training. The pilot has 128 training pairs and 24 disjoint development pairs, giving 1,536 training tasks and 288 development tasks. The two splits share templates and test interpolation. They cannot measure transfer to new algorithm families or real repository edits. No final test split is touched.

## Reproduce

Use Python 3.11+ on Linux with rustc, bubblewrap, and permission to create unprivileged user namespaces. Use an output directory that does not already exist.

```bash
python3 -m unittest integrations.rust_agent.rl.test_problems
python3 -m integrations.rust_agent.rl.prepare \
  "$HOME/Documents/tnsr/runs/rust-day/tokenizer.json" data/rl --workers 4
```

Preparation verifies all 30,700 reference assertions and checks for duplicate IDs, prompts, reference bodies and cross-split parameter pairs. For each split it scores one correct and one constant answer in every family and a further wrong answer that passes only the first three cases. The tool writes `verified.json` only on success. Budget checks use 512 positions. With the 16K workday tokenizer levels 1 and 2 fit 128 positions including the generation budget. Use at least 512 positions for the complete panel.

- Keep `train.jsonl` and `dev.jsonl` private to the evaluator. They include references and assertions. The training references can also support a separate supervised comparison.
- Give the decoder only `train-requests.jsonl` or `dev-requests.jsonl`. Each line uses the existing `evaluation.harness.render` schema. The request omits all expected answers and tests, including the three preliminary cases.
- Use development scores for diagnostics only. Exclude development outputs from policy updates, replay and filtered demonstrations.

## Scoring

Use a Python entry point guarded by `if __name__ == "__main__"` for parallel evaluation. In an interactive shell, use one worker. The program below demonstrates a compiler and reward check on the evaluator side.

```python
from pathlib import Path

from integrations.rust_agent.night.build import read_tasks
from integrations.rust_agent.rl.score import score_batch


def main():
    task = read_tasks(Path("data/rl"), "dev")[0]
    edits = [task["answer"], "0", "missing_variable", "}", "0"]
    results = score_batch([(task, edit) for edit in edits], workers=2)
    assert [r["reward"] for r in results] == [1., 0., 0., 0., 0.]


if __name__ == "__main__":
    main()
```

For rollouts, replace the demonstration edits with the policy's decoded bodies. Only the evaluator supplies the trusted task record. The ordered batch API deduplicates identical attempts for scoring while returning every original sample in order. Each unique admitted attempt uses a fresh, bounded bubblewrap sandbox for each compiler invocation. If sandbox initialization fails, stop the run. There is no fallback to unsandboxed scoring.

| Status | Meaning | Binary reward | Optional shaping |
|---|---|---:|---:|
| invalid | Body filter rejected the answer | 0 | 0 |
| compile | Type checking failed | 0 | 0 |
| wrong | First three assertions failed as a group | 0 | 0.05 |
| public | Preliminary checks passed, hidden checks failed | 0 | 0.15 |
| pass | All cases passed | 1 | 1 |
| timeout | Compiler exceeded its wall budget | 0 | 0 |

Use `reward` for hidden-test correctness. Report `shaped_reward` separately if experimenting with denser feedback. `compiled` and `public_pass` are conservative and false on timeouts. No compiler diagnostics or individual hidden outcomes are returned. Any group with constant binary reward has zero relative information for that objective, even when compilation status varies.

These finite checks include negative numbers, boundaries, empty slices and repeated markers. They cannot prove universal correctness or rule out overfitting. The conservative body filter excludes many valid Rust constructs, including macros, attributes, string literals and most qualified names. This is a pilot for small, bounded, side-effect-free tasks.
