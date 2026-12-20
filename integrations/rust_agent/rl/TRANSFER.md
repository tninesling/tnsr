# Held-out Rust transfer panel

Keep this panel separate from `data/rl`. Use it once the checkpoint and sampling policy are locked. Exclude its prompts, completions, scores and references from training, model selection and reward shaping.

```bash
python3 -m unittest integrations.rust_agent.rl.test_transfer
python3 -m integrations.rust_agent.rl.transfer \
  "$HOME/Documents/tnsr/runs/rust-day/tokenizer.json" data/transfer
```

The command uses the same [isolated Rust checker](README.md) as the pilot and requires a fresh directory. It verifies 96 references with 1,404 assertions. For each of six families, the scorer must accept a correct reference and reject a constant mutation and a mutation that succeeds on the first three cases but fails on a hidden case.

Only `transfer-requests.jsonl` goes to the decoder. Load `transfer.jsonl` privately for `score_batch`. Verify both files using the SHA-256 digests in `manifest.json`. Use a 512-position or larger checkpoint and the recorded tokenizer. Report first-attempt hidden pass rates overall and by family, with compilation reported separately.

| Level | New families | Tasks |
|---|---|---:|
| 1 | Quadratic arithmetic, divisibility | 32 |
| 2 | Array dot product, conditional pair sum | 32 |
| 3 | Rolling checksum, filtered prefix threshold | 32 |

The first six records cover every family once. Each family uses the same 16 coefficient pairs. No numeric coefficient, reference body, task identifier, prompt or template family is shared with either RL pilot split. Coefficients are larger than in the pilot, so a performance drop could reflect numeric extrapolation as well as family novelty. This guarantee is scoped to the RL pilot. It does not establish that the pretrained model has never seen related algorithms. These synthetic tasks assess small Rust functions under finite behavioral checks.
