# Measuring adaptive GRPO sampling

Use `--adaptive-temperature` on the Rust round coordinator to choose one temperature per task family before sampling any answers. The default remains the configured fixed temperature. This option uses only training feedback from previously committed rounds in the same curriculum stage.

## Rule under test

Start from a configured base in [0.5, 1.5]. Use up to three previous reports for the same stage and check their recorded digests. Skip groups with a timeout. For each family with at least two remaining groups, apply the first matching rule.

| Observation | Temperature |
| --- | --- |
| At least two thirds of groups produced a single distinct edit | Base + 0.4, capped at 1.5 |
| No attempt passed | Base − 0.15, floored at 0.5 |
| Otherwise, including insufficient history | Base |

These are pilot settings. Higher temperatures test whether a family repeatedly generating one edit can explore other solutions. Lower temperatures test whether a family generating many incorrect edits benefits from concentrating probability on likely tokens. Distinct edits are measured after decoding, where invalid sequences can map to the same empty edit. Interpret diversity alongside the invalid count and hidden passes.

A round's plan records its sources and overrides. Each group uses the same temperature for generation, reference scoring and the policy ratio. The stored seed of the first candidate and the request index determine the entire seed schedule. Attempts, prompt order, sample count, and binary reward stay fixed. All sampled candidates including duplicates survive in eligible groups. Groups with a timeout or no reward variation cannot contribute an update.

## Paired experiment without training

Select a committed run and an empty output location outside it. With the same library setup and GPU reservation as the main loop, run

```bash
python3 -m integrations.rust_agent.rl.sample_probe "$decoder" "$prior_run" "$probe_dir" \
  --cuda-inference 64 --workers 3 --windows 2
```

The command reads the run's original reference and tokenizer, verifies the checkpoint history, and uses the next consecutive training windows in the selected stage. Each pair uses identical checkpoint weights, prompts, seeds, workers, and sample counts. It alternates execution order and freezes the temperature plan for the whole experiment. It never updates weights or publishes rounds to the original run. Paired diagnostic outputs are disposable and must stay separate from optimizer inputs.

Check `comparison.json` for the change in eligible groups, the number of passes, repeated edits, and eligible groups per minute including generation, verification, and reference scoring. Inspect each arm's `report.json` for the error mix. A gain from introducing invalid answers alone is a poor reason to adopt the policy. Compare multiple disjoint windows and fresh training seeds before judging learning quality. This probe measures rollout efficiency only.

The probe reports `behavioral_mixed` when an eligible group has both a passing answer and a compiled answer that failed a test. It reports `syntax_only_mixed` when all unsuccessful attempts in an eligible group were invalid or failed compilation. Count these separately when assessing the benefit of higher temperatures.
