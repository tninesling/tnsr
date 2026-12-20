# Rust long-distance FIM panel

Run from the repository root with Python 3.11+ and rustc. Building uses the
same byte BPE as training. It compiles locally constructed reference modules
to metadata only. Scoring uses the CPU decoder and never compiles generated
text.

```sh
module=integrations.rust_agent.long_context.eval
python3 -m "$module" build --tokenizer "$HOME/Documents/tnsr/runs/rust-day/tokenizer.json" --output panel
python3 -m unittest "$module.test_panel"
python3 -m "$module" run --panel panel --trainer target/release/examples/rust_agent \
  --checkpoint "$CHECKPOINT" --output scores.json
```

Use a fresh output path. By default `run` evaluates every length supported
by the saved checkpoint. Add `--sequence 2048` for a direct comparison with
another checkpoint at that length. A 1024-token checkpoint cannot be scored
on this panel. The default timeout is 7200 seconds for the whole process.
The 8K pass may be expensive on CPU.

Each of the 2K, 4K and 8K groups has 32 prompts. Each input plus the single
missing token fills exactly the selected length. Each task requires either
retrieving an existing field name or matching a Rust array length to a
constant. Moving the declaration changes its distance while retaining the
same distractors and use site. Each counterfactual changes one prompt token
and the correct answer. Offsets are zero-based in the model's FIM order.
The manifest records observed distances, file hashes and compiler version.

The `score-next` protocol ranks four single-token options by their full
vocabulary probabilities. Ties fail. A fixed preference scores 25% single
accuracy and zero paired accuracy. A pair passes only when both versions
are correct. Look for high near accuracy and few near-only passes. A poor
near score makes a low far score hard to interpret. Report counts alongside
percentages since there are only eight pairs per band and length.

Freeze the same `panel.json` digest for all arms and keep all panel files
out of training. This diagnostic uses synthetic Rust syntax and measures
declaration retrieval under distractors. It cannot establish patch quality,
free-generation accuracy or the ability to run an agent.
