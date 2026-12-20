# Rust instruction expansion

The generator creates 20,000 standalone tasks and 20,000 paired changes in 20 families. Each pair has one signature and two different requirements. Both answers must pass the same input probes with different expected outputs on at least one input. Standalone tasks use different parameter tuples. Ten families cover numbers, options and two-element arrays. Ten cover slice scans.

Run from the checkout root using Python 3.11+, rustc and Bubblewrap. Use an empty destination on the same machine. Verification needs permission to create an isolated user namespace.

```bash
TNSR_TEST_EXERCISES=1 python3 -m unittest integrations.rust_agent.expansion.exercises_test
python3 -m integrations.rust_agent.expansion.exercises "$HOME/Documents/tnsr/new-exercises"
```

The generator writes `train.jsonl` and `report.json` together after verification. Each UTF-8 JSON line provides an ID, family, English prompt, Rust signature and answer body. Paired rows also have a common `pair_id`. To form a Rust function, append an opening brace, the answer and a closing brace to the signature. Shuffle before training. Keep the entire collection in the training split. The generator uses no external model or corpus.

Each reference undergoes sandboxed Rust constant evaluation against independently computed numerical or list-based results. Validation uses only generated code and never executes an emitted binary. The generator rejects duplicate IDs, prompts and answers after removing whitespace, and rejects probes that cannot distinguish the two requirements. To catch accidental acceptance of wrong implementations, the optional sandbox test swaps each family's requirements on one pair and checks for a Rust constant-evaluation failure.

These checks cover finite cases. They cannot validate the nuances of the English phrasing. Four wording choices per family combine with literal substitutions and, for some scans, alternative predicates. The examples share many structural patterns. Use independent evaluation tasks to assess whether a trained model follows unfamiliar instructions.
