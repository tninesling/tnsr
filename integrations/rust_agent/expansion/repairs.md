# Rust repair and algorithm exercises

Generate the 15,000 training rows in a fresh directory on a Linux machine with Bubblewrap, a Rust toolchain, and Python 3.11 or newer. Run from the repository root. The generator uses one compiler process at a time.

```sh
python3 -m unittest integrations.rust_agent.expansion.repairs_test
python3 -m integrations.rust_agent.expansion.repairs "$HOME/Documents/tnsr/repair-examples"
```

The generator creates 5,000 direct exercises and 10,000 repair exercises across 15 parameterized algorithm families. Each answer implements an algorithm on a bounded integer slice. All inputs in a check satisfy the stated length, value and ordering constraints. The reference body must compile and satisfy eight constant assertions per exercise. Each repair prompt includes one injected defect and a diagnostic tied to its own function. The checker uses the existing isolated Rust metadata compiler and executes no generated binaries.

Use only `prompt`, `signature` and `answer` to construct supervised examples. Keep `checks`, `broken`, `diagnostic` and the error code as audit metadata. The broken body and its first error already appear in the repair prompt. Each answer is the body alone. The report records compiler version, generator and data digests, class counts and limits. Changes to rustc can change the diagnostic text.

These are synthetic training variants. To measure transfer to new algorithms, select independent tasks outside these 15 families. A random split of parameter values would mainly measure reuse of the same implementation patterns.
