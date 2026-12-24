"""Generate fixed Qwen code-completion traces from the pinned local tokenizer."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer
from fetch import PINS, verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    verify(args.tokenizer, PINS["qwen"]["tokenizer.json"][1])
    tok = Tokenizer.from_file(str(args.tokenizer))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    functions = "".join(
        f"pub fn add_{i}(x: u64) -> u64 {{\n    x.wrapping_add({i})\n}}\n\n"
        for i in range(512)
    )
    ids = tok.encode(functions, add_special_tokens=False).ids
    suffix = tok.encode("\n\n// Sum a slice of unsigned integers.\npub fn sum(xs: &[u64]) -> u64 {\n",
                        add_special_tokens=False).ids
    args.output.mkdir(parents=True, exist_ok=True)
    for length in (512, 8192):
        trace = ids[:length - len(suffix)] + suffix
        if len(trace) != length:
            raise ValueError("insufficient source tokens")
        (args.output / f"{length}.json").write_text(json.dumps(trace) + "\n")
        if length == 512:
            # Decode with the full scan to catch regressions hidden by splitting.
            (args.output / "32.json").write_text(json.dumps(trace[-32:]) + "\n")


if __name__ == "__main__":
    main()
