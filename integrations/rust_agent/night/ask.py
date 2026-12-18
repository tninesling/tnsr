"""Print a greedy Rust function completion. Does not execute the output."""
import argparse
from pathlib import Path

from .score import predictions


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("instruction")
    cli.add_argument("--name", default="solve")
    cli.add_argument("--raw", action="store_true", help="omit the training-format instruction suffix")
    cli.add_argument("--argument", default="x: i32")
    cli.add_argument("--returns", default="i32")
    cli.add_argument("--root", type=Path, default=Path("data/rust-night"))
    cli.add_argument("--checkpoint", type=Path)
    args = cli.parse_args()
    checkpoint = args.checkpoint or args.root / (args.root / "SELECTED").read_text().strip()
    prompt = args.instruction
    if not args.raw:
        prompt = prompt.rstrip(".") + ". Return just the missing expression."
    task = dict(id="interactive", prefix=f"pub const fn {args.name}({args.argument}) -> {args.returns} {{\n    ",
                suffix="\n}", prompt=prompt, max_new_tokens=64)
    for _, answer, length in predictions(args.root, checkpoint, [task]):
        if not answer or length == task["max_new_tokens"]:
            raise SystemExit("Empty, invalid or truncated answer.")
        print(task["prefix"] + answer + task["suffix"])


if __name__ == "__main__":
    main()
