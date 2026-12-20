import argparse
import json
from pathlib import Path

from . import plan


def main():
    parser = argparse.ArgumentParser(description="Validate a dry-run context pilot. Never starts training.")
    parser.add_argument("--datasets", required=True, type=Path)
    parser.add_argument("--trainer", type=Path, default=Path("target/release/examples/rust_agent"))
    parser.add_argument("--inspect", action="store_true", help="also run CPU-only trainer inspect on each pack")
    parser.add_argument("--output", required=True, type=Path, help="new future run root, left untouched")
    parser.add_argument("--plan", type=Path, help="new JSON file outside the run root, default stdout")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--foundation", type=Path)
    group.add_argument("--resume", type=Path, help="recover just one interrupted stage and arm")
    parser.add_argument("--steps", type=int, default=100, help="total updates per arm at each length")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--peak-lr", type=float, default=3e-5)
    parser.add_argument("--checkpoint-ffn", action="store_true")
    result = parser.parse_args()
    data = json.dumps(plan(result), indent=2) + "\n"
    if result.plan:
        with result.plan.open("x") as out:
            out.write(data)
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
