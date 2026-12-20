import argparse
import json
from pathlib import Path

from . import LENGTHS, pack


def main():
    cli = argparse.ArgumentParser(description="Pack screened Rust source records with a frozen BPE")
    cli.add_argument("--input", required=True, nargs="+", type=Path)
    cli.add_argument("--tokenizer", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--sequence", nargs="+", type=int, choices=LENGTHS, default=LENGTHS)
    cli.add_argument("--policy", type=Path, help="Apollo v2 frozen split policy")
    cli.add_argument("--seed", type=int, default=4080)
    cli.add_argument("--progressive", action="store_true",
                     help="use each training document only at its longest fitting context, prioritize linked files")
    args = cli.parse_args()
    for report in pack(args.input, args.tokenizer, args.output, args.sequence, args.seed, args.policy, args.progressive):
        print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
