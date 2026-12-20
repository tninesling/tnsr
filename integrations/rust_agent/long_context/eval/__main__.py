import argparse
import json
from pathlib import Path

from . import LENGTHS, build
from .score import run


def main():
    parser = argparse.ArgumentParser(description="Evaluate matched Rust FIM dependencies")
    subs = parser.add_subparsers(required=True)
    freeze = subs.add_parser("build")
    freeze.set_defaults(action=build)
    test = subs.add_parser("run")
    test.set_defaults(action=run)
    for command, flags in [(freeze, ("tokenizer", "output")),
                           (test, ("panel", "trainer", "checkpoint", "output"))]:
        for name in flags:
            command.add_argument("--" + name, required=True, type=Path)
    test.add_argument("--sequence", nargs="+", type=int, choices=LENGTHS)
    test.add_argument("--timeout", type=int, default=7200)
    args = vars(parser.parse_args())
    fn = args.pop("action")
    print(json.dumps(fn(**args), indent=2))


if __name__ == "__main__":
    main()
