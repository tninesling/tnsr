"""Print a 16-case plan. Only --execute-gpu may launch the CUDA oracle and probes."""
import argparse
import json
from pathlib import Path

from . import matrix
from .device import execute


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--probe", type=Path,
                        default=Path("target/release/examples/rotary_decoder_probe"))
    parser.add_argument("--execute-gpu", action="store_true")
    args = parser.parse_args(argv)
    if args.execute_gpu and args.output is None:
        parser.error("--execute-gpu needs --output pointing to a new directory")
    plan = matrix(args.probe)
    text = json.dumps(plan, indent=2) + "\n"
    if args.output is None:
        print(text, end="")
        return
    args.output.mkdir(parents=True)
    (args.output / "plan.json").write_text(text)
    if args.execute_gpu:
        execute(plan, args.output)


if __name__ == "__main__":
    main()
