"""Local evaluation entry point. See README.md for protocols and limitations."""

import argparse
import json
from pathlib import Path
import subprocess

from ..contracts import ROUTER_SPLIT, Tokenizer, VERSION, digest, require
from . import router
from .fixtures import fixtures
from .harness import run
from .runner import Checker


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    mine = modes.add_parser("mine", help="freeze private Router exact-edit tasks")
    mine.add_argument("--repo", type=Path, required=True)
    mine.add_argument("--output", type=Path, required=True)
    mine.add_argument("--limit", type=int, default=10)
    smoke = modes.add_parser("smoke", help="scripted trusted fixture check")
    evaluate = modes.add_parser("run", help="score a trusted local generator")
    for mode in (mine, evaluate):
        mode.add_argument("--final-test", action="store_true",
                          help="use the sealed test range instead of dev")
    for mode in (smoke, evaluate):
        mode.add_argument("--tokenizer", type=Path, required=mode is evaluate,
                          default=ROUTER_SPLIT.parent / "fixtures/tokenizer.json")
        mode.add_argument("--context", type=int, default=8192)
        mode.add_argument("--distances", type=int, nargs="+",
                          default=[256] if mode is smoke else [256, 1536, 3584, 7168])
        mode.add_argument("--timeout", type=float, default=30, help="seconds per process")
        mode.add_argument("--retries", type=int, choices=range(3), default=2)
        mode.add_argument("--sandbox", action="store_true", help="require Bubblewrap for rustc")
    evaluate.add_argument("--tasks", type=Path, help="score private Router edits only")
    evaluate.add_argument("--generator", required=True, nargs=argparse.REMAINDER,
                          help="trusted local generator argv, must be last")
    return parser.parse_args()


def main():
    args = parse()
    split = "test" if getattr(args, "final_test", False) else "dev"
    if args.mode == "mine":
        require(1 <= args.limit <= 100, "limit must be between 1 and 100")
        tasks = router.mine(args.repo, split, args.limit)
        router.save(args.output, tasks)
        print(json.dumps(dict(version=VERSION, split=split, tasks=len(tasks),
                              sha256=digest(args.output), split_sha256=digest(ROUTER_SPLIT))))
        return
    require(0 < args.timeout <= 3600 and 0 < args.context <= 65536
            and all(0 < n <= 32768 for n in args.distances), "invalid budget")
    codec = Tokenizer.load(args.tokenizer)
    if args.mode == "smoke":
        args.generator = None
        args.tasks = None
    else:
        require(args.generator, "missing generator command")
    if args.tasks:
        tasks = router.load(args.tasks, split)
        args.retries = 0
        checker = None
    else:
        require(split == "dev", "synthetic fixtures are dev only")
        require(args.mode == "smoke" or args.sandbox,
                "generated Rust requires --sandbox and a working Bubblewrap installation")
        tasks = list(fixtures(codec, args.distances))
        checker = Checker(args.sandbox, args.timeout)
    report = run(tasks, codec, args, checker)
    report.update(tokenizer_sha256=digest(args.tokenizer), split_sha256=digest(ROUTER_SPLIT),
                  sandbox=bool(args.sandbox and checker))
    if args.tasks:
        report["tasks_sha256"] = digest(args.tasks)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError, KeyError, TypeError) as exc:
        raise SystemExit(f"evaluation failed: {exc}") from None
