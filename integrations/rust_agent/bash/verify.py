"""Check reviewed synthetic reference commands only. Never run model output here."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile

from ..contracts import digest, require

SPLITS = ("train", "dev", "test")
SANDBOX = [
    "bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent",
    "--new-session", "--clearenv", "--ro-bind", "/usr/bin", "/usr/bin",
    "--ro-bind", "/usr/lib", "/usr/lib", "--ro-bind", "/usr/lib64", "/usr/lib64",
    "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
    "--symlink", "usr/bin", "/bin", "--setenv", "LC_ALL", "C", "--setenv", "PATH", "/usr/bin:/bin",
]
BASH = [
    "--chdir", "/task", "--remount-ro", "/", "/usr/bin/prlimit", "--nproc=24",
    "--as=134217728", "--nofile=48", "--fsize=65536", "--core=0", "--cpu=2",
    "--", "/bin/bash", "--noprofile", "--norc", "-o", "pipefail", "-c",
]


def write_fixture(root, files):
    require(isinstance(files, dict) and 0 < len(files) <= 128, "bad fixture size")
    require(sum(len(x.encode()) for x in files.values()) <= 262144, "oversized fixture")
    for name, contents in files.items():
        require(re.fullmatch(r"[a-zA-Z0-9._/ -]{1,256}", name)
                and all(part not in {"", ".", ".."} for part in name.split("/")), "bad path")
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8") as f:
            f.write(contents)


def execute(files, answer):
    require(0 < len(answer) <= 2048 and len(answer.splitlines()) == 1, "bad answer length")
    with TemporaryDirectory() as work, TemporaryFile() as output, TemporaryFile() as errors:
        write_fixture(Path(work), files)
        proc = subprocess.run([*SANDBOX, "--ro-bind", work, "/task", *BASH, answer],
                              stdin=subprocess.DEVNULL, stdout=output, stderr=errors, timeout=5)
        errors.seek(0)
        output.seek(0)
        stderr = errors.read(1024)
        require(not proc.returncode and not stderr, f"exit {proc.returncode}, stderr {stderr!r}")
        return output.read()


def verify_pair(pair):
    row, hidden = pair
    try:
        require(row["id"] == hidden["id"], "unmatched pair")
        require(row["stdout"] != hidden["stdout"], "counterfactual needs a different answer")
        for fixture in pair:
            expected = fixture["stdout"].encode()
            require(len(expected) < 65536, "oversized response")
            require(execute(fixture["files"], row["answer"]) == expected, "wrong output")
    except Exception as exc:
        raise ValueError(f"fixture failure {row['id']}: {exc}") from exc


def read_pairs(folder, split):
    regular = folder / f"{split}.jsonl"
    hidden = folder / f"{split}.hidden.jsonl"
    with regular.open() as a, hidden.open() as b:
        for row, changed in zip(map(json.loads, a), map(json.loads, b), strict=True):
            require(row["split"] == split, "wrong split")
            yield row, changed


def check_bank(folder, workers):
    ids, prompts, answers = set(), {}, {}
    report = {"version": 1, "splits": {}, "script": digest(__file__)}
    inputs = [folder / f"{s}{suffix}.jsonl" for s in SPLITS for suffix in ("", ".hidden")]
    report["inputs"] = {path.name: digest(path) for path in inputs}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split in SPLITS:
            rows = list(read_pairs(folder, split))
            require(rows, "empty split")
            families = Counter()
            answers[split] = set()
            for row, _ in rows:
                require(row["id"] not in ids, "duplicate ID")
                require(prompts.setdefault(row["prompt"], split) == split, "prompt crosses splits")
                ids.add(row["id"])
                answers[split].add(row["answer"])
                families[row["family"]] += 1
            for i, _ in enumerate(pool.map(verify_pair, rows), 1):
                if i % 500 == 0:
                    print(split, i, "pairs checked", flush=True)
            report["splits"][split] = dict(rows=len(rows), executions=2 * len(rows),
                                           unique_commands=len(answers[split]), families=families,
                                           common_with_train=len(answers[split] & answers["train"]))
            print(split, len(rows), "pairs passed", flush=True)
    require(all(digest(p) == report["inputs"][p.name] for p in inputs), "inputs changed")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--workers", type=int, default=2, choices=(1, 2, 3, 4))
    args = cli.parse_args()
    result = check_bank(args.folder, args.workers)
    with args.report.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
