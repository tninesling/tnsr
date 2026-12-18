"""Freeze a local study, run one bounded cell or compare completed cells."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from ..contracts import digest, require
from . import MODELS
from .study import PROFILES, lock, read, train, verify, write


def completed(root, profile):
    study_hash = digest(root / "study.json")
    for path in sorted((root / profile).glob("*/complete.json")):
        meta = read(path.parent / "run.json")
        complete = read(path)
        require(meta["study_sha256"] == study_hash and meta["profile"] == profile
                and complete["metrics_sha256"] == digest(path.parent / "metrics.jsonl"),
                "mixed study or changed metrics")
        yield meta, complete


def compare(root, profile):
    cfg = read(root / "study.json")["profiles"][profile]
    cells = {(m["model"], m["seed"]): c["observations"] for m, c in completed(root, profile)}
    print("model,seed,mark,step,training_seconds,targets,targets_per_second,loss,causal,infill")
    for seed in cfg["seeds"]:
        for model in cfg["models"]:
            for row in cells.get((model, seed), []):
                for mark in row["marks"] or ["exhausted"]:
                    print(model, seed, mark, row["step"], row["train_s"], row["targets"],
                          row["targets_s"], row["validation_loss"], row["causal_loss"],
                          row["infill_loss"], sep=",")


def evaluate(root, binary, profile, model, seed, step, suite, cached_decoder=None):
    spec = verify(root, binary)
    require(any(meta["model"] == model and meta["seed"] == seed and step > 0
                and any(row["step"] == step for row in cell["observations"])
                for meta, cell in completed(root, profile)), "unknown completed checkpoint")
    folder = root / profile / f"{model}-{seed}"
    checkpoint = folder / f"step-{step}"
    tokenizer = root / "corpus/tokenizer.json"
    command = [sys.executable, "-m", "integrations.rust_agent.evaluation", "run",
               "--tokenizer", str(tokenizer), "--context", "1024", "--timeout", "30"]
    if suite == "router":
        command += ["--tasks", str(root / "router-dev.jsonl")]
    else:
        command += ["--sandbox", "--retries", "2", "--distances", *map(str, spec["distances"])]
    decoder = cached_decoder or binary
    command += ["--generator", str(decoder), "generate", str(checkpoint), str(tokenizer)]
    if cached_decoder:
        command.append("--cached")
    result = json.loads(subprocess.check_output(command))
    require(result["suite_sha256"] == spec[f"{suite}_dev"]["sha256"], "suite changed")
    backend = "cached" if cached_decoder else "reference"
    result.update(backend=backend, decoder_sha256=digest(decoder),
                  study_sha256=digest(root / "study.json"), model=model, seed=seed, step=step)
    suffix = "-cached" if cached_decoder else ""
    write(folder / f"{suite}-step-{step}{suffix}.json", result)
    print(json.dumps(result["summary"], indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    for name in ("freeze", "run", "compare", "evaluate"):
        mode = modes.add_parser(name)
        mode.add_argument("root", type=Path)
        if name != "compare":
            mode.add_argument("--binary", type=Path, default=Path("target/release/examples/rust_agent"))
        if name != "freeze":
            mode.add_argument("--profile", choices=PROFILES, required=True)
        if name in ("run", "evaluate"):
            mode.add_argument("--model", choices=MODELS, required=True)
            mode.add_argument("--seed", type=int, default=42)
        if name == "evaluate":
            mode.add_argument("--step", type=int, required=True)
            mode.add_argument("--cached-decoder", type=Path,
                              help="separate CPU evaluation binary with incremental generation")
            mode.add_argument("--suite", choices=("router", "rust"), required=True)
    a = cli.parse_args()
    if a.mode == "freeze":
        lock(a.root, a.binary)
    elif a.mode == "run":
        train(a.root, a.binary, a.profile, a.model, a.seed)
    elif a.mode == "evaluate":
        evaluate(a.root, a.binary, a.profile, a.model, a.seed, a.step, a.suite, a.cached_decoder)
    else:
        compare(a.root, a.profile)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"scaling study failed: {exc}") from None
