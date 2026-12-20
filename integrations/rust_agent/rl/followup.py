"""Bounded paired size study, plus an independent retention check if time permits."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from ..apollo.eval_loss import score
from ..contracts import digest, require
from .overnight import gpu_guard, read, validation


def train(root, trainer, label, model, dataset, start, stop, milestones, parent=None, rate="0.0003"):
    cfg = read(dataset/"dataset.json")
    out = root/label
    metrics = root/f"{label}-{stop}.jsonl"
    require(0 <= start < stop <= cfg["steps"], "invalid training range")
    require(not metrics.exists() and not (out/f"step-{stop}").exists(), "existing result")
    groups = cfg["groups"]
    args = [trainer, "train", dataset, out, "--model", model, "--steps", str(stop-start),
            "--rows-per-update", str(cfg["rows_per_update"]), "--seed", "42",
            "--peak-lr", rate, "--cooldown-percent", "15",
            "--validation-rows", str(len(groups)*cfg["group_rows"]),
            "--validation-group-rows", str(cfg["group_rows"]), "--metrics", metrics,
            "--checkpoint-steps", ",".join(str(n) for n in [*milestones, stop])]
    if start:
        args.extend(["--resume", out/f"step-{start}"])
    else:
        args.append("--validate-initial")
        if parent:
            args.extend(["--init-from", parent])
    gpu_guard()
    before = time.monotonic()
    print("Starting", *args, flush=True)
    with (root/f"{label}-{stop}.log").open("x") as stream:
        subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=True)
    elapsed = time.monotonic()-before
    baseline = validation(root/f"{label}-1000.jsonl" if start else metrics, 0, groups)
    for step in [*milestones, stop]:
        values = validation(metrics, step, groups)
        print(label, step, values, flush=True)
    with metrics.open() as stream:
        training = [r for r in map(json.loads, stream) if r["split"] == "train"]
    require([r["step"] for r in training] == list(range(start+1, stop+1)), "cursor gap")
    checkpoint = out/f"step-{stop}"
    state = read(checkpoint/"state.json")
    require(state["valid_tokens"] == training[-1]["valid_tokens"]
            and state["dataset_sha256"] == digest(dataset/"dataset.json"), "checkpoint mismatch")
    return dict(step=stop, targets=state["valid_tokens"], seconds=elapsed, initial=baseline,
                final=values, seconds_per_update=1.15*sum(r["seconds"] for r in training)/len(training),
                retention_ok=all(values[k] <= 1.15*baseline[k] for k in ("english","rust","papers")))


def horizon(remaining, times):
    # Allow for validation, launches, both instruction stages and CPU scoring.
    for stop in (14000, 12000, 10000, 8000, 6000, 4000, 2000, 1000):
        if (stop-1000)*sum(times)*1.08+1150 <= remaining:
            return stop
    return 1000


def assess(store, root, decoder, label, checkpoint, sample):
    day = store/"runs/rust-day"
    score(day, checkpoint, root, store/"rust-data/eval/teacher", label)
    if sample:
        for level in (1,2):
            subprocess.run([sys.executable, "-m", "integrations.rust_agent.rl.rollouts",
                            decoder, checkpoint, day/"tokenizer.json", root/f"{label}-dev-{level}",
                            "--level", str(level), "--workers", "3"], check=True)


def main(night, trainer, decoder, deadline):
    root = night/"followup"
    store = night.parent
    require(0 < deadline-time.time() <= 10800, "outside training window")
    require(shutil.disk_usage(root).free > 32*1024**3, "insufficient space")
    require(digest(root/"scale/validation.jsonl") == digest(night/"focused/validation.jsonl"),
            "different validation set")
    for name in ("manifest.json", "dev.jsonl"):
        with (root/name).open("xb") as dest:
            dest.write((store/"rust-data/eval"/name).read_bytes())
    results = {}
    def save(label, value):
        results[label] = value
        tmp = root/"progress.tmp"
        tmp.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
        tmp.replace(root/"progress.json")
    def fit(label, *args, **kwargs):
        result = train(root, trainer, label, *args, **kwargs)
        save(label+"-"+str(result["step"]), result)
        return result
    models = ("64m", "32m")
    measured = [fit(m, m, root/"scale", 0, 1000, [250]) for m in models]
    require(measured[0]["targets"] == measured[1]["targets"], "unmatched prefixes")
    stop = horizon(deadline-time.time(), [v["seconds_per_update"] for v in measured])
    save("comparison_step", stop)
    print("Matched horizon", stop, flush=True)
    futures = {}
    with ThreadPoolExecutor(max_workers=1) as cpu:
        def evaluate(label, cp, sample):
            futures[label] = cpu.submit(assess, store, root, decoder, label, cp, sample)
        for model in models:
            if stop > 1000:
                fit(model, model, root/"scale", 1000, stop,
                    [n for n in (2000,4000,6000,8000,10000,12000) if n < stop])
            parent = root/model/f"step-{stop}"
            evaluate(model, parent, False)
            label = model+"-sft"
            fit(label, model, root/"curriculum", 0, 374, [64,160], parent, "2e-5")
            evaluate(label, root/label/"step-374", True)
        require(results[f"32m-{stop}"]["targets"] == results[f"64m-{stop}"]["targets"],
                "unequal target counts")
        # Measure whether a small mixed continuation can recover reading loss.
        # Reuse is intentional. This branch is independent of the size comparison.
        if deadline-time.time() > 920:
            parent = night/"run/focused/step-15575"
            fit("retention", "32m", root/"scale", 0, 3000, [500,1500], parent, "1e-5")
            evaluate("retention", root/"retention/step-3000", False)
        for label, job in futures.items():
            try:
                job.result()
                save(label+"-evaluation", "complete")
            except Exception as exc:
                save(label+"-evaluation", str(exc))
                print("Evaluation failed", label, exc, flush=True)
    print("Training complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("night", "trainer", "decoder"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    options = parser.parse_args()
    main(**vars(options))
