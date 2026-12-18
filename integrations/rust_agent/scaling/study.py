"""Lock a study to one token stream, hardware sweep, trainer and development set."""
import hashlib
import json
import subprocess
import time

from . import MODELS
from ..contracts import ROUTER_SPLIT, Tokenizer, digest, require
from ..evaluation import router
from ..evaluation.fixtures import fixtures
from ..evaluation.harness import render


PROFILES = {
    "smoke": dict(models=["126m", "250m"], seeds=[42], seconds=[12], steps=[4], validation_rows=16),
    "study": dict(models=list(MODELS), seeds=[42, 123], seconds=[30, 90, 180],
                  steps=[8, 32], validation_rows=None),
    "hours": dict(models=list(MODELS), seeds=[42, 123], seconds=[3600, 14400, 28800],
                  steps=[1024, 4096, 16384], validation_rows=None),
}


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x") as f:
        print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), file=f)


def suite(rows, codec, context):
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    sizes = [len(render(task, codec)["prompt_ids"]) + task["max_new_tokens"] for task in rows]
    return dict(sha256=hashlib.sha256(encoded).hexdigest(), tasks=len(rows),
                within_context=sum(n <= context for n in sizes))


def specification(root, binary):
    corpus = root / "corpus"
    manifest = read(corpus / "dataset.json")
    require(manifest["sequence"] == 1024 and manifest["vocab_size"] == 16384
            and manifest["split_sha256"] == digest(ROUTER_SPLIT)
            and manifest["recipe"].get("balance_rows") == 8, "expected balanced 1K study corpus")
    codec = Tokenizer.load(corpus / "tokenizer.json")
    dev = router.load(root / "router-dev.jsonl", "dev")
    require(dev, "empty development set")
    matrix = root / "bench/matrix.jsonl"
    probes = list(map(json.loads, matrix.read_bytes().splitlines()))
    fits = {r["model"]: r["parameters"] for r in probes
            if r["sequence"] == 1024 and r["status"] == "ok"}
    require(set(MODELS) == set(fits), "missing 1K hardware result")
    totals = {key: sum(s["rows"] for s in manifest["shards"] if s["split"] == key)
              for key in ("train", "validation")}
    require(totals["validation"] >= 16 and totals["train"] >= 8 * 32, "insufficient rows")
    distances = [128, 512]
    return dict(version=1, trainer_sha256=digest(binary), matrix_sha256=digest(matrix),
                dataset_sha256=digest(corpus / "dataset.json"), parameters=fits, profiles=PROFILES,
                rows_per_update=8, rows=totals, distances=distances,
                tokenizer_sha256=digest(corpus / "tokenizer.json"),
                router_dev=suite(dev, codec, 1024),
                rust_dev=suite(list(fixtures(codec, distances)), codec, 1024))


def lock(root, binary):
    subprocess.run([binary, "inspect", root / "corpus"], check=True)
    spec = specification(root, binary)
    write(root / "study.json", spec)
    print(json.dumps(spec, indent=2))


def verify(root, binary):
    spec = read(root / "study.json")
    require(spec == specification(root, binary), "study inputs changed, create a new freeze")
    return spec


def train(root, binary, profile, model, seed):
    spec = verify(root, binary)
    cfg = spec["profiles"][profile]
    require(model in cfg["models"] and seed in cfg["seeds"], "model/seed outside profile")
    out = root / profile / f"{model}-{seed}"
    total = spec["rows"]["train"] // spec["rows_per_update"]
    require(max(cfg["steps"]) <= total, "too few distinct rows for planned step milestones")
    validation = cfg["validation_rows"] or spec["rows"]["validation"]
    cmd = [str(binary), "train", str(root / "corpus"), str(out), "--model", model,
           "--steps", str(total), "--seed", str(seed), "--validate-initial",
           "--rows-per-update", str(spec["rows_per_update"]), "--validation-rows", str(validation),
           "--checkpoint-seconds", ",".join(map(str, cfg["seconds"])),
           "--checkpoint-steps", ",".join(map(str, cfg["steps"])), "--metrics", str(out / "metrics.jsonl")]
    out.mkdir(parents=True)
    write(out / "run.json", dict(study_sha256=digest(root / "study.json"), model=model, seed=seed,
                                 profile=profile, command=cmd))
    started = time.monotonic()
    with (out / "train.log").open("x") as log:
        subprocess.run(cmd, stdout=log, check=True)
    duration = time.monotonic() - started
    summary = summarize(out, spec, cfg)
    write(out / "complete.json", dict(wall_seconds=duration, observations=summary,
                                       metrics_sha256=digest(out / "metrics.jsonl")))
    print(json.dumps(summary, indent=2))


def summarize(out, spec, cfg):
    records = list(map(json.loads, (out / "metrics.jsonl").read_bytes().splitlines()))
    elapsed = 0.
    step = tokens = 0
    result = []
    times = iter(cfg["seconds"])
    deadline = next(times, None)
    for row in records:
        if row["split"] == "train":
            step += 1
            elapsed += row["seconds"]
            tokens += row["causal_targets"] + row["infill_targets"]
            require(row["step"] == step and tokens == row["valid_tokens"], "discontinuous metrics")
            continue
        require(row["split"] == "validation" and row["step"] == step, "invalid validation step")
        marks = []
        if step:
            state = read(out / f"step-{step}/state.json")
            require(state["dataset_sha256"] == spec["dataset_sha256"]
                    and state["valid_tokens"] == tokens and abs(state["training_seconds"] - elapsed) < 1e-6,
                    "checkpoint disagrees with metrics")
            if step in cfg["steps"]:
                marks.append(f"step-{step}")
            while deadline is not None and elapsed >= deadline:
                marks.append(f"seconds-{deadline}")
                deadline = next(times, None)
        else:
            marks.append("initial")
        result.append(dict(step=step, marks=marks, targets=tokens, train_s=elapsed,
                           targets_s=tokens / elapsed if elapsed else None,
                           validation_loss=row["loss"], causal_loss=row["causal_loss"],
                           infill_loss=row["infill_loss"]))
    require(result and result[0]["step"] == 0 and result[-1]["step"] == step > 0,
            "missing validation boundary")
    require(deadline is None or step == spec["rows"]["train"] // spec["rows_per_update"],
            "unfinished run")
    return result
