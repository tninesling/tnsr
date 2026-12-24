"""Audit a completed short study and refit baselines at each actual exposure."""
import argparse
import json
import math
from pathlib import Path

from ..baseline import score_prefixes
from ..checkpoints import parts
from ..rl.checkpoint import native
from ..contracts import digest, require
from ..evaluation.harness import summary
from .study import read, summarize


def check_archive(folder, spec, model, seed, step):
    state = read(folder / "state.json")
    require(state["step"] == step and state["sequence"] == 1024
            and state["next_row"] == step * spec["rows_per_update"]
            and state["seed"] == seed and state["rows_per_update"] == spec["rows_per_update"]
            and state["tokenizer_sha256"] == spec["tokenizer_sha256"], "wrong run identity")
    if native(folder):
        for name, item in parts(folder, training=True).items():
            n = sum(t["count"] for t in item["tensors"])
            require(n == (1 if name == "model" else 2) * spec["parameters"][model],
                    f"wrong element count in {name}")
        return
    for name, factor in (("model", 1), ("optimizer", 2)):
        manifest = read(folder / name / "manifest.json")
        n = sum(t["count"] for t in manifest["tensors"])
        require(manifest["dtype"] == "f32-le" and manifest["data_file"] == "weights.f32"
                and (name == "model" or manifest["config"]["step"] == step)
                and n == factor * spec["parameters"][model]
                and (folder / name / "weights.f32").stat().st_size == 4 * n,
                f"wrong tensor count or file size in {folder / name}")


def evaluation(folder, spec, study_hash, model, seed, step, suite):
    path = folder / f"{suite}-step-{step}-cached.json"
    result = read(path)
    frozen = spec[f"{suite}_dev"]
    require(result["mode"] == "run" and result["context"] == 1024 and result["timeout"] == 30
            and result["retries"] == (2 if suite == "rust" else 0)
            and result["model"] == model and result["seed"] == seed and result["step"] == step
            and result["study_sha256"] == study_hash and result["suite_sha256"] == frozen["sha256"]
            and result["split"] == "dev" and result["tokenizer_sha256"] == spec["tokenizer_sha256"]
            and result["summary"]["tasks"] == frozen["tasks"] and result["backend"] == "cached"
            and (suite == "router" or result["sandbox"]), f"unexpected evaluation in {path}")
    scores = summary(result["tasks"])
    require(scores == result["summary"], f"task results disagree with summary in {path}")
    scores["at_token_limit"] = sum(
        a["generated_tokens"] == a["max_new_tokens"]
        for task in result["tasks"] for a in task["attempts"])
    return result["decoder_sha256"], scores


def accounting(folder, prefixes):
    """Check that updates share the same targets, padding and learning rates across runs."""
    positions = 0
    validation_s = 0.
    validation = None
    for record in map(json.loads, (folder / "metrics.jsonl").read_bytes().splitlines()):
        require(math.isfinite(record["seconds"]) and record["seconds"] > 0, "invalid duration")
        targets = (record["causal_targets"], record["infill_targets"])
        if record["split"] == "train":
            step = record["step"]
            batch = (targets, record["positions"], record["learning_rate"])
            require(prefixes.setdefault(step, batch) == batch, f"training mismatch at step {step}")
            positions += record["positions"]
        else:
            validation_s += record["seconds"]
            if validation is None:
                validation = targets
            require(validation == targets, "validation targets changed")
    return dict(train_positions=positions, validation_s=validation_s, validation_targets=validation)


def analyze(root, with_edits):
    spec = read(root / "study.json")
    study_hash = digest(root / "study.json")
    cfg = spec["profiles"]["study"]
    require(digest(root / "corpus/dataset.json") == spec["dataset_sha256"], "different corpus")
    expected_marks = {"initial"} | {f"step-{s}" for s in cfg["steps"]} | {
        f"seconds-{t}" for t in cfg["seconds"]}
    prefixes = {}
    counts = set()
    results = []
    decoder = None
    for model in cfg["models"]:
        for seed in cfg["seeds"]:
            folder = root / "study" / f"{model}-{seed}"
            run, done = read(folder / "run.json"), read(folder / "complete.json")
            require(run["study_sha256"] == study_hash and run["model"] == model
                    and run["seed"] == seed and run["profile"] == "study"
                    and digest(folder / "metrics.jsonl") == done["metrics_sha256"], "run mismatch")
            observations = summarize(folder, spec, cfg)
            require(observations == done["observations"]
                    and {m for row in observations for m in row["marks"]} == expected_marks,
                    f"incomplete measurements in {folder}")
            for row in observations:
                require(all(math.isfinite(row[k]) for k in
                            ("validation_loss", "causal_loss", "infill_loss")), "invalid loss")
                step = row["step"]
                if step:
                    counts.add(row["targets"])
                    check_archive(folder / f"step-{step}", spec, model, seed, step)
            cell = dict(model=model, seed=seed, wall_s=done["wall_seconds"],
                        observations=observations, **accounting(folder, prefixes))
            if with_edits:
                for suite in ("router", "rust"):
                    sha, summary = evaluation(folder, spec, study_hash, model, seed,
                                              observations[-1]["step"], suite)
                    decoder = decoder or sha
                    require(decoder == sha, "mixed evaluation binaries")
                    cell[suite] = summary
            results.append(cell)

    baselines = score_prefixes(root / "corpus", counts)
    validation = next(iter(baselines.values()))["validation"]
    for cell in results:
        require(cell["validation_targets"] == (validation["causal"]["targets"],
                                               validation["infill"]["targets"]),
                "baseline and model validation counts differ")
        for row in cell["observations"]:
            if row["targets"]:
                row["baselines"] = baselines[row["targets"]]["validation"]
    return dict(version=1, study_sha256=study_hash, decoder_sha256=decoder, runs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--with-edits", action="store_true", help="require both development suites")
    args = parser.parse_args()
    print(json.dumps(analyze(args.root, args.with_edits), indent=2, allow_nan=False))
