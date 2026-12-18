"""Collect audited measurements without retraining or rescoring any task."""
from pathlib import Path

from ..contracts import digest, require
from .build import read_tasks
from .run import read, publish
from .score import summarize
from .stages import checkpoints, metrics, scored, verify_run, best


def measurement(root, cp, split):
    data = read(cp / f"{split}.json")
    scores = scored(cp, split)
    rows = data["rows"]
    tasks = read_tasks(root, split)
    require(scores == summarize(rows) and len(rows) == len(tasks), "invalid summary")
    require(data["decoder_sha256"] == digest(root / "eval_cpu"), "decoder changed")
    require(data["model_sha256"] == digest(cp / "model/weights.f32"), "weights changed")
    for row, task in zip(rows, tasks):
        require((row["id"], row["kind"]) == (task["id"], task["kind"]) and
                row["exact"] == (row["generated"] == task["answer"])
                and row["stopped"] == (row["tokens"] < task["max_new_tokens"]), "task mismatch")
    return scores


def collect(root):
    chosen = root / (root / "SELECTED").read_text().strip()
    require(read(root / "finished.json")["selected"] == str(chosen), "wrong selection")
    runs, candidates = [], []
    folders = sorted((p.parent for p in root.glob("*/run.json")),
                     key=lambda p: read(p / "run.json")["started"])
    for folder in folders:
        run = read(folder / "run.json")
        command = run["command"]
        parent = Path(command[command.index("--init-from")+1]) if "--init-from" in command else None
        verify_run(folder, parent)
        manifest = Path(command[2]) / "dataset.json"
        require(digest(manifest) == run["dataset_sha256"], "corpus changed")
        require(digest(Path(command[0])) == run["trainer_sha256"], "trainer changed")
        losses = metrics(folder / "metrics.jsonl")
        points = []
        for cp in checkpoints(folder):
            state = read(cp / "state.json")
            point = dict(step=state["step"], seconds=state["training_seconds"],
                         targets=state["valid_tokens"], rows=state["next_row"],
                         loss=losses[state["step"]], path=str(cp.relative_to(root)))
            for split in ("dev", "wide", "test", "challenge", "transfer"):
                if (cp / f"{split}.json").exists():
                    point[split] = measurement(root, cp, split)
            if parent:
                candidates.append(cp)
            points.append(point)
        runs.append(dict(name=folder.name, model=run["model"], phase=folder.name.split("-")[0],
                         start=run["started"], wall=read(folder / "complete.json")["wall_s"],
                         weights=read(manifest)["group_weights"], parent=str(parent.relative_to(root))
                         if parent else None, initial=losses[0], points=points))
    require(best(candidates, ("dev", "wide")) == chosen, "selection rule mismatch")
    primary = next(p for run in runs for p in run["points"] if p["path"] == str(chosen.relative_to(root)))
    for split, n in [("test", 560), ("challenge", 21), ("transfer", 112)]:
        require(primary[split]["all"]["n"] == n, "missing tasks")
    # Trace ancestry, since the last checkpoint of a stage need not win.
    lineage = []
    current = primary["path"]
    while current:
        stage = next(r for r in runs if r["name"] == current.split("/")[0])
        lineage.append(next(p for p in stage["points"] if p["path"] == current))
        current = stage["parent"]
    require(len(lineage) <= len(runs), "cycle in lineage")
    report = dict(runs=runs, selected=primary, lineage=[p["path"] for p in reversed(lineage)],
                  training_s=sum(r["points"][-1]["seconds"] for r in runs),
                  lineage_rows=sum(p["rows"] for p in lineage), lineage_targets=sum(p["targets"] for p in lineage),
                  lineage_s=sum(p["seconds"] for p in lineage), finished=read(root/"finished.json")["time"],
                  bytes=sum(p.stat().st_size for p in root.rglob("*") if p.is_file()))
    publish(root / "measurements.json", report)
    return report


def examples(root, cp, split):
    tasks = read_tasks(root, split)
    records = read(root / cp / (split+".json"))["rows"]
    return [dict(**t, prediction=r["generated"], status=r["status"]) for t, r in zip(tasks, records, strict=True)]
