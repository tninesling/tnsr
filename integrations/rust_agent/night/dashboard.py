"""Make one offline HTML explorer of observed prompts, answers and checks."""
import argparse
import json
from pathlib import Path

from ..contracts import require
from .build import read_tasks
from .run import read
from .score import summarize
from .sensitivity import variants


def dashboard(root):
    data = read(root / "measurements.json")
    selected = data["selected"]["path"]
    tasks = {s: read_tasks(root, s) for s in ("test", "transfer", "challenge", "dev", "wide")}
    cases = {}
    scores = {}
    labels = {"test": "Main benchmark", "challenge": "Handwritten", "transfer": "Expanded templates",
              "dev": "Original development", "wide": "Broader development"}
    for name, rows in tasks.items():
        cases[name] = [[t["id"],t["kind"],t["prompt"],t["prefix"],t["answer"],t["checks"]] for t in rows]

    def add(key, checkpoint, payload):
        require(summarize(payload["rows"]) == payload["scores"], "score mismatch")
        require([r["id"] for r in payload["rows"]] == [t[0] for t in cases[key]],
                "unexpected task order")
        scores.setdefault(key, {})[checkpoint] = [[r["status"],r["generated"]] for r in payload["rows"]]

    for r in data["runs"]:
        for p in r["points"]:
            current = p["path"]
            for key in tasks:
                if key in p:
                    add(key, current, read(root/current/(key+".json")))
    if "sensitivity" in data:
        extra = variants(tasks["test"],tasks["challenge"])
        labels.update(rename="Rename function",reword="Reword request",omit="Drop final instruction",
                      append="Add instruction",normalize="Add instruction and rename")
        for key, rows in extra.items():
            cases[key] = [[t["id"],t["kind"],t["prompt"],t["prefix"],t["answer"],t["checks"]] for t in rows]
            add(key, selected, read(root/"sensitivity"/(key+".json")))
    payload = json.dumps(dict(selected=selected,cases=cases,scores=scores,labels=labels),
                         ensure_ascii=True,separators=(",",":")).replace("<","\\u003c")
    template = Path(__file__).with_name("dashboard.html").read_text()
    (root/"explore.html").write_text(template.replace("/*RUST_DATA*/null",payload))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    dashboard(cli.parse_args().root)
