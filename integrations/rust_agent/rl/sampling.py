"""Choose temperatures before sampling, using only earlier same-stage training reports."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from ..contracts import require


def sampling_plan(out, history, stage, base):
    """Use at most the last three completed rounds of this Rust stage."""
    require(.5 <= base <= 1.5, "adaptive base temperature must be in [0.5, 1.5]")
    families = defaultdict(list)
    sources = []
    for record in reversed(history):
        if record["stage"] != stage:
            continue
        number = record["round"]
        data = (Path(out)/f"round-{number:04d}"/"report.json").read_bytes()
        require(sha256(data).hexdigest() == record["report_sha256"],
                "changed sampling history")
        report = json.loads(data)
        require(report["split"] == "train" and report["seed"] == record["seed"]
                and report["offset"] == record["offset"] and report["stats"] == record["stats"],
                "wrong sampling history")
        sources.append(dict(round=number, report_sha256=record["report_sha256"]))
        for row in report["groups"]:
            if "timeout" not in row["statuses"]:
                families[row["family"]].append(row)
        if len(sources) == 3:
            break

    temperatures = {}
    for family, rows in sorted(families.items()):
        if len(rows) < 2:
            continue
        # Increase exploration for repeated identical edits. Concentrate the
        # distribution on diverse but uniformly failing families. Always move
        # from the configured base, so the adjustments cannot compound.
        identical = sum(r["distinct"] == 1 for r in rows)
        if identical * 3 >= len(rows) * 2:
            temperatures[family] = min(1.5, round(base + .4, 6))
        elif not any(r["passes"] for r in rows):
            temperatures[family] = max(.5, round(base - .15, 6))
    return dict(version=1, stage=stage, base=base, sources=sources, temperatures=temperatures)


def temperature_for(plan, base, task):
    if plan is None:
        return base
    require(plan["version"] == 1 and plan["base"] == base, "bad temperature plan")
    value = plan["temperatures"].get(task["family"], base)
    require(.5 <= value <= 1.5, "out of range adaptive temperature")
    return value
