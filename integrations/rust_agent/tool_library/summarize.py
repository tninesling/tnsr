"""Verify a paired replay and report whole-session bootstrap intervals."""
from collections import Counter
import hashlib
import json
from math import ceil
from pathlib import Path
import random
from statistics import median, mean
import sys


def percentile(seq, p):
    return sorted(seq)[ceil(p * len(seq)) - 1]


def validate(folder):
    config = json.loads((folder / "config.json").read_text())
    n = config["count"]
    for name in ("comparator.rs", "replay.py"):
        digest = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        if config["sources"][name] != digest:
            raise ValueError(f"changed fixture {name}")
    rows = [json.loads(line) for line in (folder / "timings.jsonl").read_text().splitlines()]
    by_key = {(r["arm"], r["mode"], r["session"], r["pos"]): r for r in rows}
    if len(rows) != 30 * n or len(rows) != len(by_key):
        raise ValueError("incomplete or duplicated records")
    for mode in ("single", "sequence"):
        for i in range(n):
            kinds = (["plot", "compare", "compare", "threshold", "batch"] if mode == "sequence"
                     else [["plot", "compare", "threshold"][i % 3]])
            for pos, kind in enumerate(kinds, 1):
                group = [by_key[arm, mode, i, pos] for arm in "ABCDE"]
                if {r["kind"] for r in group} != {kind} or len({r["output_sha256"] for r in group}) != 1:
                    raise ValueError("unmatched requests")
    return config, rows


def summarize(folder):
    config, rows = validate(folder)
    n = config["count"]
    stats, curves = {}, {}
    for arm in "ABCDE":
        seq = [r for r in rows if r["arm"] == arm and r["mode"] == "sequence"]
        one = [r["wall_ms"] for r in rows if r["arm"] == arm and r["mode"] == "single"]
        curves[arm] = [[sum(r["wall_ms"] for r in seq if r["session"] == i and r["pos"] <= p)
                        for i in range(n)] for p in range(1, 6)]
        repeat = [r["wall_ms"] for r in seq if r["pos"] in (3, 5)]
        stats[arm] = dict(sequence_total_ms=sum(curves[arm][-1]),
                          mean_sequence_ms=mean(curves[arm][-1]),
                          median_sequence_ms=median(curves[arm][-1]),
                          one_off_p95_ms=percentile(one, .95),
                          one_off_median_ms=median(one), repeat_median_ms=median(repeat),
                          repeat_p95_ms=percentile(repeat, .95), routes=Counter(r["route"] for r in seq),
                          mean_cumulative_ms=list(map(mean, curves[arm])),
                          median_request_ms=[median(r["wall_ms"] for r in seq if r["pos"] == p)
                                             for p in range(1, 6)],
                          bytes_built=sum(r["bytes_built"] for r in seq))
    rng = random.Random(1219)
    indices = [rng.choices(range(n), k=n) for _ in range(5000)]
    comparisons = {}
    for new, old in ("CA", "DB"):
        improvements = []
        for a, b in zip(curves[new], curves[old], strict=True):
            distribution = [100 * (1 - sum(a[i] for i in idx) / sum(b[i] for i in idx))
                            for idx in indices]
            improvements.append(dict(pct=100 * (1 - sum(a) / sum(b)),
                                     low=percentile(distribution, .025),
                                     high=percentile(distribution, .975)))
        delta = 100 * (stats[new]["one_off_p95_ms"] / stats[old]["one_off_p95_ms"] - 1)
        comparisons[new + "_vs_" + old] = dict(cumulative_savings=improvements,
                                                  single_p95_change_pct=delta,
                                                  passes_screen=improvements[-1]["pct"] >= 20 and delta <= 10)
    builds = [r for r in rows if r["route"] == "build"]
    compiled = [r["compile_ms"] for r in builds]
    return dict(config=config, arms=stats, comparisons=comparisons, records=len(rows),
                builds=len(builds), median_build_ms=median(compiled),
                p95_build_ms=percentile(compiled, .95),
                median_admission_ms=median(r["admission_ms"] for r in builds),
                median_cached_comparison_ms=median(r["wall_ms"] for r in rows
                                                  if r["route"] == "reuse" and r["kind"] == "compare"),
                median_fresh_comparison_ms=median(r["wall_ms"] for r in builds if r["kind"] == "compare"))


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
