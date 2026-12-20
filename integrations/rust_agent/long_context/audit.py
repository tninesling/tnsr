"""Audit progressive training exposure and compare the fixed validation sets."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from ..contracts import digest, require
from .packing import LENGTHS


def verify(documents, assignments, n):
    for key in documents:
        require(assignments.setdefault(key, n) == n, "train document reused across context lengths")


def audit(root):
    stages = root / "stages"
    index = json.loads((stages / "index.json").read_text())
    require(index["progressive"], "expected a progressive data build")
    inventory = json.loads((root / "base/inventory.json").read_text())
    held = set(inventory["held"])
    require(inventory["inputs"]["policy"] == index["policy_sha256"], "split policy changed")
    sources = [
        root / "examples/train.jsonl", root / "base/train.jsonl",
        root / "sources/supplement/train.jsonl", root / "base/validation.jsonl",
    ]
    require(index["inputs"] == [dict(file=p.name, sha256=digest(p)) for p in sources], "source changed")
    assignments = {}
    per_file = defaultdict(list)
    paired = set()
    rows_seen = set()
    summary = {}
    for n in LENGTHS:
        folder = stages / str(n)
        require(digest(folder / "dataset.json") == index["datasets"][str(n)], "manifest changed")
        meta = json.loads((folder / "dataset.json").read_text())
        control = json.loads((root / "control" / str(n) / "dataset.json").read_text())
        lineage = folder / "provenance.jsonl"
        require(digest(lineage) == meta["provenance_sha256"], "lineage changed")
        require(meta["tokenizer_sha256"] == inventory["inputs"]["tokenizer"]
                and meta["policy_sha256"] == index["policy_sha256"], "tokenizer or split changed")
        require(meta["sequence"] == n and meta["rows_per_update"] * n == 8192, "incorrect update size")
        shards = {s["split"]: s for s in meta["shards"]}
        for shard in shards.values():
            require(digest(folder / shard["file"]) == shard["sha256"], "shard changed")
        baseline = next(s for s in control["shards"] if s["split"] == "validation")
        require(shards["validation"] == baseline, "validation differs between builds")
        counts, origins, buckets = Counter(), Counter(), Counter()
        distances = []
        with lineage.open() as stream:
            for row in map(json.loads, stream):
                split = row["split"]
                counts[split] += 1
                require((row["family"] in held) == (split == "validation"), "family leakage")
                if split == "validation":
                    continue
                require(row["id"] not in rows_seen, "duplicate training row")
                rows_seen.add(row["id"])
                origins[str(sources[row["input"]].parent.name)] += 1
                if "sources" in row:
                    docs = [s["sha256"] for s in row["sources"]]
                    require(len(docs) == 2 and len(set(docs)) == 2 and paired.isdisjoint(docs),
                            "duplicate linked file")
                    paired.update(docs)
                    verify(docs, assignments, n)
                    link = row["relation"]
                    require(link["use_token"] - link["declaration_token"] == link["distance"] > 512,
                            "invalid cross-file evidence")
                    distances.append(link["distance"])
                    buckets["linked"] += 1
                else:
                    key = row["source_sha256"]
                    verify([key], assignments, n)
                    per_file[key].append((row["token_start"], row["token_end"]))
                    buckets[row["bucket"]] += 1
        require(counts == {k: s["rows"] for k, s in shards.items()}, "provenance row counts disagree")
        require(counts["train"] % meta["rows_per_update"] == 0, "partial update")
        summary[n] = dict(rows=counts, targets=shards["train"]["valid_tokens"],
                          updates=counts["train"] // meta["rows_per_update"],
                          origins=origins, buckets=buckets,
                          median_link_distance=median(distances) if distances else None)
    require(paired.isdisjoint(per_file), "linked source also used as a standalone file")
    for spans in per_file.values():
        spans.sort()
        require(all(a < b for a, b in spans) and all(x[1] <= y[0] for x,y in zip(spans, spans[1:])),
                "overlapping source windows")
    return dict(stages=summary, targets=sum(s["targets"] for s in summary.values()),
                training_files=len(assignments), linked_examples=len(paired) // 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
