"""Exclude prior banks and near copies of the currently selected base documents."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ...contracts import digest, require
from ...corpus.sources import sha
from ...apollo.deps import Novelty, license_allowed
from .collect import LENGTHS, rows


def supplement(base, source, output):
    require(not output.exists(), "output already exists")
    report = json.loads((source / "report.json").read_bytes())
    require(report["sha256"] == digest(source / "train.jsonl"), "changed source release")
    held = set(report["reserved_families"])
    inventory = json.loads((base / "inventory.json").read_bytes())
    held.update(inventory["held"])
    held.update(inventory["retired"])
    seen = Novelty()
    inputs = {}
    for split in ("validation", "train"):
        path = base / f"{split}.jsonl"
        inputs[split] = digest(path)
        require(inputs[split] == inventory["files"][path.name], "changed baseline")
        for row in rows(path):
            raw = row["text"].encode()
            require(row["split"] == split and row["sha256"] == sha(raw), "invalid base source")
            if split == "validation":
                held.add(row["family"])
            seen.check(raw, seed=True)

    counts, excluded, families, licenses = (Counter() for _ in range(4))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        tmp = Path(folder)
        with (tmp / "train.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows(source / "train.jsonl"):
                raw = row["text"].encode()
                require(row["split"] == "train" and row["sha256"] == sha(raw)
                        and row["permitted_use"] == "local-training"
                        and license_allowed(row["license"], row["family"]), "invalid source")
                if row["prior_banks"]:
                    excluded["prior_bank"] += 1
                    continue
                family = row["family"]
                reason = "held_family" if family in held else seen.check(raw)
                if reason:
                    excluded[reason] += 1
                    continue
                n = row["target_tokens"]
                counts.update(files=1, tokens=n)
                for length in LENGTHS:
                    counts[f"full_spans_{length}"] += n // length
                families[family] += n
                licenses[row["license"]] += 1
                print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=stream)
        require(counts["files"] > 0, "no additional files")
        audit = dict(version=1, source=report["sha256"], base=inputs,
                     tokenizer=report["inputs"]["runs/rust-day/tokenizer.json"],
                     totals=counts, excluded=excluded, family_tokens=families,
                     family_count=len(families), licenses=licenses, sha256=digest(tmp / "train.jsonl"))
        (tmp / "report.json").write_text(json.dumps(audit, indent=2, sort_keys=True)+"\n")
        tmp.rename(output)
    print(json.dumps(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    supplement(args.base, args.source, args.output)
