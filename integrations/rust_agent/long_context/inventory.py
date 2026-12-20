"""Recover complete Rust files from the screened v2 bank using the original sources.

The 1024-token bank establishes admission and provenance. Its shuffled chunks
must never be concatenated to construct a longer document.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..contracts import ROUTER_SPLIT, digest, require


def records(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def eligible(row, held, approved):
    key = row["family"], row["path"], row["sha256"]
    if row["family"] in held:
        return "validation" if row.get("split") == "validation" else None
    if key in approved:
        return "train"
    return None


def build(store, output):
    require(not output.exists(), "choose a new inventory destination")
    day = store / "runs/rust-day"
    bank = store / "oxide-v2/screened/apollo-oxide"
    policy = store / "rust-data/split-v2/policy.json"
    dev = store / "rust-data/eval/dev.jsonl"
    config = json.loads((bank / "bank.json").read_text())
    frozen = json.loads(policy.read_text())
    held = set(frozen["held"])
    require(held and not held.intersection(frozen["retired"]), "invalid family policy")
    require(digest(ROUTER_SPLIT) == frozen["router_split"], "Router split changed")
    router = json.loads(ROUTER_SPLIT.read_text())
    inputs = {
        "source": store / "apollo-source/source/train.jsonl",
        "oxide": store / "oxide-v2/screened/train.jsonl",
        "deps": store / "apollo-deps/deps/train.jsonl",
        "prior": day / "rust.jsonl",
    }
    expected = dict(config["inputs"], prior=frozen["inputs"]["rust.jsonl"],
                    spans=config["spans"], tokenizer=frozen["inputs"]["tokenizer.json"])
    files = dict(inputs, spans=bank / "spans.jsonl", policy=policy,
                 dev=dev, tokenizer=day / "tokenizer.json")
    digests = {k: digest(path) for k, path in files.items()}
    for key, actual in digests.items():
        require(actual == expected[key], f"source changed: {key}")
    approved = {}
    for row in records(files["spans"]):
        if row["origin"] not in inputs or row["split"] != "train":
            continue
        # Recover long files only. The last short tail may be absent in the bank.
        if row["offset"] + row["length"] < 1900:
            continue
        key = row["family"], row["path"], row["sha256"]
        approved[key] = {k: row[k] for k in ("revision", "bucket", "origin", "license")}
    blocked = {row["sha256"] for row in records(dev)}
    answers = {''.join(row["answer"].split()) for row in records(dev)}
    require(answers and "" not in answers, "missing development exclusions")
    seen = set()
    counts, dropped = Counter(), Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp)
        with (dest / "train.jsonl").open("x") as train, (dest / "validation.jsonl").open("x") as valid:
            for origin, path in inputs.items():
                for row in records(path):
                    split = eligible(row, held, approved)
                    if not split or not row["path"].endswith(".rs"):
                        continue
                    if split == "validation" and (origin != "prior" or row["bytes"] < 3500):
                        continue
                    if (row["family"] == "github.com/" + router["repository"]
                            and row["revision"] != router["train_revision"]):
                        dropped["router_revision"] += 1
                        continue
                    if split == "train":
                        meta = approved[row["family"], row["path"], row["sha256"]]
                        if meta["origin"] != origin:
                            continue
                        row.update(meta)
                    else:
                        row.update(origin="prior_validation", revision=row.get("crate_version") or row.get("revision"))
                    require(row["permitted_use"] == "local-training" and row["license"] and row["revision"],
                            "missing local source provenance")
                    require(sha256(row["text"].encode()).hexdigest() == row["sha256"], "corrupt document")
                    if row["sha256"] in seen:
                        dropped["duplicate"] += 1
                        continue
                    normalized = ''.join(row["text"].split())
                    if row["sha256"] in blocked or any(answer in normalized for answer in answers):
                        dropped["dev_overlap"] += 1
                        continue
                    row.update(split=split, retired_holdout=row["family"] in frozen["retired"])
                    seen.add(row["sha256"])
                    counts[row["origin"]] += 1
                    print(json.dumps(row, ensure_ascii=False, separators=(",", ":")),
                          file=train if split == "train" else valid)
        require(counts["prior_validation"] and counts["source"], "missing source or validation data")
        report = dict(inputs=digests, counts=counts, exclusions=dropped, held=sorted(held),
                      retired=frozen["retired"], files={p.name: digest(p) for p in sorted(dest.glob("*.jsonl"))})
        (dest / "inventory.json").write_text(json.dumps(report, indent=2) + "\n")
        dest.rename(output)
        print(json.dumps(dict(counts=counts, exclusions=dropped)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("output", type=Path)
    build(**vars(parser.parse_args()))
