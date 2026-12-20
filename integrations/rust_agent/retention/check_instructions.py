"""Round-trip the instruction pack and run negative controls without a GPU."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from ..contracts import SPECIAL, Tokenizer, digest, require
from ..evaluation.runner import Checker
from ..night.build import read_tasks, source, verify
from . import instructions, long_tasks, pack, wording
from .replay512 import allocation, interleave


def check_rows(day, folder, bank):
    info = json.loads((folder / "dataset.json").read_bytes())
    require(digest(day / "tokenizer.json") == digest(folder / "tokenizer.json")
            == info["tokenizer_sha256"], "tokenizer mismatch")
    codec = Tokenizer.load(day / "tokenizer.json")
    records = {}
    for shard in info["shards"]:
        path = folder / shard["file"]
        require(shard["sha256"] == digest(path), "changed packed shard")
        records[shard["split"]] = [json.loads(line) for line in path.read_bytes().splitlines()]
    tasks = []
    for split in ("train", "dev"):
        for index, t in enumerate(bank[split]):
            row = pack.encode(codec, t, split)[0]
            answer = [token for token, mask in zip(row["tokens"][1:], row["loss_mask"], strict=True)
                      if mask]
            require(answer[-1] == SPECIAL["eos"] and codec.decode(answer[:-1]).decode() == t["answer"],
                    f"target mask changed for {t['id']}")
            if split == "train":
                tasks.append(row)
            else:
                require(row == records["validation"][index], "validation task changed")
    lengths = allocation(sum(sum(row["loss_mask"]) for row in tasks), 10)
    expected = interleave(day, tasks, lengths)
    for (_, reference), actual in zip(expected, records["train"], strict=True):
        require(reference == actual, f"unexpected training content at {actual['id']}")
    test_ids = {t["id"] for t in bank["test"]}
    require(not any(r["id"] in test_ids for rows in records.values() for r in rows),
            "test task in packed data")
    return codec


def swaps(panel):
    """Rotate answers within each signature. Reject for behavior, not syntax."""
    verify(panel)
    checker = Checker(True, 10)
    grouped = defaultdict(list)
    for task in panel:
        grouped[task["domain"]].append(task)
    for group in grouped.values():
        for t, other in zip(group, group[1:] + group[:1], strict=True):
            require(t["prefix"] == other["prefix"], "mismatched signatures")
            body = other["answer"]
            require(checker._compile(source(t, body, False))[0] == "ok", "swap did not compile")
            status, detail = checker._compile(source(t, body))
            require(status == "error" and "E0080" in detail, f"weak checks for {t['id']}")


def check(day, root, folder):
    bank = {k: read_tasks(root, k) for k in ("train", "dev", "test")}
    for split, rows in instructions.make_splits().items():
        require(json.loads(json.dumps(rows)) == bank[split], f"stale {split} bank")
    codec = check_rows(day, folder, bank)
    panel = wording.variants(bank["test"])
    stats = long_tasks.lengths_report(codec, panel)
    swaps(panel)
    original = long_tasks.make_splits()
    matched = {k: [t for t in bank[k] if t["domain"] == "algorithm"] for k in bank}
    print("Correct family predictions from the header alone")
    for name, data in [("original", original), ("renamed", matched), ("full", bank)]:
        hits = instructions.signature_baseline(data["train"], data["dev"])
        print(name, hits, "/", len(data["dev"]))
    print("Paired references verified and swaps rejected", len(panel), stats)
    print("Verified pack", digest(folder / "dataset.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    check(**vars(parser.parse_args()))
