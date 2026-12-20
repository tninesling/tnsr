"""Verify retained file provenance and count standalone tokens before final mixing.

Use the existing workday codec and tokenizer. The 1,020-token chunk report
follows day.bank.spans. Full-row padding here is a single-document estimate,
not the coordinator's final packed exposure, validation metric or target count.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tarfile

from ..contracts import Tokenizer, digest, require
from ..corpus.sources import sha
from ..day.codec import encoded, encoder
from .deps_inventory import caches, locate


def verified(root):
    inventory = json.loads((root / "inventory.json").read_text())
    report = json.loads((root / "report.json").read_text())
    require(digest(root / "train.jsonl") == report["candidates_sha256"], "candidate file changed")
    index = {p["checksum"]: p for p in inventory["packages"] if not p["skip"]}
    documents = defaultdict(list)
    seen = set()
    with (root / "train.jsonl").open() as stream:
        for row in map(json.loads, stream):
            require(row["sha256"] not in seen, "duplicate candidate")
            seen.add(row["sha256"])
            documents[row["archive_sha256"]].append(row)
    for checksum, rows in documents.items():
        p = index[checksum]
        path = locate(p, caches(root))
        require(path, f"missing verified archive {p['name']}")
        with tarfile.open(path, "r:gz") as archive:
            for row in rows:
                raw = archive.extractfile(row["path"]).read()
                require(p["name"] == row["crate"] and p["revision"] == row["revision"]
                        and p["lock_revision"] == row["lock_revision"]
                        and p["lock_sha256"] == row["lock_sha256"]
                        and row["byte_span"] == [0, len(raw)]
                        and raw == row.pop("text").encode("utf8")
                        and sha(raw) == row["sha256"], "candidate provenance mismatch")
                yield row, raw


def review(root, tokenizer):
    codec = Tokenizer.load(tokenizer)
    native = encoder(codec)
    totals, buckets, families = Counter(), defaultdict(Counter), defaultdict(Counter)
    selected = defaultdict(list)
    with (root / "tokens.jsonl").open("x") as out:
        for row, ids in encoded(native, verified(root)):
            # Mirror day.bank.spans without importing its Parquet dependencies.
            full, tail = divmod(len(ids), 1020)
            kept = full * 1020 + (tail if tail >= 192 else 0)
            chunks = full + int(tail >= 192)
            metrics = dict(files=1, raw_tokens=len(ids), retained_source_tokens=kept,
                           rows=chunks, short_tail=len(ids) - kept,
                           unused_source_slots=1020 * chunks - kept)
            for counter in (totals, buckets[row["bucket"]], families[row["family"]]):
                counter.update(metrics)
            if len(selected[row["bucket"]]) < 5:
                require(codec.encode(codec.decode(ids)) == ids, "native tokenizer mismatch")
                selected[row["bucket"]].append(row["path"])
            print(json.dumps(dict(sha256=row["sha256"], **metrics)), file=out)
    report = dict(tokenizer_sha256=digest(tokenizer), candidates_sha256=digest(root / "train.jsonl"),
                  totals=totals, by_bucket=buckets, by_family=families, reference_checks=selected)
    (root / "review.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    print(totals, dict(buckets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    review(args.root, args.tokenizer)
