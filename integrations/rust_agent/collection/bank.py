"""Build a local-only additive bank for the Apollo + Oxide tokenizer and split."""
import argparse
from array import array
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from ..apollo.bank import chunks, normalized, CHUNK
from ..apollo.deps import Novelty
from ..apollo.freeze import metadata, policy
from ..contracts import SPECIAL, Tokenizer, digest, require
from ..corpus.sources import sha
from ..day.codec import encoder, encoded
from .scan import PINS, select_license


def windows(ids, length=48):
    buf = array("H", ids).tobytes()
    for i in range(0, len(buf)-2*length+1, 2):
        yield buf[i:i+2*length]


def exclude(doc, raw, held, names, dev_hashes, answers):
    if doc["family"] in held or doc["declared_family"] in held or doc["crate"] in names:
        return "held_family"
    clean = normalized(raw)
    if doc["sha256"] in dev_hashes or any(a in clean for a in answers):
        return "dev_overlap"
    return None


def seed(store, held, inputs):
    index, names = Novelty(), set()
    sources = {
        "prior": "runs/scaling-v1/corpus/provenance.jsonl",
        "rust": "runs/rust-day/rust.jsonl",
        "source": "apollo-source/source/train.jsonl",
        "review": "apollo-source/review/supplement.jsonl",
        "deps": "apollo-deps/deps/train.jsonl",
        "oxide": "oxide-v2/screened/train.jsonl",
    }
    for key, rel in sources.items():
        path = store/rel
        actual = digest(path)
        require(actual == inputs.get(key, actual), "parent input changed: "+rel)
        inputs[key] = actual
        for doc in metadata(path):
            if doc.get("split") in ("dev", "test", "validation"):
                held.add(doc["family"])
                if "crate" in doc:
                    names.add(doc["crate"])
            if "text" in doc:
                index.check(doc["text"].encode(), seed=True)
    return index, names


def build(root, store):
    require(sys.byteorder == "little" and array("H").itemsize == 2, "need little-endian u16")
    require(not (root/"draft").exists(), "choose a new bank destination")
    parent = store/"oxide-v2/screened/apollo-oxide"
    day = store/"runs/rust-day"
    split = store/"rust-data/split-v2"
    dev = store/"rust-data/eval/dev.jsonl"
    frozen = policy(day, split)
    held = set(frozen["held"])
    before = json.loads((parent/"bank.json").read_text())
    inputs = dict(before["inputs"])
    require(digest(parent/"spans.jsonl") == before["spans"] and
            digest(parent/"rust.bin") == before["bank"] and
            digest(dev) == inputs["dev"] and digest(split/"policy.json") == inputs["policy"],
            "parent bank or policy changed")
    scan = root/"scan"
    inputs.update(wave_parent=digest(parent/"bank.json"), wave_scan=digest(scan/"report.json"),
                  wave_pins=digest(PINS), tokenizer=digest(day/"tokenizer.json"))
    pins = json.loads(PINS.read_text())
    report = json.loads((scan/"report.json").read_text())
    require(set(pins) == set(report), "incomplete collection")
    seen = {r["span_key"] for r in metadata(parent/"spans.jsonl")}
    dev_hashes = {r["sha256"] for r in metadata(dev)}
    answers = {normalized(r["answer"].encode()) for r in metadata(dev)}
    require(answers and b"" not in answers, "bad dev targets")
    validation = set()
    for r in metadata(split/"validation.jsonl"):
        validation.update(windows([t for t in r["tokens"] if t != SPECIAL["pad"]]))
    index, names = seed(store, held, inputs)
    print("Seeded", len(index.files), "source files and", len(seen), "spans", flush=True)
    codec = Tokenizer.load(day/"tokenizer.json")
    native = encoder(codec)
    totals = Counter()
    with TemporaryDirectory(dir=root) as tmp:
        tmp = Path(tmp)
        with (tmp/"rust.bin").open("xb") as binary, (tmp/"spans.jsonl").open("x") as meta:
            for repo, pin in pins.items():
                rec = report[repo]
                path = scan/(repo.split("/")[1]+".jsonl")
                require(pin == rec["pin"] and digest(path) == rec["candidates_sha256"],
                        "changed candidate stream")
                counts = Counter()
                skipped = Counter()

                def candidates():
                    for doc in metadata(path):
                        raw = doc.pop("text").encode()
                        require(doc["revision"] == pin["revision"] and doc["archive_sha256"] == pin["sha256"]
                                and doc["family"] == "github.com/"+repo.lower()
                                and doc["split"] == "train" and doc["permitted_use"] == "local-training"
                                and doc["license"] == select_license(doc["declared_license"], {doc["license"]}, True)
                                and sha(raw) == doc["sha256"], "bad provenance")
                        problem = exclude(doc, raw, held, names, dev_hashes, answers) or index.check(raw)
                        if problem:
                            skipped[problem] += 1
                            continue
                        doc["duplicate_group"] = sha(normalized(raw))
                        yield doc, raw

                for doc, ids in encoded(native, candidates(), batch_size=20):
                    if not validation.isdisjoint(windows(ids)):
                        skipped["validation_overlap"] += 1
                        continue
                    require(sha(codec.decode(ids)) == doc["sha256"], "tokenizer roundtrip")
                    doc.update(input_tokens=0, target_tokens=len(ids))
                    added = 0
                    for offset, span, end in chunks(ids):
                        key = sha(normalized(codec.decode(span)))
                        if key in seen:
                            skipped["repeated_span"] += 1
                            continue
                        seen.add(key)
                        binary.write(array("H", [len(span), int(end)] + span + [0]*(CHUNK-len(span))))
                        row = dict(doc, offset=offset, length=len(span), span_key=key)
                        print(json.dumps(row, separators=(",", ":")), file=meta)
                        counts["tokens"] += len(span)
                        added += 1
                    if added:
                        counts["files"] += 1
                        counts["spans"] += added
                    else:
                        skipped["no_spans"] += 1
                totals.update(counts)
                rec.update(bank=counts, bank_exclusions=skipped)
                print(repo, dict(counts), dict(skipped), flush=True)
        require(totals["spans"] > 0, "no eligible sources")
        (tmp/"report.json").write_text(json.dumps(report, indent=2)+"\n")
        stats = dict(inputs=inputs, rows={"deps": totals["spans"]}, tokens={"deps": totals["tokens"]},
                     tokens_in_nonmatching_files={"deps": totals["tokens"]}, files=totals["files"],
                     permitted_use="local-training", bank=digest(tmp/"rust.bin"),
                     spans=digest(tmp/"spans.jsonl"), report=digest(tmp/"report.json"))
        (tmp/"bank.json").write_text(json.dumps(stats, indent=2)+"\n")
        tmp.rename(root/"draft")
    print("Ready", root/"draft", dict(totals))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("store", type=Path)
    build(**vars(cli.parse_args()))
