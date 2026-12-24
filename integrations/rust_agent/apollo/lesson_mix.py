"""Replace a subset of school replay in an Apollo pack, preserving all Rust rows."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import TemporaryDirectory

from ..contracts import SPECIAL, Tokenizer, digest, require, validate_row
from ..corpus.sources import sha
from .bank import normalized
from .freeze import metadata
from .lessons import BOOKS


def placement(n, total):
    require(0 < n <= total, "not enough school slots")
    return {(2*i+1)*total//(2*n) for i in range(n)}


def validate_lessons(folder, info, cfg, codec, dev):
    require(info["lessons"] == digest(folder/"lessons.jsonl") and
            info["dev"] == cfg["inputs"]["dev"] == digest(dev) and
            info["tokenizer"] == cfg["tokenizer_sha256"], "stale lessons")
    excluded = [normalized(t["answer"].encode()) for t in metadata(dev)]
    examples = list(metadata(folder/"lessons.jsonl"))
    counts = Counter()
    seen = set()
    for item in examples:
        rec = item["record"]
        k = item["book"]
        valid = validate_row(rec, cfg["sequence"], codec.vocab_size)
        tokens = rec["tokens"]
        require(k in BOOKS and rec["id"].startswith("lesson-"+k+"-")
                and rec["id"] not in seen and tokens[valid] == SPECIAL["eos"]
                and rec["loss_mask"] == [1]*valid + [0]*(cfg["sequence"]-valid),
                "invalid lesson identity or mask")
        seen.add(rec["id"])
        raw = codec.decode(tokens[1:valid])
        clean = normalized(raw)
        require(sha(raw) == item["sha256"] and all(x not in clean for x in excluded),
                "changed content or dev overlap")
        counts[k] += valid
    require(all(counts[k] == info["stats"][k]["targets"] > 0 for k in BOOKS),
            "incomplete lesson bank")
    Random(20261218).shuffle(examples)
    return examples


def prepare(source, lessons, dev, out):
    require(not out.exists(), "choose a fresh output directory")
    cfg = json.loads((source/"dataset.json").read_bytes())
    info = json.loads((lessons/"manifest.json").read_bytes())
    require(cfg["recipe"] in ("apollo-v2", "apollo-v3", "screened-workday-control")
            and cfg["sequence"] == 1024 and cfg["tokenizer_sha256"] == digest(source/"tokenizer.json")
            and cfg["provenance_sha256"] == digest(source/"provenance.jsonl"),
            "incompatible parent")
    for shard in cfg["shards"]:
        require(digest(source/shard["file"]) == shard["sha256"], "parent data changed")
    codec = Tokenizer.load(source/"tokenizer.json")
    examples = validate_lessons(lessons, info, cfg, codec, dev)
    exposure = cfg["exposure"]
    total = exposure["rows"]["school"]
    slots = placement(len(examples), total)
    train, = [s for s in cfg["shards"] if s["split"] == "train"]
    require(train["file"] == "train.jsonl", "unexpected shard layout")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)
        for name in ("validation.jsonl", "provenance.jsonl", "tokenizer.json"):
            copyfile(source/name, folder/name)
        for name in ("lists-MIT.txt", "rust-COPYRIGHT.html", "MIT.txt", "Apache-2.0.txt"):
            copyfile(lessons/name, folder/name)
        copyfile(lessons/"manifest.json", folder/"lessons.json")
        school = used = 0
        with (source/"train.jsonl").open("rb") as rows, (folder/"train.jsonl").open("xb") as f, \
                (folder/"lesson-index.jsonl").open("x") as index:
            for pos, line in enumerate(rows):
                old = json.loads(line)
                if old["id"].startswith(f"{pos}-school-"):
                    if school in slots:
                        removed = sum(old["loss_mask"])
                        item = examples[used]
                        rec = item["record"]
                        valid = sum(rec["loss_mask"])
                        key = "lesson-"+item["book"]
                        print(json.dumps(dict(pos=pos, id=rec["id"], replaced=old["id"],
                                              chapter=item["chapter"], sha256=item["sha256"])), file=index)
                        for unit, count, previous in (("rows", 1, 1), ("targets", valid, removed),
                                                      ("source_tokens", valid-1, old["tokens"].index(SPECIAL["eos"])-1)):
                            exposure[unit]["school"] -= previous
                            exposure[unit][key] = exposure[unit].get(key, 0)+count
                        train["targets"]["school"] -= removed
                        train["targets"][key] = train["targets"].get(key, 0)+valid
                        train["valid_tokens"] += valid-removed
                        line = (json.dumps(rec, separators=(",",":"))+"\n").encode()
                        used += 1
                    school += 1
                f.write(line)
        require(used == len(examples) and school == total and pos+1 == train["rows"]
                and sum(exposure["targets"].values()) == sum(train["targets"].values()) == train["valid_tokens"],
                "lesson placement mismatch")
        train["sha256"] = digest(folder/"train.jsonl")
        cfg.update(recipe=cfg["recipe"]+"-lessons", parent_sha256=digest(source/"dataset.json"),
                   lessons_sha256=digest(folder/"lessons.json"),
                   lesson_index_sha256=digest(folder/"lesson-index.jsonl"))
        (folder/"dataset.json").write_text(json.dumps(cfg, indent=2)+"\n")
        folder.rename(out)
    print(out, used, "lesson rows,", train["valid_tokens"], "total targets")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "lessons", "dev", "out"):
        p.add_argument(name, type=Path)
    prepare(**vars(p.parse_args()))
