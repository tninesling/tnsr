"""Add the exact hand-reviewed parser/compiler files without relaxing bulk filters."""
import argparse
from array import array
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from ..contracts import Tokenizer, digest, require
from ..corpus.sources import sha
from ..day.bank import CHUNK
from .bank import chunks, normalized
from .freeze import RETIRED, metadata
from .source import PINS, bucket
from .source_review import REVIEWED, reviewed


def expand(day, base, review, dev, out):
    require(not out.exists(), "choose a new destination")
    info = json.loads((base/"bank.json").read_bytes())
    audit = json.loads((review/"audit.json").read_bytes())
    file = review/"supplement.jsonl"
    require(info["inputs"]["dev"] == digest(dev) and
            audit["supplement_sha256"] == digest(file) and
            info["bank"] == digest(base/"rust.bin") and
            info["spans"] == digest(base/"spans.jsonl"), "input digest mismatch")
    codec = Tokenizer.load(day/"tokenizer.json")
    answers = [normalized(t["answer"].encode()) for t in metadata(dev)]
    original = {t["sha256"] for t in metadata(day/"bank/rust.jsonl") if t["split"] == "train"}
    keys = {t["span_key"] for t in metadata(base/"spans.jsonl")}
    additions = list(metadata(file))
    require(len(additions) == len(REVIEWED) and {t["path"] for t in additions} == REVIEWED.keys(),
            "unexpected supplement")
    info["inputs"]["review"] = digest(file)
    info["inputs"]["parent_bank"] = digest(base/"bank.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        tmp = Path(folder)
        for name in ("rust.bin", "spans.jsonl"):
            copyfile(base/name, tmp/name)
        with (tmp/"rust.bin").open("ab") as data, (tmp/"spans.jsonl").open("a") as meta:
            for t in additions:
                raw = t.pop("text").encode()
                group = bucket("apollo-rs", t["path"])
                require(t["revision"] == PINS["apollo-rs"] and t["family"] == RETIRED
                        and t["bucket"] == group and t["split"] == "train" and t["license"]
                        and t["kind"] == "snapshot" and t["sha256"] == sha(raw)
                        and reviewed(t["path"], raw), "unreviewed snapshot")
                cleaned = normalized(raw)
                require(not any(a in cleaned for a in answers), "development answer overlap")
                t.update(origin="review", prior_file=t["sha256"] in original)
                ids = codec.encode(raw)
                require(len(ids) == t["target_tokens"], "unexpected tokenizer")
                for pos, span, end in chunks(ids):
                    key = sha(normalized(codec.decode(span)))
                    if key in keys:
                        continue
                    keys.add(key)
                    data.write(array("H", [len(span), int(end)] + span + [0]*(CHUNK-len(span))))
                    print(json.dumps(dict(t, offset=pos, length=len(span), span_key=key),
                                     separators=(",", ":")), file=meta)
                    info["rows"][group] += 1
                    info["tokens"][group] += len(span)
                    if not t["prior_file"]:
                        info["tokens_in_nonmatching_files"][group] += len(span)
        info.update(bank=digest(tmp/"rust.bin"), spans=digest(tmp/"spans.jsonl"))
        (tmp/"bank.json").write_text(json.dumps(info, indent=2)+"\n")
        tmp.rename(out)
    print(info["rows"], info["tokens"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("day", "base", "review", "dev", "out"):
        p.add_argument(name, type=Path)
    expand(**vars(p.parse_args()))
