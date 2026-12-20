"""Filter identified negative examples and audit each emitted span against its source."""
import argparse
from array import array
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..apollo.bank import CHUNK, MIN_SPAN, normalized
from ..apollo.freeze import metadata
from ..contracts import digest, Tokenizer, require
from ..corpus.sources import sha
from .scan import PINS


def fixture(path):
    return bool(re.search(r"(?i)(?:^|[/_.-])(?:compile[-_]fail\w*|fixtures?|testbins|"
                          r"compile[-_]errors|should[-_]fail)(?=[/_.-]|$)", path))


def audit_span(raw, row, codec):
    record = array("H", raw)
    require(len(record) == CHUNK+2, "short binary record")
    size, final = record[:2]
    require(size == row["length"] and MIN_SPAN <= size <= CHUNK and row["offset"] % CHUNK == 0,
            "invalid span")
    require(final == int(row["offset"]+size == row["target_tokens"]) and not any(record[size+2:]),
            "bad termination or padding")
    text = codec.decode(record[2:size+2])
    require(sha(normalized(text)) == row["span_key"], "bad span key")
    return text


def review(root, store):
    draft = root/"draft"
    require(not (root/"bank").exists(), "use a fresh destination")
    cfg = json.loads((draft/"bank.json").read_bytes())
    for file, key in [("rust.bin", "bank"), ("spans.jsonl", "spans"), ("report.json", "report")]:
        require(digest(draft/file) == cfg[key], "draft changed")
    before = store/"oxide-v2/screened/apollo-oxide"
    require(digest(before/"bank.json") == cfg["inputs"]["wave_parent"] and
            digest(PINS) == cfg["inputs"]["wave_pins"], "wrong pins")
    seen = {r["span_key"] for r in metadata(before/"spans.jsonl")}
    codec = Tokenizer.load(store/"runs/rust-day/tokenizer.json")
    report = json.loads((draft/"report.json").read_bytes())
    by_family = {d["family"]: repo for repo, d in report.items()}
    counts = defaultdict(Counter)
    files = defaultdict(set)
    with TemporaryDirectory(dir=root) as tmp:
        tmp = Path(tmp)
        current = None
        with (draft/"rust.bin").open("rb") as src, (tmp/"rust.bin").open("xb") as out, \
                (tmp/"spans.jsonl").open("x") as meta:
            for row in metadata(draft/"spans.jsonl"):
                binary = src.read(2*(CHUNK+2))
                repo = by_family[row["family"]]
                if repo != current:
                    current = repo
                    path = root/"scan"/(repo.split("/")[1]+".jsonl")
                    require(digest(path) == report[repo]["candidates_sha256"], "candidate hash")
                    docs = {d["path"]: d["text"].encode() for d in metadata(path)}
                if fixture(row["path"]):
                    counts[repo]["removed_fixture_spans"] += 1
                    continue
                text = audit_span(binary, row, codec)
                source = docs[row["path"]]
                require(text in source and sha(source) == row["sha256"], "span missing from source")
                require(row["span_key"] not in seen, "repeated span")
                seen.add(row["span_key"])
                out.write(binary)
                print(json.dumps(row, separators=(",", ":")), file=meta)
                counts[repo].update(spans=1, tokens=row["length"])
                files[repo].add(row["path"])
            require(not src.read(1), "trailing data")
        for repo, rec in report.items():
            rec["draft"] = rec.pop("bank")
            rec["bank"] = dict(counts[repo], files=len(files[repo]))
            require(counts[repo]["spans"]+counts[repo]["removed_fixture_spans"] ==
                    rec["draft"].get("spans", 0), "incomplete provenance")
        total = sum(counts.values(), Counter())
        (tmp/"report.json").write_text(json.dumps(report, indent=2)+"\n")
        cfg.update(rows={"deps": total["spans"]}, tokens={"deps": total["tokens"]},
                   tokens_in_nonmatching_files={"deps": total["tokens"]},
                   files=sum(map(len, files.values())), bank=digest(tmp/"rust.bin"),
                   spans=digest(tmp/"spans.jsonl"), report=digest(tmp/"report.json"))
        (tmp/"bank.json").write_text(json.dumps(cfg, indent=2)+"\n")
        tmp.rename(root/"bank")
    print("Reviewed", cfg["files"], "files", dict(total))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("store", type=Path)
    review(**vars(parser.parse_args()))
