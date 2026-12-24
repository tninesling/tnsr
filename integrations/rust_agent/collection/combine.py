"""Combine the reviewed source and registry banks with the frozen parent."""
import argparse
from array import array
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..apollo.bank import CHUNK, MIN_SPAN, normalized
from ..apollo.freeze import metadata
from ..apollo.sampling import plan
from ..contracts import digest, require, Tokenizer
from ..corpus.sources import sha
from .review import audit_span


def combine(store, out, parent_bank=None, increment=None):
    require(not out.exists(), "use a fresh destination")
    require((parent_bank is None) == (increment is None), "provide both parent and increment")
    if parent_bank is None:
        paths = [store/name/"bank" for name in (
            "night-2026-12-18", "scale-sources-1220", "scale-crates-1220")]
    else:
        paths = [parent_bank, increment]
    parent = paths[0]
    configs = [json.loads((p/"bank.json").read_bytes()) for p in paths]
    hashes = [digest(p/"bank.json") for p in paths]
    upstream = configs[-1]["inputs"]
    if parent_bank is None:
        require(configs[1]["inputs"]["wave_parent"] == hashes[0] == upstream[parent.parent.name]
                and hashes[1] == upstream[paths[1].parent.name], "incompatible parent banks")
        links = dict(parent_manifest=hashes[0], workspace_manifest=hashes[1], registry_manifest=hashes[2])
    else:
        require(upstream["registry_parent"] == hashes[0]
                and upstream["pins"] == digest(increment.parent/"pins.json")
                and configs[-1]["report"] == digest(increment/"report.json")
                and upstream["dev"] == configs[0]["inputs"]["dev"], "incompatible registry increment")
        links = dict(registry_parent=hashes[0], registry_increment=hashes[1])
    tokenizer = store/"runs/rust-day/tokenizer.json"
    codec = Tokenizer.load(tokenizer)
    policy = store/"rust-data/split-v2/policy.json"
    held = set(json.loads(policy.read_bytes())["held"])
    seen, files = set(), set()
    totals, counts, fresh = Counter(), Counter(), Counter()
    records = []
    with TemporaryDirectory(dir=out.parent) as tmp:
        tmp = Path(tmp)
        with (tmp/"rust.bin").open("xb") as data, (tmp/"spans.jsonl").open("x") as meta:
            for path, cfg in zip(paths, configs, strict=True):
                require(cfg["inputs"]["policy"] == digest(policy)
                        and cfg["inputs"].get("tokenizer", digest(tokenizer)) == digest(tokenizer)
                        and cfg["bank"] == digest(path/"rust.bin")
                        and cfg["spans"] == digest(path/"spans.jsonl")
                        and cfg["permitted_use"] == "local-training", "bank inputs changed")
                rows, tokens = Counter(), Counter()
                with (path/"rust.bin").open("rb") as inp:
                    for row in metadata(path/"spans.jsonl"):
                        key, family, bucket = row["span_key"], row["family"], row["bucket"]
                        require(key not in seen and family not in held and row["split"] == "train"
                                and row["permitted_use"] == "local-training", "duplicate or reserved source")
                        raw = inp.read(2*(CHUNK+2))
                        if "target_tokens" in row:
                            audit_span(raw, row, codec)
                        else:
                            # Legacy source manifests lack whole-file lengths. Their
                            # frozen binary digest binds the end bit for full chunks.
                            record = array("H", raw)
                            require(path == parent and len(record) == CHUNK+2, "unexpected legacy record")
                            size, final = record[:2]
                            require(MIN_SPAN <= size <= CHUNK and size == row["length"]
                                    and final in (0, 1) and (final or size == CHUNK)
                                    and row["offset"] % CHUNK == 0 and not any(record[size+2:])
                                    and sha(normalized(codec.decode(record[2:size+2]))) == key,
                                    "invalid legacy span")
                        seen.add(key)
                        files.add(row["sha256"])
                        rows[bucket] += 1
                        tokens[bucket] += row["length"]
                        if not row["prior_file"]:
                            fresh[bucket] += row["length"]
                        records.append(dict(family=family, bucket=bucket, length=row["length"],
                                            bank=path.parent.name))
                        data.write(raw)
                        print(json.dumps(row, separators=(",", ":")), file=meta)
                    require(not inp.read(1) and rows == cfg["rows"] and tokens == cfg["tokens"],
                            "bank counter or length mismatch")
                totals.update(tokens)
                counts.update(rows)
        selected = Counter()
        for kind, index, _, _ in plan(records):
            if kind == "causal":
                record = records[index]
                selected[record["bank"]] += record["length"]
        lesson_hits = Counter()
        for kind in ("rust", "prose"):
            for row in metadata(store/"scale-lessons-1220/screened"/(kind+".jsonl")):
                if (row["source_sha256"] in files or row["sha256"] in files
                        or sha(normalized(row["text"].encode())) in seen):
                    lesson_hits[kind] += 1
        info = dict(inputs=dict(configs[0]["inputs"], tokenizer=digest(tokenizer), **links), rows=counts, tokens=totals,
                    tokens_in_nonmatching_files=fresh, permitted_use="local-training",
                    bank=digest(tmp/"rust.bin"), spans=digest(tmp/"spans.jsonl"),
                    sampler_source_tokens=selected, lesson_overlap=lesson_hits)
        (tmp/"bank.json").write_text(json.dumps(info, indent=2)+"\n")
        tmp.rename(out)
    print("Source tokens", sum(totals.values()), "selected", dict(selected), "lesson overlaps", dict(lesson_hits))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--parent-bank", type=Path)
    parser.add_argument("--increment", type=Path)
    combine(**vars(parser.parse_args()))
