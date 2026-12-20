"""Prepare separately selectable language-model rows from the approved prose bank."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from ..contracts import ROUTER_SPLIT, SPECIAL, Tokenizer, digest, require, validate_row


def segments(text, codec, limit):
    ids = codec.encode(text.encode())
    if len(ids) <= limit:
        yield ids
        return
    current = ""
    for paragraph in text.split("\n\n"):
        candidate = current + "\n\n" + paragraph if current else paragraph
        if len(codec.encode(candidate.encode())) > limit:
            require(current and current.count("```") % 2 == 0, "review long paragraph")
            yield codec.encode(current.encode())
            current = paragraph
        else:
            current = candidate
    require(current and len(codec.encode(current.encode())) <= limit, "review last paragraph")
    yield codec.encode(current.encode())


def pack(bank, tokenizer, dest):
    manifest = bank / "manifest.json"
    meta = json.loads(manifest.read_text())
    source = bank / "train.jsonl"
    require(meta["permitted_use"] == "local-training" and
            digest(source) == meta["files"][source.name], "unverified bank")
    require(not dest.exists(), "use fresh destination")
    codec = Tokenizer.load(tokenizer)
    sequence = 512
    counts, seen = Counter(), set()
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        shard = root / "train.jsonl"
        provenance = root / "provenance.jsonl"
        rows = 0
        with source.open() as stream, shard.open("x") as out, provenance.open("x") as refs:
            for sample in map(json.loads, stream):
                name = sample["source"]
                origin = meta["sources"][name]
                require(sample["permitted_use"] == "local-training" and sample["split"] == "train"
                        and sample["kind"] == "reference_prose" and sample["id"] not in seen
                        and sample["license"] == origin["license"], "bad reference")
                seen.add(sample["id"])
                for i, ids in enumerate(segments(sample["text"], codec, sequence - 1)):
                    key = f"{sample['id']}-{i}"
                    pad = sequence - len(ids) - 1
                    row = dict(version=1, id=key, starts=[0],
                               tokens=[SPECIAL["bos"], *ids, SPECIAL["eos"]] + [SPECIAL["pad"]] * pad,
                               loss_mask=[1] * (len(ids) + 1) + [0] * pad)
                    counts[name] += validate_row(row, sequence, codec.vocab_size)
                    rows += 1
                    print(json.dumps(row, separators=(",", ":")), file=out)
                    fields = {k: sample[k] for k in ("source", "author", "license", "url")}
                    print(json.dumps(dict(id=key, original=sample["id"], **fields)), file=refs)
        require(len(seen) == meta["rows"] > 0, "missing reference")
        shutil.copyfile(tokenizer, root / "tokenizer.json")
        shutil.copyfile(manifest, root / "source-manifest.json")
        shutil.copytree(bank / "notices", root / "notices")
        for origin in meta["sources"].values():
            require(digest(root / origin["notice"]) == origin["notice_sha256"], "changed notice")
        info = dict(version=1, sequence=sequence, vocab_size=codec.vocab_size,
                    tokenizer_sha256=digest(tokenizer), split_sha256=digest(ROUTER_SPLIT),
                    provenance_sha256=digest(provenance), source_manifest_sha256=digest(manifest),
                    shards=[dict(file=shard.name, split="train", rows=rows, targets=counts,
                                 sha256=digest(shard), valid_tokens=sum(counts.values()))])
        (root / "dataset.json").write_text(json.dumps(info, indent=2) + "\n")
        root.rename(dest)
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("bank", "tokenizer", "dest"):
        cli.add_argument(arg, type=Path)
    print(json.dumps(pack(**vars(cli.parse_args())), indent=2))
