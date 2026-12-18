"""Build a reusable local bank of single-document, unpadded token spans."""
import argparse
from array import array
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time

from ..contracts import Tokenizer, digest, require
from .codec import encoded, encoder, fit
from .sources import SOURCE_NAMES, documents

CHUNK = 1020
MIN_LENGTH = 192
SAMPLE = {"english": 6_000_000, "school": 4_000_000, "papers": 2_000_000, "rust": 6_000_000}


def sample(root):
    for name, budget in SAMPLE.items():
        for info, raw in documents(root, name):
            if info["split"] == "train":
                yield raw[:budget]
                budget -= len(raw)
                if budget <= 0:
                    break


def spans(ids):
    # Leave room for BOS, three FIM markers and EOS in a 1025-token row.
    for i in range(0, len(ids), CHUNK):
        span = ids[i:i+CHUNK]
        if len(span) >= MIN_LENGTH:
            yield span, int(i+len(span) == len(ids))


def build(root, source, codec, native):
    out = root/"bank"
    out.mkdir(exist_ok=True)
    manifest = out/(source+".json")
    path = root/(source+(".jsonl" if source == "rust" else ".parquet"))
    inputs = dict(source=digest(path), tokenizer=digest(root/"tokenizer.json"))
    if manifest.exists():
        require(json.loads(manifest.read_bytes())["inputs"] == inputs, "stale bank")
        return
    counts = {split:Counter() for split in ("train", "validation")}
    start = time.monotonic()
    report = 0
    with ExitStack() as stack:
        def stream(suffix):
            return stack.enter_context((out/(source+suffix)).open("wb"))
        provenance = stream(".jsonl")
        files = {k:stream("-"+k+".bin") for k in counts}
        for info, ids in encoded(native, documents(root, source)):
            split = info["split"]
            stats = counts[split]
            if stats["docs"] < 3:
                require(codec.encode(codec.decode(ids)) == ids, "native BPE mismatch")
            first = stats["rows"]
            for span, complete in spans(ids):
                files[split].write(array("H", [len(span), complete]+span+[0]*(CHUNK-len(span))))
                stats["rows"] += 1
                stats["tokens"] += len(span)
            if stats["rows"] > first:
                stats["docs"] += 1
                stats[info.get("grade", info.get("source", source))] += 1
                info.update(first=first, rows=stats["rows"]-first)
                provenance.write((json.dumps(info, separators=(",",":"))+"\n").encode())
            if counts["train"]["rows"] >= report + 25000:
                report = counts["train"]["rows"]
                print(source, report, "train rows", round(time.monotonic()-start,1), "s", flush=True)
            if source == "english" and counts["train"]["rows"] >= 425000:
                break
    require(counts["validation"]["rows"] >= 64, "insufficient validation data")
    metadata = dict(inputs=inputs, counts=counts, seconds=time.monotonic()-start)
    manifest.write_text(json.dumps(metadata, indent=2))
    print(source, metadata, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    require(sys.byteorder == "little" and array("H").itemsize == 2, "expected LE16")
    path = args.root/"tokenizer.json"
    if not path.exists():
        fit(sample(args.root)).save(path)
    codec = Tokenizer.load(path)
    native = encoder(codec)
    print("Tokenizer", digest(path), flush=True)
    for source in SOURCE_NAMES:
        build(args.root, source, codec, native)
