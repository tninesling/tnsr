"""Create one continuous 32M pretraining schedule, with fixed domain probes."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from shutil import copyfile

import numpy as np

from ..contracts import MAX_VOCAB, ROUTER_SPLIT, SPECIAL, digest, require, validate_row
from .bank import CHUNK
from .sources import SOURCE_NAMES

STAGES = [
    ("english", 32000, (100, 0, 0, 0)),
    ("school", 20000, (25, 75, 0, 0)),
    ("specialize", 14000, (25, 25, 35, 15)),
    ("code", 30000, (15, 10, 5, 70)),
]
GROUPS = (*SOURCE_NAMES, "infill")
GROUP_ROWS = 64
SEQUENCE = 1024
BATCH = 8


def cycle(root, name, split, rng):
    path = root/"bank"/f"{name}-{split}.bin"
    data = np.memmap(path, dtype="<u2", mode="r").reshape((-1, CHUNK+2))
    order = list(range(len(data)))
    while True:
        rng.shuffle(order)
        for index in order:
            row = data[index]
            yield row[2:2+int(row[0])].tolist(), bool(row[1])


def row(key, tokens, complete, infill, rng, size=SEQUENCE):
    s = SPECIAL
    if infill:
        length = rng.randint(8, min(192, len(tokens)//2))
        start = rng.randint(1, len(tokens)-length-1)
        end = start + length
        head = [s["bos"], s["fim_prefix"], *tokens[:start], s["fim_suffix"],
                *tokens[end:], s["fim_middle"]]
        middle = tokens[start:end]
        seq = head + middle + [s["eos"]]
        mask = [0]*(len(head)-1) + [1]*(length+1)
    else:
        seq = [s["bos"], *tokens, s["eos"]]
        mask = [1]*len(tokens) + [int(complete)]
    pad = size+1-len(seq)
    require(pad >= 0, "overlength span")
    return dict(id=key, version=1, tokens=seq+[s["pad"]]*pad,
                loss_mask=mask+[0]*pad, starts=[0])


def shard(folder, name, split, examples, size):
    path = folder/(name+".jsonl")
    totals = Counter()
    rows = 0
    with path.open("x", buffering=2**20) as f:
        for group, example in examples:
            valid = sum(example["loss_mask"])
            if rows % 1000 == 0:
                validate_row(example, size, MAX_VOCAB)
            totals[group] += valid
            rows += 1
            f.write(json.dumps(example, separators=(",",":"))+"\n")
    result = dict(split=split, file=path.name, rows=rows, valid_tokens=sum(totals.values()),
                  targets=totals, sha256=digest(path))
    print(result, flush=True)
    return result


def finish(root, folder, shards, size, **metadata):
    codec = folder/"tokenizer.json"
    copyfile(root/"tokenizer.json", codec)
    manifest = dict(version=1, sequence=size, vocab_size=MAX_VOCAB, shards=shards,
                    split_sha256=digest(ROUTER_SPLIT), tokenizer_sha256=digest(codec), **metadata)
    (folder/"dataset.json").write_text(json.dumps(manifest, indent=2)+"\n")


def probes(root, size=SEQUENCE, n=GROUP_ROWS):
    rng = Random(5701)
    streams = {k:cycle(root, k, "validation", rng) for k in SOURCE_NAMES}
    for group in GROUPS:
        for i in range(n):
            ids, complete = next(streams["rust" if group=="infill" else group])
            if len(ids) > size-4:
                ids, complete = ids[:size-4], False
            yield group, row(f"val-{group}-{i}", ids, complete, group=="infill", rng, size)


def stage(rng, streams, name, steps, mix):
    order = [key for key, pct in zip(SOURCE_NAMES, mix, strict=True)
             for _ in range(steps*BATCH*pct//100)]
    require(len(order)==steps*BATCH, "incomplete stage")
    rng.shuffle(order)
    for i, key in enumerate(order):
        ids, complete = next(streams[key])
        infill = key=="rust" and rng.random() < .2
        yield "infill" if infill else key, row(f"{name}-{i}", ids, complete, infill, rng)


def prepare(root):
    rng = Random(4080)
    folder = root/"pretrain"
    folder.mkdir()
    streams = {k:cycle(root, k, "train", rng) for k in SOURCE_NAMES}
    shards = [shard(folder, "validation", "validation", probes(root), SEQUENCE)]
    for name, steps, mix in STAGES:
        shards.append(shard(folder, name, "train", stage(rng, streams, name, steps, mix), SEQUENCE))
    finish(root, folder, shards, SEQUENCE, stages=STAGES, groups=GROUPS, group_rows=GROUP_ROWS,
           rows_per_update=BATCH, seed=4080)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
