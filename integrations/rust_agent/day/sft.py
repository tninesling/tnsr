"""Matched 2x2 comparison. Change initialization and the final 24k exercises."""
import argparse
from itertools import islice
from pathlib import Path
from random import Random

from ..contracts import SPECIAL, Tokenizer, digest, require
from ..evaluation.harness import render
from ..night.build import read_tasks
from . import trees
from .bank import spans
from .codec import encoded, encoder
from .dataset import finish, row, shard
from .sources import SOURCE_NAMES, documents

SUFFIX = " Return just the missing expression."
GROUPS = ("dev", "wide", "tree_dev", *SOURCE_NAMES)
SEQUENCE = 128
N = 64
EPOCHS = 3
BATCH = 16


def answer(codec, task, strip):
    if strip:
        task = dict(task, prompt=task["prompt"].removesuffix(SUFFIX))
    head = render(task, codec)["prompt_ids"]
    ids = codec.encode(task["answer"].encode())
    pad = SEQUENCE-len(head)-len(ids)
    require(pad >= 0 and len(ids) < 64, f'overlength gold {task["id"]}')
    return dict(version=1, starts=[0], tokens=head+ids+[SPECIAL["eos"]]+[SPECIAL["pad"]]*pad,
                loss_mask=[0]*(len(head)-1)+[1]*(len(ids)+1)+[0]*pad)


def validation(root, codec):
    for name in GROUPS[:3]:
        tasks = (trees.read if name=="tree_dev" else read_tasks)(root, name)
        require(len(tasks) >= N, "insufficient validation tasks")
        for task in tasks[:N]:
            yield name, dict(answer(codec, task, False), id=task["id"])
    native = encoder(codec)
    for name in SOURCE_NAMES:
        def held():
            for info, raw in documents(root, name):
                if info["split"]=="validation":
                    yield info, raw[:50000]
        # Take at most four short spans per document for retention monitoring.
        def segments():
            for _, ids in encoded(native, held(), batch_size=4):
                for span, _ in islice(spans(ids), 4):
                    yield span[:SEQUENCE-2]
        count = 0
        for i, span in enumerate(islice(segments(), N)):
            count += 1
            yield name, row(f"retention-{name}-{i}", span, False, False, None, SEQUENCE)
        require(count == N, f"too few {name} probes")


def training(root, codec, diverse):
    common = read_tasks(root, "train") + read_tasks(root, "extra")
    more = trees.read(root, "siblings")
    if not diverse:
        # Keep the number of composition examples fixed by repeating familiar trees.
        composition = [t for t in common if t["kind"]=="composition"]
        extra = []
        repeat = Random(42)
        while len(extra) < len(more):
            repeat.shuffle(composition)
            extra.extend(composition)
        more = extra[:len(more)]
    tasks = common+more
    rng = Random(187)
    order = list(range(len(tasks)))
    cache = {}
    for epoch in range(EPOCHS):
        rng.shuffle(order)
        for i, index in enumerate(order):
            task = tasks[index]
            strip = rng.random() < .5
            key = task["id"], strip
            if key not in cache:
                cache[key] = answer(codec, task, strip)
            yield task["kind"], dict(cache[key], id=f'{epoch}-{i}-{task["id"]}')


def prepare(root):
    codec = Tokenizer.load(root/"tokenizer.json")
    probes = list(validation(root, codec))
    for mode in ("diverse","repeat"):
        out = root/("sft-"+mode)
        out.mkdir()
        shards = [shard(out, "validation", "validation", probes, SEQUENCE),
                  shard(out, "train", "train", training(root, codec, mode=="diverse"), SEQUENCE)]
        inputs = {k:digest(root/(k+".json")) for k in ("verified","extended","trees")}
        finish(root, out, shards, SEQUENCE, groups=GROUPS, group_rows=N, rows_per_update=BATCH,
               order_seed=187, mode=mode, epochs=EPOCHS, sources=inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
