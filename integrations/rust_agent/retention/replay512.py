"""Interleave full training-only text crops into an already packed long-task bank."""
import argparse
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from ..contracts import digest, require
from ..day.dataset import GROUPS, cycle, finish, probes, row, shard
from .mix import DOMAINS
from .pack import BATCH, SEQUENCE


def allocation(targets, percent):
    """Preserve every supervised row; round replay positions up to complete batches."""
    require(0 < percent <= 50 and targets > 0, "invalid replay request")
    count = round(targets*percent/(100-percent))
    capacity = (SEQUENCE-1)*BATCH
    extra = ((count+capacity-1)//capacity)*BATCH
    require(extra > 0 and count >= extra, "too few targets")
    return [count//extra + int(i<count%extra) for i in range(extra)]


def interleave(day, tasks, lengths):
    rng = Random(6242)
    banks = {k:cycle(day,k,"train",rng) for k in set(DOMAINS)}
    total = len(tasks)+len(lengths)
    used = 0
    for i in range(total):
        if (i+1)*len(lengths)//total == used:
            yield "functions",tasks[i-used]
            continue
        domain = DOMAINS[used%len(DOMAINS)]
        size = lengths[used]
        span = next(ids for ids, _ in banks[domain] if len(ids)>=size)
        offset = rng.randrange(len(span)-size+1)
        yield domain,row(f"replay-{domain}-{used}",span[offset:offset+size],
                         False,False,rng,SEQUENCE)
        used += 1
    require(used==len(lengths), "incomplete replay")


def prepare(day, source, output, percent):
    require(not output.exists(), "choose a new output")
    ds = json.loads((source/"dataset.json").read_bytes())
    require(ds["sequence"]==SEQUENCE and ds["rows_per_update"]==BATCH and
            ds["tokenizer_sha256"]==digest(day/"tokenizer.json"), "incompatible packing")
    for key in set(DOMAINS):
        info = json.loads((day/"bank"/(key+".json")).read_bytes())
        require(info["inputs"]["tokenizer"]==ds["tokenizer_sha256"],"bank mismatch")
    split = {}
    for s in ds["shards"]:
        path = source/s["file"]
        require(digest(path)==s["sha256"], "changed packed inputs")
        split[s["split"]] = list(map(json.loads,path.read_bytes().splitlines()))
    dev = split["validation"]
    tasks = split["train"]
    total = sum(sum(t["loss_mask"]) for t in tasks)
    lengths = allocation(total,percent)

    def validation():
        for task in dev:
            yield "dev",task
        yield from probes(day,SEQUENCE,len(dev))

    output.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        tmp = Path(folder)
        held = shard(tmp,"validation","validation",validation(),SEQUENCE)
        train = shard(tmp,"train","train",interleave(day,tasks,lengths),SEQUENCE)
        require(train["rows"]%BATCH==0 and train["valid_tokens"]==total+sum(lengths),
                "incomplete batch or changed target count")
        finish(day,tmp,[held,train],SEQUENCE,groups=["dev",*GROUPS],group_rows=len(dev),
               rows_per_update=BATCH,steps=train["rows"]//BATCH,max_new_tokens=ds["max_new_tokens"],
               original=digest(source/"dataset.json"),seed=6242,
               replay_percent=100*sum(lengths)/train["valid_tokens"])
        tmp.rename(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("day",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--percent",type=int,required=True)
    args=p.parse_args()
    prepare(**vars(args))
