"""Build replay and matched scale packs for the local 4080 comparison."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

from ..contracts import SPECIAL, Tokenizer, digest, require, validate_row
from ..day.dataset import GROUPS, cycle, finish, probes, row, shard
from ..evaluation.harness import render
from ..retention.replay512 import allocation
from .overnight import check_pilot, read
from .prepare import verify_oracles
from .problems import tasks

TRAIN_PAIRS = 80
SIZE = 512
ALT = {
    "affine": "Multiply x by {a}, then add {b}.",
    "either": "Test if x is one of the two numbers {a} and {b}.",
    "interval": "Is x at least {a} but strictly less than {b}?",
    "clamp": "Constrain x between {a} and {b}, including both bounds.",
    "offset": "If x is greater than {a}, decrease it by {b}. Otherwise increase it by {b}.",
    "optional": "For Some, add {a} to the contained number. For None use {b}.",
    "count": "How many entries in xs lie between {a} and {b}, endpoints included?",
    "find": "Locate the first occurrence of either {a} or {b} in xs. Default to xs.len().",
    "outside": "Add all entries of xs outside the closed interval [{a}, {b}].",
    "runs": "Count contiguous groups in xs whose elements are at least {a} and at most {b}.",
    "markers": "Are the brackets in xs well nested? Use {a} for opening and {b} for closing. Skip all other values.",
    "neighbors": "How many times does the adjacent sequence [{a}, {b}] occur in xs?",
}


def variant(task, version):
    a, b = task["pair"]
    prompt = task["prompt"]
    if version % 2:
        prompt = ALT[task["family"]].format(a=a, b=b)+" Supply only the function body."
    name = ("solve", "calculate", "evaluate")[version//2]
    old = "xs" if task["level"] >= 3 else "x"
    new = (old, "items" if old == "xs" else "value", old)[version//2]
    def replace(text):
        return re.sub(r"\b"+old+r"\b", new, text)
    return dict(task, id=task["id"]+f"-v{version}", name=name, prompt=replace(prompt),
                prefix=replace(task["prefix"].replace("solve(", name+"(")),
                answer=replace(task["answer"]))


def encode(task, codec):
    prompt = render(task, codec)["prompt_ids"]
    answer = codec.encode(task["answer"].encode())+[SPECIAL["eos"]]
    require(len(answer) <= task["max_new_tokens"] <= SIZE-len(prompt), "overlength example")
    pad = SIZE+1-len(prompt)-len(answer)
    result = dict(version=1, id=task["id"], starts=[0],
                  tokens=prompt+answer+[SPECIAL["pad"]]*pad,
                  loss_mask=[0]*(len(prompt)-1)+[1]*len(answer)+[0]*pad)
    require(validate_row(result, SIZE, codec.vocab_size) == len(answer), "answer mask")
    return result


def replay(day, rng, lengths, size):
    domains = ("rust", "english", "papers", "school")
    banks = {k:cycle(day, k, "train", rng) for k in domains}
    for i, n in enumerate(lengths):
        k = domains[i % 4]
        span = next(x for x, _ in banks[k] if len(x) >= n)
        start = rng.randrange(len(span)-n+1)
        yield k, row(f"review-{i}-{k}", span[start:start+n], False, False, rng, size)


def curriculum(day, night, dest):
    check_pilot(night/"pilot", day/"tokenizer.json")
    codec = Tokenizer.load(day/"tokenizer.json")
    original = list(tasks("train"))
    supervised = original[:12*TRAIN_PAIRS]
    dev = list(tasks("dev"))
    reserved = original[len(supervised):]
    pairs = {tuple(t["pair"]) for t in supervised}
    require(len(pairs) == TRAIN_PAIRS and pairs.isdisjoint(
        tuple(t["pair"]) for t in reserved+dev), "split overlap")
    forbidden = {tuple(render(t, codec)["prompt_ids"]) for t in reserved+dev}
    # Three names, two wordings. Verify every distinct Rust program with its oracle.
    for v in (0, 2, 4):
        verify_oracles([variant(t, v) for t in supervised])
    examples = []
    seen = set()
    for v in range(6):
        for t in supervised:
            item = variant(t, v)
            key = tuple(render(item, codec)["prompt_ids"])
            require(key not in forbidden and key not in seen, "prompt overlap")
            seen.add(key)
            examples.append((item["family"], encode(item, codec)))
    targets = sum(sum(x["loss_mask"]) for _, x in examples)
    lengths = allocation(targets, 30)
    rng = Random(6451)
    examples.extend(replay(day, rng, lengths, SIZE))
    rng.shuffle(examples)
    def validation():
        for t in dev[:48]:
            yield "dev", encode(t, codec)
        yield from probes(day, SIZE, 48)
    valid = shard(dest, "validation", "validation", validation(), SIZE)
    train = shard(dest, "train", "train", examples, SIZE)
    require(train["rows"]%16 == 0 and train["valid_tokens"] == targets+sum(lengths), "bad pack")
    finish(day, dest, [valid, train], SIZE, steps=train["rows"]//16, rows_per_update=16,
           groups=["dev", *GROUPS], group_rows=48, supervised_pairs=TRAIN_PAIRS,
           rl_pairs=len(reserved)//12, supervised_targets=targets, replay_targets=sum(lengths),
           seed=6451, pilot_sha256=digest(night/"pilot/problems/verified.json"))


def scale(day, night, dest):
    source = night/"focused"
    config = read(source/"dataset.json")
    require(config["tokenizer_sha256"] == digest(day/"tokenizer.json")
            and config["permitted_use"] == "local-training", "pack mismatch")
    cfg = next(s for s in config["shards"] if s["split"] == "train")
    require(digest(source/"train.jsonl") == cfg["sha256"], "changed source")
    steps = 14000
    rng = Random(6144)
    # Keep every Apollo row. Replace a shuffled subset of dependency rows with
    # general reading. Use the same byte stream and schedule for both sizes.
    def source_rows():
        with (source/"train.jsonl").open("rb") as stream:
            for line in stream:
                item = json.loads(line)
                match = re.match(r"^\d+-(deps|compiler|parser|router|other_apollo)-", item["id"])
                if match:
                    yield match[1], item
    counts = Counter(k for k,_ in source_rows())
    n = steps*8
    chosen = (n*65)//100 - (sum(counts.values())-counts["deps"])
    require(0 < chosen < counts["deps"], "bad Rust quota")
    keep = set(rng.sample(range(counts["deps"]), chosen))
    def rust():
        index = 0
        for k, item in source_rows():
            if k == "deps":
                index += 1
                if index-1 not in keep:
                    continue
            yield k, item
    def mix():
        codes = iter(rust())
        domains = ("english","school","papers")
        banks = {k:cycle(day,k,"train",rng) for k in domains}
        order = ["code"]*(n*65//100)
        for k, pct in zip(domains, (15,10,10), strict=True):
            order.extend([k]*(n*pct//100))
        rng.shuffle(order)
        for i, name in enumerate(order):
            if name == "code":
                yield next(codes)
            else:
                span, end = next(banks[name])
                yield name, row(f"scale-{i}-{name}", span, end, False, rng)
        require(next(codes,None) is None, "unused code rows")
    held = next(s for s in config["shards"] if s["split"] == "validation")
    require(config["groups"] == list(GROUPS) and held["rows"] == 320
            and held["file"] == "validation.jsonl", "validation layout")
    copyfile(source/"validation.jsonl", dest/"validation.jsonl")
    require(held["sha256"] == digest(dest/"validation.jsonl"), "validation mismatch")
    train = shard(dest, "train", "train", mix(), 1024)
    require(train["rows"] == n, "wrong row count")
    finish(day, dest, [held, train], 1024, groups=GROUPS, steps=steps, rows_per_update=8,
           group_rows=64, permitted_use="local-training", seed=6144,
           source_sha256=digest(source/"dataset.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("night", type=Path)
    cli.add_argument("pack", choices=("curriculum","scale"))
    args = cli.parse_args()
    dest = args.night/"followup"/args.pack
    require(not dest.exists(), "output exists")
    with TemporaryDirectory(dir=dest.parent) as temp:
        (curriculum if args.pack=="curriculum" else scale)(
            args.night.parent/"runs/rust-day", args.night, Path(temp))
        Path(temp).rename(dest)
