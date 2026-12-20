"""Pack a local training-only candidate alongside the unchanged supervised control."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import TemporaryDirectory

from ..apollo.eval_score import load_tasks
from ..contracts import Tokenizer, digest, require
from ..day.dataset import finish, shard
from ..evaluation.harness import render
from ..rl import contrast
from ..rl.curriculum import SIZE, TRAIN_PAIRS, encode, replay
from ..rl.problems import tasks


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def normalize(s):
    return "".join(s.split())


def as_task(row):
    for key in ("id", "prompt", "signature", "answer", "family"):
        require(isinstance(row[key], str) and row[key].strip(), f"missing {key}")
    require(row.get("split", "train") == "train", "non-training example")
    return dict(id=row["id"], prompt=row["prompt"], prefix=row["signature"].rstrip()+" {\n    ",
                suffix="\n}", answer=row["answer"], max_new_tokens=SIZE)


def reserved(follow, collection):
    # Exclude matching development and reward examples. Never open the final test.
    rows = [*load_tasks(follow/"scale", follow), *contrast.panel(), *tasks("dev"),
            *list(tasks("train"))[TRAIN_PAIRS*12:]]
    rows.extend(records(collection/"reward/train.jsonl"))
    return ({normalize(t["prompt"]) for t in rows}, {normalize(t["answer"]) for t in rows})


def process(row, codec, forbidden, seen, counts):
    if row.get("retired_family", False):
        counts["retired_family"] += 1
        return
    task = as_task(row)
    key = (normalize(task["prompt"]), normalize(task["prefix"]))
    if key[0] in forbidden[0] or normalize(task["answer"]) in forbidden[1]:
        counts["reserved_match"] += 1
        return
    if key in seen:
        counts["duplicate_input"] += 1
        return
    # Fit exactly, including EOS. Do not truncate a Rust implementation.
    task["max_new_tokens"] = SIZE-len(render(task, codec)["prompt_ids"])
    if len(codec.encode(task["answer"].encode())) + 1 > task["max_new_tokens"]:
        counts["length"] += 1
        return
    seen.add(key)
    return encode(task, codec)


def lengths(n_rows, targets, percent):
    # Fill a partial batch with replay only, keeping every admitted example.
    n = round(targets*percent/(100-percent))
    slots = (n+SIZE-2)//(SIZE-1)
    slots += -(n_rows+slots) % 16
    require(0 < slots <= n, "invalid replay budget")
    return [n//slots + int(i < n % slots) for i in range(slots)]


def prepare(store, collection, dest):
    require(not dest.exists(), "use a fresh output directory")
    day = store/"runs/rust-day"
    follow = store/"night-2026-12-18/followup"
    codec = Tokenizer.load(day/"tokenizer.json")
    cfg = read(follow/"curriculum/dataset.json")
    require(cfg["tokenizer_sha256"] == digest(day/"tokenizer.json"), "tokenizer mismatch")
    forbidden = reserved(follow, collection)
    sources = {}
    accepted, excluded = Counter(), Counter()
    seen, ids = set(), set()
    pairs = defaultdict(list)
    examples = []
    for name in ("exercises", "repairs", "apollo"):
        directory = collection/name
        report = read(directory/"report.json")
        files = [directory/"train.jsonl"]
        if name == "apollo":
            files.append(directory/"replacement.jsonl")
        for path in files:
            sha = digest(path)
            sources[str(path.relative_to(collection))] = sha
            field = "replacement_sha256" if path.name == "replacement.jsonl" else (
                "sha256" if name == "repairs" else "train_sha256")
            require(sha == report[field], f"source digest mismatch for {path.name}")
            for row in records(path):
                require(row["id"] not in ids, "duplicate source ID")
                ids.add(row["id"])
                parsed = process(row, codec, forbidden, seen, excluded)
                if row.get("pair_id"):
                    pairs[row["pair_id"]].append((row["signature"], row["answer"], parsed))
                elif parsed:
                    key = row["kind"] if name == "repairs" else name
                    examples.append((key, parsed))
                    accepted[key] += 1
    for pair in pairs.values():
        require(len(pair) == 2 and pair[0][0] == pair[1][0]
                and normalize(pair[0][1]) != normalize(pair[1][1]), "malformed pair")
        if any(not row for _,_,row in pair):
            excluded["unpaired"] += sum(row is not None for _,_,row in pair)
            continue
        examples.extend(("paired", row) for _,_,row in pair)
        accepted["paired"] += 2
    require(len(ids) == len(examples)+sum(excluded.values()), "lost rows")
    supervised = sum(sum(row["loss_mask"]) for _,row in examples)
    sizes = lengths(len(examples), supervised, 30)
    rng = Random(1219)
    examples.extend(replay(day, rng, sizes, SIZE))
    rng.shuffle(examples)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        held = next(s for s in cfg["shards"] if s["split"] == "validation")
        path = folder/held["file"]
        copyfile(follow/"curriculum"/held["file"], path)
        require(digest(path) == held["sha256"], "changed validation data")
        train = shard(folder, "train", "train", examples, SIZE)
        require(train["valid_tokens"] == supervised+sum(sizes) and not train["rows"]%16,
                "unexpected pack size")
        finish(day, folder, [held,train], SIZE, steps=train["rows"]//16, rows_per_update=16,
               groups=cfg["groups"], group_rows=cfg["group_rows"], seed=1219,
               supervised_targets=supervised, replay_targets=sum(sizes), accepted=accepted,
               excluded=excluded, source_sha256=sources, permitted_use="local-training")
        folder.rename(dest)
    print("Admitted", accepted, "Excluded", excluded, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("store", "collection", "dest"):
        parser.add_argument(field, type=Path)
    prepare(**vars(parser.parse_args()))
