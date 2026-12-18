"""Prepare and verify short Rust function completions, then stream balanced epochs."""
import argparse
import json
from pathlib import Path
from random import Random
from shutil import copyfile

from ..contracts import SPECIAL, ROUTER_SPLIT, Tokenizer, digest, require, validate_row
from ..evaluation.harness import render
from ..evaluation.runner import Checker
from .tasks import GROUPS, make_splits

SEQUENCE = 128


def source(task, answer, checks=True):
    fn = task["prefix"] + answer + task["suffix"]
    if checks:
        name = task.get("name", "solve")
        fn += "".join(f"\nconst _: () = assert!({name}({arg}) == {expected});"
                      for arg, expected in task["checks"])
    return fn


def verify(rows):
    checker = Checker(True, 20)
    for offset in range(0, len(rows), 128):
        batch = rows[offset:offset+128]
        code = "\n".join(f"mod p{j} {{ {source(task, task['answer'])} }}"
                         for j, task in enumerate(batch))
        result, errors = checker._compile(code)
        require(result == "ok", f"gold failed at {offset}: {errors}")
    broken = next((t for t in rows if t["kind"] == "repair"), None)
    if not broken:
        return
    result, error = checker._compile(source(broken, "(missing + 1) + 2", False))
    require(result == "error" and "E0425" in error, "repair diagnostic not reproduced")


def encode(codec, task):
    prompt = render(task, codec)["prompt_ids"]
    answer = codec.encode(task["answer"].encode())
    require(len(prompt) + task["max_new_tokens"] <= SEQUENCE
            and len(answer) < task["max_new_tokens"], "task beyond budget")
    tokens = prompt + answer + [SPECIAL["eos"]]
    pad = SEQUENCE + 1 - len(tokens)
    mask = [0]*(len(prompt)-1) + [1]*(len(answer)+1) + [0]*pad
    row = dict(version=1, id=task["id"], tokens=tokens + [SPECIAL["pad"]]*pad,
               loss_mask=mask, starts=[0])
    valid = validate_row(row, SEQUENCE, codec.vocab_size)
    return row, valid


def prepare(root, small=False):
    codec = Tokenizer.load(root / "tokenizer.json")
    splits = make_splits(40, 2, 3) if small else make_splits()
    manifest = {}
    for split, rows in splits.items():
        print(f"Verifying {len(rows)} {split} functions", flush=True)
        verify(rows)
        path = root / (split + ".jsonl")
        with path.open("x") as f:
            for task in rows:
                encode(codec, task)
                print(json.dumps(task, separators=(",", ":")), file=f)
        manifest[split] = dict(tasks=len(rows), sha256=digest(path))
    with (root / "verified.json").open("x") as f:
        json.dump(manifest, f, indent=2)


def read_tasks(root, split):
    path = root / (split + ".jsonl")
    manifest = ("verified" if split in ("train", "test", "dev") else
                "challenge" if split == "challenge" else "extended")
    info = json.loads((root / (manifest + ".json")).read_bytes())[split]
    require(digest(path) == info["sha256"], "task bank changed")
    return list(map(json.loads, path.read_bytes().splitlines()))


def corpus(root, folder, rows, weights=None, seed=4080, extended=False):
    require(rows > 0 and rows % 16 == 0, "use complete batches of 16")
    weights = weights or [1]*len(GROUPS)
    require(len(weights) == len(GROUPS) and all(1 <= w <= 6 for w in weights), "bad weights")
    folder.mkdir()
    tok = folder / "tokenizer.json"
    copyfile(root / "tokenizer.json", tok)
    codec = Tokenizer.load(tok)
    rng = Random(seed)
    shards = []
    for name, split in [("validation", "dev"), ("train", "train")]:
        path = folder / (name + ".jsonl")
        pool = []
        tasks = read_tasks(root, split)
        if extended and split == "train":
            tasks.extend(read_tasks(root, "extra"))
        for task in tasks:
            row, valid = encode(codec, task)
            suffix = json.dumps({k:v for k,v in row.items() if k != "id"}, separators=(",", ":"))
            pool.extend([(task["id"], suffix[1:], valid)] *
                        (1 if split == "dev" else weights[GROUPS.index(task["kind"])]))
        total = 0
        count = rows if name == "train" else len(pool)
        with path.open("x", buffering=1<<20) as f:
            for i in range(count):
                if i % len(pool) == 0 and name == "train":
                    rng.shuffle(pool)
                key, tail, valid = pool[i % len(pool)]
                f.write('{"id":"' + key + '-' + str(i) + '",' + tail + '\n')
                total += valid
        shards.append(dict(file=path.name, split=name, sha256=digest(path), rows=count, valid_tokens=total))
    manifest = dict(version=1, vocab_size=codec.vocab_size, sequence=SEQUENCE, shards=shards,
                    tokenizer_sha256=digest(tok), split_sha256=digest(ROUTER_SPLIT),
                    tasks_sha256=digest(root / "verified.json"), seed=seed, group_weights=weights)
    if extended:
        manifest["extended_sha256"] = digest(root / "extended.json")
    (folder / "dataset.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--small", action="store_true")
    cli.add_argument("--rows", type=int, default=800000)
    args = cli.parse_args()
    prepare(args.root, args.small)
    corpus(args.root, args.root / "pilot", args.rows)
