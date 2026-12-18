"""Pack verified long Rust function bodies for 512-position answer-only SFT."""

import argparse
from collections import Counter
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from ..contracts import ROUTER_SPLIT, SPECIAL, VERSION, Tokenizer, digest, require, validate_row
from ..evaluation.harness import render
from ..night.build import read_tasks

SEQUENCE = 512
MAX_NEW_TOKENS = 320
BATCH = 16


def encode(codec, task, split):
    """Use the evaluation prompt exactly. The generation budget includes EOS."""
    fields = ("id", "family", "name", "prompt", "prefix", "suffix", "answer")
    require(all(isinstance(task.get(k), str) and task[k].strip() for k in fields),
            "missing long-task text")
    key = task["id"]
    require(task.get("version") == VERSION and task.get("kind") == "long"
            and task.get("split") == split and task.get("max_new_tokens") == MAX_NEW_TOKENS,
            f"incompatible task {key}")
    require(task["prefix"].endswith("{\n") and task["suffix"] == "\n}"
            and task["answer"].startswith("    ") and "// " in task["answer"],
            f"invalid function body framing for {key}")
    checks = task.get("checks")
    require("pair" in task and isinstance(checks, list) and checks
            and all(isinstance(c, list) and len(c) == 2 for c in checks),
            f"missing pair or checks for {key}")

    prompt = render(task, codec)["prompt_ids"]
    answer = codec.encode(task["answer"].encode())
    require(len(prompt) + MAX_NEW_TOKENS <= SEQUENCE, f"prompt exceeds budget for {key}")
    require(len(answer) < MAX_NEW_TOKENS, f"answer exceeds budget for {key}")
    pad = SEQUENCE - len(prompt) - len(answer)
    row = dict(version=VERSION, id=key, starts=[0],
               tokens=prompt + answer + [SPECIAL["eos"]] + [SPECIAL["pad"]] * pad,
               loss_mask=[0] * (len(prompt) - 1) + [1] * (len(answer) + 1) + [0] * pad)
    valid = validate_row(row, SEQUENCE, codec.vocab_size)
    return row, len(prompt), valid


def stats(lengths):
    return dict(min=min(lengths), max=max(lengths), mean=sum(lengths) / len(lengths))


def shard(root, out, codec, split, info, seen):
    tasks = read_tasks(root, split)
    require(tasks and len(tasks) == info["tasks"], f"invalid {split} task count")
    if split == "train":
        require(len(tasks) % BATCH == 0, f"train requires complete batches of {BATCH}")
    name = "validation" if split == "dev" else "train"
    path = out / f"{name}.jsonl"
    prompts, answers, combined = [], [], []
    targets = Counter()
    # Input order is already shuffled. Keep the verified IDs and order intact.
    with path.open("x", encoding="utf-8") as f:
        for task in tasks:
            row, prompt, valid = encode(codec, task, split)
            require(row["id"] not in seen, f"duplicate task ID {row['id']}")
            seen.add(row["id"])
            prompts.append(prompt)
            answers.append(valid - 1)
            combined.append(prompt + valid - 1)
            targets[task["family"]] += valid
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    return dict(split=name, file=path.name, sha256=digest(path), rows=len(tasks),
                valid_tokens=targets.total(), targets=targets, source_sha256=info["sha256"],
                lengths=dict(prompt=stats(prompts), answer=stats(answers),
                             prompt_plus_answer=stats(combined)))


def prepare(root, tokenizer, output):
    require(not output.exists(), "output already exists")
    info = json.loads((root / "verified.json").read_bytes())
    require(info.get("version", VERSION) == VERSION and info.get("sequence", SEQUENCE) == SEQUENCE,
            "incompatible task manifest")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        out = Path(temp)
        path = out / "tokenizer.json"
        copyfile(tokenizer, path)
        sha = digest(path)
        require(info.get("tokenizer_sha256", sha) == sha, "task tokenizer mismatch")
        codec = Tokenizer.load(path)
        seen = set()
        dev = shard(root, out, codec, "dev", info["dev"], seen)
        train = shard(root, out, codec, "train", info["train"], seen)
        data = dict(version=VERSION, sequence=SEQUENCE, vocab_size=codec.vocab_size,
                    tokenizer_sha256=sha, split_sha256=digest(ROUTER_SPLIT), shards=[dev, train],
                    groups=["dev"], group_rows=dev["rows"], rows_per_update=BATCH,
                    steps=train["rows"] // BATCH, max_new_tokens=MAX_NEW_TOKENS)
        (out / "dataset.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        out.rename(output)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="verified task directory")
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.tokenizer, args.output), indent=2))
