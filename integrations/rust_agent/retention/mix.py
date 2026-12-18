"""Mix matched SFT batches with training-bank causal replay by supervised tokens."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from shutil import copyfile
from struct import Struct
from tempfile import TemporaryDirectory

from ..contracts import ROUTER_SPLIT, SPECIAL, VERSION, digest, require, validate_row

BATCH = 16
SEQUENCE = 128
CROP = SEQUENCE - 1
BANK_ROW = Struct("<1022H")  # length, document-end flag, 1020 token slots
SEED = 4081
DOMAINS = ("english", "rust", "school", "english", "papers",
           "rust", "english", "school", "rust", "english")


def crops(bank, domain, tokenizer_sha256):
    """Shuffle train spans without replacement, then sample a contiguous crop."""
    meta = json.loads((bank / f"{domain}.json").read_bytes())
    require(meta["inputs"]["tokenizer"] == tokenizer_sha256, f"stale {domain} tokenizer")
    count = meta["counts"]["train"]["rows"]
    path = bank / f"{domain}-train.bin"
    require(count > 0 and path.stat().st_size == count * BANK_ROW.size, f"bad {domain} bank")
    rng = Random(f"{SEED}-{domain}")
    order = list(range(count))
    while True:
        rng.shuffle(order)
        for index in order:
            with path.open("rb") as f:
                f.seek(index * BANK_ROW.size)
                size, end, *span = BANK_ROW.unpack(f.read(BANK_ROW.size))
            require(CROP <= size <= len(span) and end in (0, 1), f"bad {domain} span")
            start = rng.randrange(size - CROP + 1)
            ids = span[start:start + CROP]
            require(not set(ids).intersection(SPECIAL.values()), "control token in bank")
            yield index, start, ids


def replacements(costs, percent, deficit, rng):
    """Minimize cumulative target error in a shared shuffled order per batch."""
    deficit += percent * sum(costs)
    chosen = []
    for i in rng.sample(range(BATCH), BATCH):
        # Each replacement adds CROP replay targets and removes costs[i] SFT targets.
        change = (100 - percent) * CROP + percent * costs[i]
        if 2 * deficit <= change or len(chosen) == BATCH - 1:
            break
        deficit -= change
        chosen.append(i)
    return chosen, deficit


def write_train(day, out, data, steps, percent):
    streams = {k: crops(day / "bank", k, data["tokenizer_sha256"]) for k in DOMAINS}
    rng = Random(SEED)
    replay = Counter(dict.fromkeys(DOMAINS, 0))
    supervised = count = deficit = 0
    milestones = {}
    path = out / "train.jsonl"
    with (day / "sft-diverse/train.jsonl").open("rb") as src, path.open("wb") as dst:
        for step in range(1, steps + 1):
            lines = [src.readline() for _ in range(BATCH)]
            costs = [validate_row(json.loads(line), SEQUENCE, data["vocab_size"]) for line in lines]
            chosen, deficit = replacements(costs, percent, deficit, rng)
            supervised += sum(costs)
            for i in chosen:
                domain = DOMAINS[count % len(DOMAINS)]
                index, start, ids = next(streams[domain])
                # EOS closes the frame but the crop is not a document ending.
                row = dict(version=VERSION, id=f"replay-{count}-{domain}-{index}-{start}",
                           starts=[0], tokens=[SPECIAL["bos"], *ids, SPECIAL["eos"]],
                           loss_mask=[1] * CROP + [0])
                replay[domain] += validate_row(row, SEQUENCE, data["vocab_size"])
                supervised -= costs[i]
                count += 1
                lines[i] = json.dumps(row, separators=(",", ":")).encode() + b"\n"
            dst.writelines(lines)
            if step in (100, 250, 500, 1000, steps):
                total = replay.total()
                milestones[str(step)] = dict(sft_targets=supervised, replay_targets=total,
                                             percent=100 * total / (supervised + total))
    stats = dict(requested_percent=percent, rows=count, targets=replay.total(),
                 domain_targets=replay, milestones=milestones, seed=SEED)
    shard = dict(file=path.name, split="train", rows=steps * BATCH, sha256=digest(path),
                 valid_tokens=supervised + replay.total(), targets=dict(sft=supervised, **replay))
    return shard, stats


def prepare(day, output, steps, replay_percent):
    require(steps > 0 and replay_percent in (0, 10, 30), "invalid steps or replay percent")
    require(not output.exists(), "output already exists")
    base = day / "sft-diverse"
    data = json.loads((base / "dataset.json").read_bytes())
    require(data["version"] == VERSION and data["sequence"] == SEQUENCE
            and data["rows_per_update"] == BATCH and data["split_sha256"] == digest(ROUTER_SPLIT)
            and data["tokenizer_sha256"] == digest(base / "tokenizer.json"), "incompatible SFT")
    shards = {s["split"]: s for s in data["shards"]}
    require(shards["train"]["rows"] >= steps * BATCH, "insufficient SFT rows")
    for split in ("train", "validation"):
        name = f"{split}.jsonl"
        require(shards[split]["file"] == name and shards[split]["sha256"] == digest(base / name),
                f"changed {split} shard")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        out = Path(temp)
        for name in ("tokenizer.json", "validation.jsonl"):
            copyfile(base / name, out / name)
        train, stats = write_train(day, out, data, steps, replay_percent)
        data.pop("epochs", None)
        data.update(shards=[shards["validation"], train], replay=stats, steps=steps,
                    sft_dataset_sha256=digest(base / "dataset.json"))
        (out / "dataset.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        out.rename(output)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--replay-percent", type=int, choices=(0, 10, 30), required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.day, args.output, args.steps, args.replay_percent)["replay"]))
