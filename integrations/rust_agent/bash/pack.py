"""Prepare a train-only command SFT pack after fixture verification."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

from ..contracts import ROUTER_SPLIT, SPECIAL, Tokenizer, digest, require, validate_row
from . import verify


def command_row(sample, codec, sequence):
    prompt = [SPECIAL["bos"], SPECIAL["user"], *codec.encode(sample["prompt"].encode()),
              SPECIAL["assistant"], SPECIAL["tool_call"]]
    targets = [*codec.encode(sample["answer"].encode()), SPECIAL["eos"]]
    padding = sequence + 1 - len(prompt) - len(targets)
    require(padding >= 0, f"oversize command {sample['id']}")
    row = dict(version=1, id=sample["id"], starts=[0],
               tokens=prompt + targets + [SPECIAL["pad"]] * padding,
               loss_mask=[0] * (len(prompt) - 1) + [1] * len(targets) + [0] * padding)
    require(validate_row(row, sequence, codec.vocab_size) == len(targets), "mask mismatch")
    return row


def partition(samples):
    """Keep 16 of each 96-instance training template for a disjoint reward pool."""
    groups = defaultdict(list)
    for row in samples:
        require(row["split"] == "train", "held-out input")
        groups[row["family"], row["task"]].append(row["id"])
    reward = set()
    rng = random.Random(1219)
    for key in sorted(groups):
        ids = sorted(groups[key])
        require(len(ids) == 96 and len(set(ids)) == 96, f"unexpected template {key}")
        reward.update(rng.sample(ids, 16))
    selected = [s for s in samples if s["id"] not in reward]
    rng.shuffle(selected)
    return selected, sorted(reward)


def pack(folder, report, tokenizer, dest, sequence=512):
    checks = json.loads(report.read_bytes())
    source = folder / "train.jsonl"
    require(checks["script"] == digest(verify.__file__), "verifier changed")
    require(checks["inputs"][source.name] == digest(source), "training file changed")
    codec = Tokenizer.load(tokenizer)
    with source.open() as f:
        samples = list(map(json.loads, f))
    require(len(samples) == checks["splits"]["train"]["rows"] > 0, "wrong training row count")
    require(not dest.exists(), "use fresh destination")
    samples, reward = partition(samples)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp)
        shard = staging / "train.jsonl"
        provenance = staging / "provenance.jsonl"
        reserved = staging / "reward-ids.json"
        reserved.write_text(json.dumps(reward, indent=2) + "\n")
        counts = Counter()
        with shard.open("x") as out, provenance.open("x") as origins:
            for sample in samples:
                require(sample["split"] == "train", "held-out input")
                row = command_row(sample, codec, sequence)
                counts[sample["family"]] += sum(row["loss_mask"])
                print(json.dumps(row, separators=(",", ":")), file=out)
                print(json.dumps(dict(id=sample["id"], family=sample["family"],
                                      source_sha256=checks["inputs"][source.name])), file=origins)
        shutil.copyfile(tokenizer, staging / "tokenizer.json")
        info = dict(version=1, sequence=sequence, vocab_size=codec.vocab_size,
                    tokenizer_sha256=digest(tokenizer), split_sha256=digest(ROUTER_SPLIT),
                    reward_ids_sha256=digest(reserved), reserved_prompts=len(reward),
                    provenance_sha256=digest(provenance), verification_sha256=digest(report),
                    shards=[dict(file=shard.name, split="train", rows=len(samples),
                                 sha256=digest(shard), valid_tokens=sum(counts.values()),
                                 targets=counts)])
        (staging / "dataset.json").write_text(json.dumps(info, indent=2) + "\n")
        staging.rename(dest)
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "report", "tokenizer", "dest"):
        cli.add_argument(arg, type=Path)
    print(json.dumps(pack(**vars(cli.parse_args())), indent=2))
