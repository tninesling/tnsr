"""Fit local frequency baselines using the exact supervision mask of the Rust trainer."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from .contracts import ROUTER_SPLIT, SPECIAL, VERSION, digest, require, validate_row


def observations(row):
    """Yield one (objective, previous token, target) per supervised position."""
    ids = row["tokens"]
    for i, weight in enumerate(row["loss_mask"]):
        if ids[i] == SPECIAL["bos"]:
            objective = "infill" if ids[i+1] == SPECIAL["fim_prefix"] else "causal"
        if weight:
            yield objective, ids[i], ids[i+1]


def examples(root, dataset, split):
    for shard in dataset["shards"]:
        if shard["split"] != split:
            continue
        name = shard["file"]
        require(Path(name).name == name and digest(root / name) == shard["sha256"],
                "shard digest mismatch")
        count = targets = 0
        with (root / name).open() as f:
            for row in map(json.loads, f):
                targets += validate_row(row, dataset["sequence"], dataset["vocab_size"])
                count += 1
                yield from observations(row)
        require(targets == shard["valid_tokens"] and count == shard["rows"], "shard counts")


def score(root):
    manifest = root / "dataset.json"
    dataset = json.loads(manifest.read_bytes())
    require(dataset["version"] == VERSION and dataset["split_sha256"] == digest(ROUTER_SPLIT)
            and dataset["tokenizer_sha256"] == digest(root / "tokenizer.json"), "dataset mismatch")
    unigram = Counter()
    bigram = defaultdict(Counter)
    for _, prev, target in examples(root, dataset, "train"):
        unigram[target] += 1
        bigram[prev][target] += 1
    total = unigram.total()
    require(total, "no training targets")
    vocab = dataset["vocab_size"]
    counts = {prev: row.total() for prev, row in bigram.items()}
    losses = defaultdict(Counter)
    for objective, prev, target in examples(root, dataset, "validation"):
        # Add 0.1 per vocabulary entry. Interpolate with the conditional
        # distribution using one backoff count per observed successor type.
        uni = (unigram[target] + 0.1) / (total + 0.1 * vocab)
        bi = uni
        if prev in counts:
            row = bigram[prev]
            bi = (row[target] + len(row) * uni) / (counts[prev] + len(row))
        for key in (objective, "all"):
            losses[key]["unigram"] -= math.log(uni)
            losses[key]["bigram"] -= math.log(bi)
            losses[key]["targets"] += 1
    require(losses, "no validation targets")
    for group in losses.values():
        for name in ("unigram", "bigram"):
            group[name] /= group["targets"]
    return dict(version=VERSION, dataset_sha256=digest(manifest), train_targets=total,
                validation=losses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    print(json.dumps(score(parser.parse_args().dataset), indent=2))
