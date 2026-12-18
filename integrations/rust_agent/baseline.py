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


def _validation_loss(unigram, bigram, vocab, validation):
    total = unigram.total()
    require(total, "no training targets")
    counts = {prev: row.total() for prev, row in bigram.items()}
    losses = defaultdict(Counter)
    for objective, prev, target in validation:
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
    return losses


def score_prefixes(root, targets):
    """Score the exact training prefixes seen by the checkpoints in a single pass."""
    manifest = root / "dataset.json"
    dataset = json.loads(manifest.read_bytes())
    require(dataset["version"] == VERSION and dataset["split_sha256"] == digest(ROUTER_SPLIT)
            and dataset["tokenizer_sha256"] == digest(root / "tokenizer.json"), "dataset mismatch")
    available = sum(s["valid_tokens"] for s in dataset["shards"] if s["split"] == "train")
    requested = set(targets) if targets is not None else {available}
    require(requested and 0 < min(requested) and max(requested) <= available,
            "training target count outside dataset")
    sha = digest(manifest)
    validation = list(examples(root, dataset, "validation"))
    unigram = Counter()
    bigram = defaultdict(Counter)
    results = {}
    for n, (_, prev, target) in enumerate(examples(root, dataset, "train"), 1):
        unigram[target] += 1
        bigram[prev][target] += 1
        if n in requested:
            losses = _validation_loss(unigram, bigram, dataset["vocab_size"], validation)
            results[n] = dict(version=VERSION, dataset_sha256=sha, train_targets=n, validation=losses)
            if n < available and len(results) == len(requested):
                break
    require(results.keys() == requested, "missing training targets")
    return results


def score(root):
    return next(iter(score_prefixes(root, None).values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    print(json.dumps(score(parser.parse_args().dataset), indent=2))
