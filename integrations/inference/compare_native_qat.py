"""Draw disjoint masked code windows and compare paired CPU export scores."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

SEED = 20261224
TARGETS = 32


def sample(corpus, destination, train_rows=12, validation_rows=32):
    """Choose one fully supervised window per document, validation first."""
    if min(train_rows, validation_rows) < 1:
        raise ValueError("expected positive split sizes")
    seen = set()
    manifest = {}
    files = {}
    for split, count in [("validation", validation_rows), ("train", train_rows)]:
        raw = (corpus / f"{split}.jsonl").read_bytes()
        rows = raw.splitlines()
        rng = random.Random(SEED)
        order = list(range(len(rows)))
        rng.shuffle(order)
        windows = []
        for i in order:
            row = json.loads(rows[i])
            tokens, mask = row["tokens"], row["loss_mask"]
            starts, spans = row["starts"], row["spans"]
            ends = starts[1:] + [len(tokens)]
            if (len(mask) != len(tokens) - 1 or not starts or starts[0] != 0
                    or len(starts) != len(spans)
                    or any(a >= b for a, b in zip(starts, ends))):
                raise ValueError(f"invalid {split} row {i}")
            choices = []
            for start, end, span in zip(starts, ends, spans):
                doc = span["sha256"]
                if doc not in seen:
                    choices.extend((j, doc) for j in range(start, end - TARGETS)
                                   if all(mask[j:j + TARGETS]))
            if choices:
                offset, doc = rng.choice(choices)
                seen.add(doc)
                windows.append(tokens[offset:offset + TARGETS + 1])
            if len(windows) == count:
                break
        if len(windows) != count:
            raise ValueError(f"too few eligible {split} documents")
        encoded = (json.dumps(windows) + "\n").encode()
        files[split] = encoded
        manifest[split] = dict(file_sha256=hashlib.sha256(raw).hexdigest(),
                               sample_sha256=hashlib.sha256(encoded).hexdigest(),
                               rows=count, targets=count * TARGETS)
    destination.mkdir()
    for split, encoded in files.items():
        (destination / f"{split}.json").write_bytes(encoded)
    return dict(seed=SEED, **manifest)


def compare(dense, qat):
    """Bootstrap over documents, pairing the two policies on each window."""
    for key in ("data_sha256", "policy", "rows", "targets"):
        if dense[key] != qat[key]:
            raise ValueError(f"mismatched {key}")
    n = dense["rows"]
    if n < 2 or dense["targets"] != n * TARGETS:
        raise ValueError("expected at least two 32-target windows")
    for report in (dense, qat):
        losses = report["row_loss_nats"]
        if (len(losses) != n or not all(map(math.isfinite, losses))
                or not math.isclose(statistics.fmean(losses), report["loss_nats"],
                                    abs_tol=1e-10)):
            raise ValueError("inconsistent window scores")
    diffs = [a - b for a, b in zip(qat["row_loss_nats"], dense["row_loss_nats"])]
    rng = random.Random(SEED)
    means = sorted(statistics.fmean(rng.choices(diffs, k=n)) for _ in range(10_000))
    return dict(qat_minus_dense_nats=statistics.fmean(diffs),
                qat_lower_loss_rows=sum(x < 0 for x in diffs),
                ties=sum(x == 0 for x in diffs), rows=n,
                paired_bootstrap_95_nats=[means[250], means[9749]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="action")
    pick = sub.add_parser("sample")
    pick.add_argument("corpus", type=Path)
    pick.add_argument("destination", type=Path)
    pick.add_argument("--train-rows", type=int, default=12)
    pick.add_argument("--validation-rows", type=int, default=32)
    diff = sub.add_parser("compare")
    diff.add_argument("dense", type=Path)
    diff.add_argument("qat", type=Path)
    args = parser.parse_args()
    if args.action == "sample":
        result = sample(args.corpus, args.destination, args.train_rows, args.validation_rows)
    else:
        result = compare(json.loads(args.dense.read_text()), json.loads(args.qat.read_text()))
    print(json.dumps(result, indent=2))
