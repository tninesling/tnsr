"""Build a Rust-heavy stream and a position-matched workday control on CPU."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import TemporaryDirectory

from ..contracts import SPECIAL, digest, require
from ..day.dataset import BATCH, GROUP_ROWS, GROUPS, SEQUENCE, finish, row, shard
from .freeze import matrix, metadata, policy, unpack

SEED = 18732
FOCUS = ("compiler", "parser")
FAMILY_CAP = 1024


def plan(spans, seed=SEED):
    """One causal row per selected Rust span, then distinct gaps for infill.

    Reserve up to five infills per compiler/parser span, one for other Apollo
    code, and fill the remainder without replacement. Shuffle across domains.
    """
    rng = Random(seed)
    families = defaultdict(list)
    selected = []
    for i, t in enumerate(spans):
        if t["bucket"] == "deps":
            families[t["family"]].append(i)
        else:
            selected.append(i)
    for indices in families.values():
        rng.shuffle(indices)
        selected.extend(indices[:FAMILY_CAP])
    require(len(selected) >= 120, "insufficient Rust spans")
    # Round the 60% causal allocation down only within the ordinary crates.
    blocks, tail = divmod(len(selected), 120)
    require(sum(len(v[:FAMILY_CAP]) for v in families.values()) >= tail, "too few crate rows")
    if tail:
        first = len(selected) - sum(min(len(v), FAMILY_CAP) for v in families.values())
        deps = selected[first:]
        rng.shuffle(deps)
        selected = selected[:first] + deps[:-tail]
    priority, apollo, ordinary = [], [], []
    for i in selected:
        bucket = spans[i]["bucket"]
        if bucket in FOCUS:
            priority.append(i)
        elif bucket == "deps":
            ordinary.append(i)
        else:
            apollo.append(i)
    require(priority and ordinary, "missing focus or dependency rows")
    extra = []
    for pool in [priority]*5 + [apollo, ordinary]:
        rng.shuffle(pool)
        extra.extend(pool[:blocks*50-len(extra)])
        if len(extra) == blocks*50:
            break
    counts = Counter(extra)
    rows = [("causal", i, 0, 0) for i in selected]
    for i, n in counts.items():
        for j in range(n):
            rows.append(("infill", i, j, n))
    for domain, share in (("english", 16), ("school", 10), ("papers", 4)):
        rows.extend((domain, i, 0, 0) for i in range(blocks*share))
    require(len(rows) == blocks*200, "incomplete plan")
    rng.shuffle(rows)
    return rows


def gap(tokens, index, count, rng):
    # Non-overlapping interior intervals, even on short historical functions.
    lo = 1 + index*(len(tokens)-2)//count
    hi = 1 + (index+1)*(len(tokens)-2)//count
    width = min(hi-lo, 192, len(tokens)//2)
    require(width >= 8, "infill window too short")
    length = rng.randint(max(8, width//2), width)
    start = rng.randint(lo, hi-length)
    return start, length


def infill(key, tokens, start, length):
    s = SPECIAL
    head = [s["bos"], s["fim_prefix"], *tokens[:start], s["fim_suffix"],
            *tokens[start+length:], s["fim_middle"]]
    answer = [*tokens[start:start+length], s["eos"]]
    pad = SEQUENCE + 1 - len(head) - len(answer)
    require(pad >= 0 and 0 < start < start+length < len(tokens), "invalid infill")
    return dict(id=key, version=1, starts=[0], tokens=head+answer+[s["pad"]]*pad,
                loss_mask=[0]*(len(head)-1)+[1]*len(answer)+[0]*pad)


def examples(day, bank, plan_rows, spans, stats, control):
    rng = Random(SEED+1)
    prose = {}
    for name in GROUPS[:3]:
        data = matrix(day/"bank"/f"{name}-train.bin")
        indices = list(range(len(data)))
        rng.shuffle(indices)
        prose[name] = data, indices
    original = matrix(day/"bank/rust-train.bin")
    enhanced = matrix(bank/"rust.bin")
    # Use only earlier training files that also pass this round's screening.
    # A repeated gap belongs to the same original span as its causal example.
    approved = {t["sha256"] for t in spans if t["prior_file"]}
    old = [i for t in metadata(day/"bank/rust.jsonl")
           if t["split"] == "train" and t["sha256"] in approved
           for i in range(t["first"], t["first"] + t["rows"])]
    require(old, "no eligible workday control")
    rng.shuffle(old)
    mapping = {i: old[j % len(old)] for j, i in enumerate(sorted(
        i for kind, i, _, _ in plan_rows if kind == "causal"))}
    for n, (kind, i, j, count) in enumerate(plan_rows):
        if kind in prose:
            data, indices = prose[kind]
            idx = indices[i]
            tokens, end = unpack(data[idx])
            bucket = kind
        else:
            idx = mapping[i] if control else i
            tokens, end = unpack(original[idx] if control else enhanced[idx])
            bucket = "prior_rust" if control else spans[i]["bucket"]
        key = f"{n}-{bucket}-{idx}"
        if kind == "infill":
            start, length = gap(tokens, j, count, rng)
            example = infill(f"{key}-{start}-{length}", tokens, start, length)
        else:
            example = row(key, tokens, end, False, rng)
        stats["rows"][bucket] += 1
        stats["targets"][bucket] += sum(example["loss_mask"])
        stats["source_tokens"][bucket] += len(tokens)
        yield kind, example


def prepare(day, split, bank, out, control=False):
    require(not out.exists(), "choose a fresh pack path")
    frozen = policy(day, split)
    info = json.loads((bank/"bank.json").read_bytes())
    require(info["inputs"]["policy"] == digest(split/"policy.json")
            and info["bank"] == digest(bank/"rust.bin")
            and info["spans"] == digest(bank/"spans.jsonl"), "stale Rust bank")
    spans = list(metadata(bank/"spans.jsonl"))
    require(len(spans) == len(matrix(bank/"rust.bin")), "missing provenance")
    held = set(frozen["held"])
    require(all(t["family"] not in held and t["split"] == "train" for t in spans),
            "validation source in training")
    plan_rows = plan(spans)
    stats = {k: Counter() for k in ("rows", "targets", "source_tokens")}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        tmp = Path(folder)
        copyfile(split/"validation.jsonl", tmp/"validation.jsonl")
        provenance = day/"bank/rust.jsonl" if control else bank/"spans.jsonl"
        copyfile(provenance, tmp/"provenance.jsonl")
        rows = examples(day, bank, plan_rows, spans, stats, control)
        train = shard(tmp, "train", "train", rows, SEQUENCE)
        require(train["rows"] % BATCH == 0, "partial last batch")
        finish(day, tmp, [frozen["validation"], train], SEQUENCE,
               recipe="screened-workday-control" if control else "apollo-v2",
               groups=GROUPS, group_rows=GROUP_ROWS, rows_per_update=BATCH,
               steps=train["rows"]//BATCH, seed=SEED, exposure=stats,
               provenance_sha256=digest(tmp/"provenance.jsonl"),
               bank_sha256=digest(bank/"bank.json"), inputs=info["inputs"])
        tmp.rename(out)
        print(json.dumps(stats, indent=2), "steps", train["rows"]//BATCH)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("day", "split", "bank", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--control", action="store_true")
    prepare(**vars(p.parse_args()))
