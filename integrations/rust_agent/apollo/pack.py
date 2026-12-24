"""Build a Rust-heavy stream and a position-matched workday control on CPU."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import TemporaryDirectory

from ..contracts import SPECIAL, digest, require
from ..day.dataset import BATCH, GROUP_ROWS, GROUPS, SEQUENCE, finish, row, shard
from .freeze import matrix, metadata, policy, unpack
from .sampling import FOCUS_ROWS, PROFILES, SEED, plan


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


def examples(day, bank, plan_rows, spans, stats, control, profile, epoch):
    rng = Random(f"{SEED}:examples:{profile}:{epoch}")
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
            idx = indices[i % len(indices)]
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


def prepare(day, split, bank, out, control=False, *, profile="broad", epoch=0, focus_rows=FOCUS_ROWS):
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
    sampling = dict(profile=profile, epoch=epoch, focus_rows=focus_rows)
    plan_rows = plan(spans, **sampling)
    stats = {k: Counter() for k in ("rows", "targets", "source_tokens")}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        tmp = Path(folder)
        copyfile(split/"validation.jsonl", tmp/"validation.jsonl")
        provenance = day/"bank/rust.jsonl" if control else bank/"spans.jsonl"
        copyfile(provenance, tmp/"provenance.jsonl")
        rows = examples(day, bank, plan_rows, spans, stats, control, profile, epoch)
        train = shard(tmp, "train", "train", rows, SEQUENCE)
        require(train["rows"] % BATCH == 0, "partial last batch")
        finish(day, tmp, [frozen["validation"], train], SEQUENCE,
               recipe="screened-workday-control" if control else "apollo-v3",
               sampling=sampling,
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
    p.add_argument("--profile", choices=PROFILES, default="broad")
    p.add_argument("--epoch", type=int, default=0)
    p.add_argument("--focus-rows", type=int, default=FOCUS_ROWS)
    prepare(**vars(p.parse_args()))
