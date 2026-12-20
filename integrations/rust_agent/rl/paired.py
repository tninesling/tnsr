"""Additional training-only behavior contrasts, kept separate from evaluation wording."""
import argparse
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from ..contracts import Tokenizer, digest, require
from ..day.dataset import GROUPS, finish, probes, shard
from ..retention.replay512 import allocation
from .contrast import variations
from .curriculum import SIZE, TRAIN_PAIRS, encode, replay
from .overnight import check_pilot
from .prepare import verify_oracles
from .problems import tasks


def pairs(task):
    require(task["split"] == "train" and task["level"] in (1,2), "training scalars only")
    a, b = task["pair"]
    forms = {
        "affine": [
            (f"Compute x times {a} plus {b}.", f"Compute x times {a} minus {b}."),
            (f"Multiply x by {a} and add {b}.", f"Multiply x by {a} and subtract {b}."),
            (f"Evaluate {a} * x + {b}.", f"Evaluate {a} * x - {b}."),
            (f"Increase {a} times x by {b}.", f"Decrease {a} times x by {b}."),
        ],
        "either": [
            (f"Test whether x is {a} or {b}.", f"Test whether x is neither {a} nor {b}."),
            (f"Is x equal to {a} or equal to {b}?", f"Is x different from both {a} and {b}?"),
            (f"Return true for x in {{{a}, {b}}}.", f"Return true for x not in {{{a}, {b}}}."),
            (f"Does x match either {a} or {b}?", f"Does x match neither {a} nor {b}?"),
        ],
        "interval": [
            (f"Check {a} <= x < {b}.", f"Check {a} < x <= {b}."),
            (f"Test membership of x in [{a}, {b}).", f"Test membership of x in ({a}, {b}]."),
            (f"Between {a} and {b}, include the lower bound only. Test x.",
             f"Between {a} and {b}, include the upper bound only. Test x."),
            (f"Is x at least {a} and below {b}?", f"Is x above {a} and at most {b}?"),
        ],
        "clamp": [
            (f"Outside [{a}, {b}], use the nearest bound. Otherwise return x.",
             f"Outside [{a}, {b}], use zero. Otherwise return x."),
            (f"Clamp x into [{a}, {b}].", f"Return x in [{a}, {b}] and zero otherwise."),
            (f"Replace x below {a} with {a} and above {b} with {b}. Otherwise keep x.",
             f"Replace x below {a} with 0 and above {b} with 0. Otherwise keep x."),
            (f"Return x in [{a}, {b}], using the nearest endpoint outside.",
             f"Return x in [{a}, {b}], using zero outside."),
        ],
        "offset": [
            (f"If x > {a}, subtract {b}. Else add {b}.", f"If x > {a}, add {b}. Else subtract {b}."),
            (f"Return x minus {b} above {a}, otherwise x plus {b}.",
             f"Return x plus {b} above {a}, otherwise x minus {b}."),
            (f"When x exceeds {a} decrease x by {b}, else increase it by {b}.",
             f"When x exceeds {a} increase x by {b}, else decrease it by {b}."),
            (f"If x is above {a}, use x - {b}. Otherwise use x + {b}.",
             f"If x is above {a}, use x + {b}. Otherwise use x - {b}."),
        ],
        "optional": [
            (f"Add {a} to Some and default to {b}.", f"Subtract {a} from Some and default to {b}."),
            (f"Some(v) gives v + {a}. None gives {b}.", f"Some(v) gives v - {a}. None gives {b}."),
            (f"For a missing value use {b}. Otherwise add {a}.",
             f"For a missing value use {b}. Otherwise subtract {a}."),
            (f"Increase the value by {a} if present, otherwise return {b}.",
             f"Decrease the value by {a} if present, otherwise return {b}."),
        ],
    }
    # Generate only the behaviors for this training pair. Replace all text with
    # training-specific wording and preserve the public and private assertions.
    positive, _, negative = variations(task)
    for i, prompts in enumerate(forms[task["family"]]):
        for j, item in enumerate((positive, negative)):
            yield dict(item, prompt=prompts[j]+" Return only the missing Rust body.",
                       id=f"paired-{task['id']}-{i}-{j}", condition="train")


def prepare(night):
    day = night.parent/"runs/rust-day"
    check_pilot(night/"pilot", day/"tokenizer.json")
    dest = night/"followup/paired-pack"
    require(not dest.exists(), "existing pack")
    codec = Tokenizer.load(day/"tokenizer.json")
    original = list(tasks("train"))[:TRAIN_PAIRS*12]
    exercises = [v for t in original if t["level"] <= 2 for v in pairs(t)]
    require(len({t["prompt"] for t in exercises}) == len(exercises), "duplicate instruction")
    verify_oracles([t for i,t in enumerate(exercises) if i%8 < 2])
    rows = [(t["family"], encode(t, codec)) for t in exercises+original]
    rng = Random(8110)
    targets = sum(sum(x["loss_mask"]) for _,x in rows)
    lengths = allocation(targets, 30)
    rows.extend(replay(day, rng, lengths, SIZE))
    rng.shuffle(rows)
    def held():
        for t in list(tasks("dev"))[:48]:
            yield "dev", encode(t,codec)
        yield from probes(day, SIZE, 48)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)
        dev = shard(out, "validation", "validation", held(), SIZE)
        require(dev["sha256"] == digest(dest.parent/"curriculum/validation.jsonl"), "validation mismatch")
        train = shard(out, "train", "train", rows, SIZE)
        require(train["rows"]%16 == 0 and train["valid_tokens"]==targets+sum(lengths), "bad pack")
        finish(day,out,[dev,train],SIZE,steps=train["rows"]//16,rows_per_update=16,
               groups=["dev",*GROUPS],group_rows=48,seed=8110,supervised_pairs=TRAIN_PAIRS,
               paired_examples=len(exercises),replayed_examples=len(original),replay_targets=sum(lengths))
        out.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("night", type=Path)
    prepare(**vars(parser.parse_args()))
