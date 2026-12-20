"""Prepare and inspect a one-pass continuation. This command never launches training."""
import argparse
import json
from pathlib import Path
from random import Random
import shlex
import subprocess
from tempfile import TemporaryDirectory

from ..contracts import Tokenizer, digest, require
from ..day.dataset import cycle, finish, row, shard
from ..retention.replay512 import allocation
from . import audit, pack


def read(path):
    return json.loads(path.read_bytes())


def prepare(store, dest):
    root = store/"bash-2026-12-19"
    day = store/"runs/rust-day"
    control = store/"dense45-2026-12-19/control/plan.json"
    plan = read(control)
    final = plan["stages"]["paired"]
    trainer = Path(plan["trainer"])
    parent = Path(final["checkpoint"])
    previous = Path(final["argv"][2])
    src = root/"commands-512"
    require(not dest.exists() and digest(trainer) == plan["trainer_sha256"] and
            digest(previous/"dataset.json") == final["sha256"], "changed plan or used destination")
    original = read(previous/"dataset.json")
    data = read(src/"dataset.json")
    tok = digest(day/"tokenizer.json")
    require(tok == original["tokenizer_sha256"] == data["tokenizer_sha256"] ==
            read(day/"bank/rust.json")["inputs"]["tokenizer"] and
            digest(src/"tokenizer.json") == tok and data["sequence"] == original["sequence"] == 512,
            "incompatible tokenizer or sequence")
    audit.audit(root)
    require(digest(src/"train.jsonl") == data["shards"][0]["sha256"], "changed command pack")
    checked = next(s for s in original["shards"] if s["split"] == "validation")
    require(digest(previous/checked["file"]) == checked["sha256"], "changed control validation")
    prompts = audit.load(src/"train.jsonl")
    cmd_targets = sum(sum(r["loss_mask"]) for r in prompts)
    lengths = allocation(cmd_targets, 30)
    rng = Random(1219)
    bank = cycle(day, "rust", "train", rng)
    samples = [("bash", r) for r in prompts]
    for i, length in enumerate(lengths):
        span = next(ids for ids, _ in bank if len(ids) >= length)
        start = rng.randrange(len(span) - length + 1)
        crop = row(f"rust-replay-{i}", span[start:start+length], False, False, rng, 512)
        samples.append(("rust", crop))
    rng.shuffle(samples)
    size = original["group_rows"]
    groups = original["groups"] + ["bash-dev"]
    valid = [(original["groups"][i//size], r)
             for i, r in enumerate(audit.load(previous/checked["file"]))]
    require(len(valid) == len(original["groups"])*size, "validation groups disagree")
    codec = Tokenizer.load(day/"tokenizer.json")
    dev = audit.load(root/"exercises/dev.jsonl")
    valid.extend(("bash-dev", pack.command_row(t, codec, 512)) for t in dev[:size])
    steps, extra = divmod(len(samples), 16)
    require(not extra and steps > 1, "partial batch")
    inputs = dict(control=digest(control), commands=digest(src/"dataset.json"),
                  rust=digest(day/"bank/rust-train.bin"), dev=digest(root/"exercises/dev.jsonl"),
                  validation=checked["sha256"], trainer=digest(trainer))
    with TemporaryDirectory(dir=dest.parent) as work:
        stage = Path(work)
        dataset = stage/"dataset"
        dataset.mkdir()
        validation = shard(dataset, "validation", "validation", valid, 512)
        train = shard(dataset, "train", "train", samples, 512)
        finish(day, dataset, [validation, train], 512, steps=steps, rows_per_update=16,
               groups=groups, group_rows=size, seed=1219, inputs=inputs)
        subprocess.run([trainer, "inspect", dataset], check=True)
        command = [str(trainer), "train", str(dest/"dataset"), str(dest/"run"),
                   "--model", "45m", "--seed", "42", "--steps", str(steps),
                   "--rows-per-update", "16", "--peak-lr", "1e-5",
                   "--schedule-targets", str(train["valid_tokens"]), "--cooldown-percent", "15",
                   "--validate-initial", "--validation-rows", str(len(valid)),
                   "--validation-group-rows", str(size), "--metrics", str(dest/"metrics.jsonl"),
                   "--checkpoint-steps", f"{steps//2},{steps}", "--init-from", str(parent)]
        recipe = dict(inputs=inputs, dataset=digest(dataset/"dataset.json"), argv=command,
                      parent=str(parent), parent_dataset=final["sha256"], groups=groups,
                      steps=steps, targets=train["targets"], rows=train["rows"])
        (stage/"plan.json").write_text(json.dumps(recipe, indent=2) + "\n")
        stage.rename(dest)
    print("Prepared only. Parent published:", (parent/"state.json").is_file())
    print(shlex.join(command))
    return recipe


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("store", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    prepare(args.store.resolve(), args.dest.resolve())
