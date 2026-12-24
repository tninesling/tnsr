"""One isolated CUDA GRPO trial on disjoint training pairs from the curriculum."""
import argparse
import json
from pathlib import Path
import subprocess

from ..contracts import digest, require
from .checkpoint import weights
from .curriculum import TRAIN_PAIRS
from .overnight import gpu_guard, read
from .problems import tasks


def collect(root, checkpoint, tokenizer, decoder, step):
    allowed = {t["id"]: t["family"] for t in list(tasks("train"))[12*TRAIN_PAIRS:]}
    groups = {}
    model = digest(weights(checkpoint))
    for level in (1, 2):
        batch = root/f"policy-{step}-{level}"
        report = read(batch/"report.json")
        require(report["split"]=="train" and report["offset"] == TRAIN_PAIRS*3
                and report["level"] == level and report["model_sha256"] == model
                and report["tokenizer_sha256"] == digest(tokenizer)
                and report["decoder_sha256"] == digest(decoder), "stale rollout")
        if not report["eligible_updates"]:
            continue
        require(report["groups_sha256"] == digest(batch/"groups.jsonl"), "changed groups")
        for record in map(json.loads, (batch/"groups.jsonl").read_bytes().splitlines()):
            key = record["id"]
            require(key in allowed and key not in groups and
                    {x["reward"] for x in record["candidates"]} == {0.,1.}, "invalid group")
            groups[key] = record
    require(len({allowed[k] for k in groups}) >= 2, "insufficient reward variation")
    return groups


def trial(night, trainer, decoder, step):
    root = night/"followup"
    parent = root/"targeted"/f"step-{step}"
    tok = night.parent/"runs/rust-day/tokenizer.json"
    groups = collect(root, parent, tok, decoder, step)
    gpu_guard()
    path = root/f"policy-{step}.jsonl"
    with path.open("x") as stream:
        for record in groups.values():
            print(json.dumps(record, allow_nan=False), file=stream)
    out = root/f"grpo-{step}"
    subprocess.run([trainer, "grpo", parent, tok, path, out, "--lr", "1e-6",
                    "--epochs", "2", "--cuda"], check=True)
    state = read(out/"state.json")
    require(state["schedule"]["parent_weights_sha256"] == digest(weights(parent))
            and state["dataset_sha256"] == digest(path), "wrong parent or batch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("night", "trainer", "decoder"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--step", type=int, default=64)
    trial(**vars(parser.parse_args()))
