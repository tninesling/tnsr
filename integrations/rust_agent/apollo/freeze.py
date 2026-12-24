"""Retire the old apollo-rs holdout. Freeze independent validation before packing."""
import argparse
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

from ..rl.checkpoint import weights
from ..contracts import ROUTER_SPLIT, digest, require
from ..day.bank import CHUNK
from ..day.dataset import GROUPS, GROUP_ROWS, SEQUENCE, cycle, row, shard

APOLLO = "github.com/apollographql/"
RETIRED = APOLLO + "apollo-rs"
BUCKETS = ("compiler", "parser", "router", "other_apollo", "deps")


def metadata(path):
    with path.open() as f:
        yield from map(json.loads, f)


def matrix(path):
    return np.memmap(path, dtype="<u2", mode="r").reshape((-1, CHUNK + 2))


def unpack(x):
    n = int(x[0])
    require(0 < n <= CHUNK and x[1] in (0, 1), "invalid bank record")
    return x[2:2+n].tolist(), bool(x[1])


def retained(info):
    return info["split"] == "validation" and info["family"] != RETIRED


def select(day):
    docs = list(metadata(day/"bank/rust.jsonl"))
    held = sorted({t["family"] for t in docs if retained(t)})
    require(RETIRED in {t["family"] for t in docs if t["split"] == "validation"},
            "expected original apollo-rs holdout")
    require(not set(held).intersection(t["family"] for t in docs if t["split"] == "train"),
            "prior family overlap")
    reserved = [i for t in docs if retained(t) and not t["family"].startswith(APOLLO)
                for i in range(t["first"], t["first"]+t["rows"])]
    rng = Random(18563)
    rng.shuffle(reserved)
    require(len(reserved) >= 2*GROUP_ROWS, "not enough non-Apollo validation spans")
    return held, reserved[:2*GROUP_ROWS]


def validation(day, indices):
    data = matrix(day/"bank/rust-validation.bin")
    rng = Random(18564)
    iterator = iter(indices)
    for group in GROUPS:
        rust = group in ("rust", "infill")
        stream = None if rust else cycle(day, group, "validation", rng)
        for i in range(GROUP_ROWS):
            tokens, end = unpack(data[next(iterator)]) if rust else next(stream)
            yield group, row(f"v2-{group}-{i}", tokens, end, group == "infill", rng)


def freeze(day, output):
    require(not output.exists(), "use a fresh split directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    held, indices = select(day)
    state = json.loads((day/"foundation/step-96000/state.json").read_bytes())
    require(state["tokenizer_sha256"] == digest(day/"tokenizer.json") and
            state["split_sha256"] == digest(ROUTER_SPLIT) and state["sequence"] == SEQUENCE,
            "incompatible foundation")
    require(digest(day/"rust.jsonl") ==
            json.loads((day/"bank/rust.json").read_bytes())["inputs"]["source"], "stale Rust bank")
    files = ["tokenizer.json", "rust.jsonl", "bank/rust.jsonl", str(weights(day/"foundation/step-96000").relative_to(day))]
    files.extend(f"bank/{name}-{split}.bin" for name in GROUPS[:-1]
                 for split in ("train", "validation"))
    with TemporaryDirectory(dir=output.parent) as folder:
        tmp = Path(folder)
        valid = shard(tmp, "validation", "validation", validation(day, indices), SEQUENCE)
        policy = dict(version=2, retired=[RETIRED], held=held, indices=indices,
                      validation=valid, router_split=digest(ROUTER_SPLIT),
                      inputs={k: digest(day/k) for k in files})
        (tmp/"policy.json").write_text(json.dumps(policy, indent=2)+"\n")
        tmp.rename(output)
    print("Frozen families", len(held), "policy", digest(output/"policy.json"))


def policy(day, folder):
    p = json.loads((folder/"policy.json").read_bytes())
    require(p["version"] == 2 and p["retired"] == [RETIRED]
            and p["router_split"] == digest(ROUTER_SPLIT)
            and digest(folder/"validation.jsonl") == p["validation"]["sha256"]
            and (p["held"], p["indices"]) == select(day), "split changed")
    for name, sha in p["inputs"].items():
        require(digest(day/name) == sha, f"changed prior file {name}")
    return p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=Path)
    parser.add_argument("output", type=Path)
    freeze(**vars(parser.parse_args()))
