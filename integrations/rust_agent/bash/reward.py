"""Read-only Bash reward on two synthetic filesystems. No process execution."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

from ..contracts import SPECIAL, Tokenizer, digest, require
from . import pack, simulate, verify
from .exercises import generate


def render(task, codec):
    ids = [SPECIAL["bos"], SPECIAL["user"], *codec.encode(task["prompt"].encode()),
           SPECIAL["assistant"], SPECIAL["tool_call"]]
    return dict(version=1, id=task["id"], prompt_ids=ids,
                max_new_tokens=128, stop_ids=[SPECIAL["eos"]])


def load(root, split, tokenizer):
    """Reproduce verified fixtures and the training-only reservation before sampling."""
    require(split in ("train", "dev"), "test set is sealed")
    root = Path(root)
    folder = root/"commands-512"
    report = root/"reports/verification.json"
    manifest = folder/"dataset.json"
    info = json.loads(manifest.read_bytes())
    checks = json.loads(report.read_bytes())
    require(info["verification_sha256"] == digest(report) and
            checks["script"] == digest(verify.__file__) and
            info["tokenizer_sha256"] == digest(tokenizer), "changed verifier or tokenizer")
    codec = Tokenizer.load(tokenizer)
    reserved = folder/"reward-ids.json"
    shard, = info["shards"]
    require(info["reward_ids_sha256"] == digest(reserved) and
            shard["split"] == "train" and shard["sha256"] == digest(folder/"train.jsonl"),
            "changed training bank")
    for suffix in (".jsonl", ".hidden.jsonl"):
        name = split + suffix
        require(digest(root/"exercises"/name) == checks["inputs"][name], "changed fixtures")
    # The evidence digest covers both fixture files and the actual SFT split.
    evidence = {"manifest": digest(manifest), "split": split,
                "scripts": [digest(p) for p in (__file__, simulate.__file__, pack.__file__,
                                                 generate.__file__, verify.__file__)]}
    fingerprint = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
    fixtures = {t["id"]: (t, h) for t, h in generate.records(split)}
    disk = list(verify.read_pairs(root/"exercises", split))
    require(len(disk) == len(fixtures) == checks["splits"][split]["rows"] and
            {t["id"]: (t, h) for t, h in disk} == fixtures, "fixture provenance mismatch")
    if split == "train":
        demos, ids = pack.partition([t for t, _ in disk])
        require(ids == json.loads(reserved.read_bytes()) and len(ids) == 320,
                "unexpected reward reservation")
        with (folder/"train.jsonl").open() as f:
            for t, row in zip(demos, map(json.loads, f), strict=True):
                require(row == pack.command_row(t, codec, info["sequence"]), "SFT overlap or mismatch")
        # Give each set of 20 prompts one example from each training template.
        by_task = defaultdict(list)
        for key in ids:
            by_task[fixtures[key][0]["task"]].append(key)
        rng = random.Random(1219)
        ids = []
        for block in zip(*by_task.values(), strict=True):
            ordered = list(block)
            rng.shuffle(ordered)
            ids.extend(ordered)
    else:
        ids = [t["id"] for t, _ in disk]
    tasks = []
    for key in ids:
        t, h = fixtures[key]
        require(t["stdout"] != h["stdout"], "unchanged counterfactual")
        tasks.append(dict(id=key, split=split, family=t["family"], prompt=t["prompt"],
                          level=1 if t["variant"] == "shared" else 2,
                          cases=[(f["files"], f["stdout"]) for f in (t, h)]))
    return tasks, fingerprint


def status(task, edit):
    require(type(edit) is str and len(task["cases"]) == 2, "invalid command or fixtures")
    if not edit.strip() or not edit.isprintable():
        return "invalid"
    results = []
    for files, expected in task["cases"]:
        try:
            results.append(simulate.simulate(files, edit) == expected)
        except simulate.Unsupported:
            return "unsupported"
    if not results[0]:
        return "wrong"
    return "pass" if results[1] else "public"


def score_batch(items, workers=1):
    require(1 <= workers <= 8, "invalid worker count")
    scores = []
    for task, edit in items:
        outcome = status(task, edit)
        passed = outcome == "pass"
        scores.append(dict(status=outcome, hidden_pass=passed, public_pass=outcome in ("public", "pass"),
                           reward=float(passed), shaped_reward=float(passed)))
    return scores
