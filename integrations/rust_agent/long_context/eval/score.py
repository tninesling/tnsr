"""Four-way ranking, counterfactual consistency and paired distance penalties."""
from collections import defaultdict
import json
import math
import subprocess

from ...checkpoints import model_digest
from ...contracts import digest, require
from . import BANDS, CHOICES, LENGTHS, line


def read_panel(panel, lengths):
    info = json.loads((panel / "panel.json").read_bytes())
    files = {"requests.jsonl", "labels.jsonl", "tokenizer.json"}
    require(info["version"] == 1 and set(info["files"]) == files, "unsupported panel")
    for name in files:
        require(digest(panel / name) == info["files"][name], f"changed panel file {name}")
    require(lengths and set(lengths) <= set(LENGTHS), "invalid evaluation lengths")
    requests, labels = [], {}
    with (panel / "requests.jsonl").open() as rf, (panel / "labels.jsonl").open() as lf:
        for request, label in zip(map(json.loads, rf), map(json.loads, lf), strict=True):
            n = label["sequence"]
            if n not in lengths:
                continue
            uid = label["id"]
            require(request["id"] == uid and uid not in labels and request["version"] == 1
                    and len(request["prompt_ids"]) == n - 1
                    and len(request["candidate_ids"]) == len(set(request["candidate_ids"])) == 4
                    and label["target"] in range(4), "invalid panel row")
            labels[uid] = label
            requests.append(request)
    cells = {(r["sequence"], r["kind"], r["band"], r["item"], r["variant"]) for r in labels.values()}
    expected = {(n, k, b, i, v) for n in lengths for k in CHOICES for b in BANDS
                for i in range(4) for v in range(2)}
    require(cells == expected and len(labels) == len(expected), "unbalanced evaluation panel")
    return requests, labels


def score(labels, replies):
    seen = set()
    pairs = defaultdict(list)
    for reply in replies:
        require(isinstance(reply, dict) and set(reply) == {"version", "id", "log_probs"}
                and type(reply["version"]) is int and reply["version"] == 1, "invalid reply")
        uid = reply["id"]
        require(isinstance(uid, str) and uid in labels and uid not in seen, "unexpected reply ID")
        seen.add(uid)
        logits = reply["log_probs"]
        require(isinstance(logits, list) and len(logits) == 4
                and all(type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in logits)
                and sum(map(math.exp, logits)) <= 1.000001, "invalid candidate probabilities")
        label = labels[uid]
        index = label["target"]
        margin = logits[index] - max(x for j, x in enumerate(logits) if j != index)
        key = label["sequence"], label["kind"], label["band"], label["item"]
        pairs[key].append((margin, -logits[index]))
    require(labels and seen == set(labels), "missing replies")
    result = {}
    for n in sorted({key[0] for key in pairs}):
        by_kind = {}
        for kind in (*CHOICES, "all"):
            by_band = {}
            passed = {}
            for band in BANDS:
                group = {(k, i): values for (seq, k, b, i), values in pairs.items()
                         if n == seq and b == band and kind in (k, "all")}
                require(group and all(len(p) == 2 for p in group.values()), "incomplete pairs")
                margins, nll = zip(*(item for pair in group.values() for item in pair))
                passed[band] = {i for i, pair in group.items() if all(m > 0 for m, _ in pair)}
                by_band[band] = dict(cases=len(nll), accuracy=sum(m > 0 for m in margins)/len(nll),
                                     pairs=len(group), both_correct=len(passed[band]),
                                     paired_accuracy=len(passed[band])/len(group),
                                     mean_target_nll=sum(nll)/len(nll),
                                     mean_margin=sum(margins)/len(nll))
            by_band["near_only_pairs"] = len(passed["near"] - passed["far"])
            by_band["far_only_pairs"] = len(passed["far"] - passed["near"])
            by_kind[kind] = by_band
        result[str(n)] = by_kind
    return result


def run(panel, trainer, checkpoint, output, sequence=None, timeout=7200):
    require(not output.exists(), "result already exists")
    state = json.loads((checkpoint / "state.json").read_bytes())
    tokenizer = panel / "tokenizer.json"
    require(state["tokenizer_sha256"] == digest(tokenizer), "tokenizer mismatch")
    lengths = sequence or [n for n in LENGTHS if n <= state["sequence"]]
    require(lengths and max(lengths) <= state["sequence"], "checkpoint context too short")
    requests, labels = read_panel(panel, lengths)
    weight_hash = model_digest(checkpoint)
    command = [trainer.resolve(), "score-next", checkpoint, tokenizer]
    result = subprocess.run(command, input="".join(map(line, requests)), text=True,
                            check=True, stdout=subprocess.PIPE, timeout=timeout)
    replies = list(map(json.loads, result.stdout.splitlines()))
    metrics = score(labels, replies)
    report = dict(version=1, panel_sha256=digest(panel / "panel.json"),
                  trainer_sha256=digest(trainer), model_sha256=weight_hash,
                  checkpoint=str(checkpoint), metrics=metrics, replies=replies)
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    return metrics
