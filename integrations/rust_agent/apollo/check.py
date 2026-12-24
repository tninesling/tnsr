"""Independently recover supervised targets and audit exposure before using CUDA."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from ..contracts import SPECIAL, digest, require
from .freeze import BUCKETS, matrix, metadata, policy, unpack
from .sampling import FOCUS, SEED, plan


def recover(row):
    tokens, mask = row["tokens"], row["loss_mask"]
    require(len(tokens) == 1025 and len(mask) == 1024 and tokens[0] == SPECIAL["bos"],
            "incorrect row dimensions")
    if tokens[1] != SPECIAL["fim_prefix"]:
        return None
    cut = tokens.index(SPECIAL["fim_suffix"])
    mid = tokens.index(SPECIAL["fim_middle"])
    end = tokens.index(SPECIAL["eos"])
    require(2 < cut < mid-1 < end and mask == [0]*mid+[1]*(end-mid)+[0]*(1024-end),
            "incorrect supervision boundary")
    original = tokens[2:cut]+tokens[mid+1:end]+tokens[cut+1:mid]
    return original, (cut-2, cut-2+end-mid-1)


def check(day, split, bank, dev, root, report=None):
    p = policy(day, split)
    config = json.loads((root/"dataset.json").read_bytes())
    require(config["inputs"]["dev"] == digest(dev)
            and config["inputs"]["policy"] == digest(split/"policy.json")
            and config["bank_sha256"] == digest(bank/"bank.json")
            and config["tokenizer_sha256"] == digest(root/"tokenizer.json") == p["inputs"]["tokenizer.json"]
            and config["provenance_sha256"] == digest(root/"provenance.jsonl") == digest(bank/"spans.jsonl")
            and config["shards"][0] == p["validation"]
            and digest(root/"validation.jsonl") == p["validation"]["sha256"]
            and digest(root/"train.jsonl") == config["shards"][1]["sha256"], "pack mismatch")
    spans = list(metadata(bank/"spans.jsonl"))
    data = matrix(bank/"rust.bin")
    require(len(spans) == len(data) and digest(bank/"rust.bin") ==
            json.loads((bank/"bank.json").read_bytes())["bank"], "source bank mismatch")
    seen, held = set(), set(p["held"])
    intervals = defaultdict(list)
    rows, totals, families, by_kind, unique = (Counter() for _ in range(5))
    prose = {k: matrix(day/"bank"/f"{k}-train.bin") for k in ("english","papers","school")}
    require(config["recipe"] in ("apollo-v2", "apollo-v3") and config["seed"] == SEED, "unsupported pack")
    legacy = config["recipe"] == "apollo-v2"
    expected = [None] * (8*config["steps"]) if legacy else plan(spans, **config["sampling"])
    exposure = defaultdict(Counter)
    for t in spans:
        exposure[t["family"]].update(available_spans=1, available_tokens=t["length"])
    for n, (row, spec) in enumerate(zip(metadata(root/"train.jsonl"), expected, strict=True)):
        index, bucket, position, *gap = row["id"].split("-")
        i = int(position)
        require(n == int(index), "row permutation changed")
        rows[bucket] += 1
        totals[bucket] += sum(row["loss_mask"])
        decoded = recover(row)
        if bucket in BUCKETS:
            require(0 <= i < len(spans) and (legacy or
                    (spec[1] == i and spec[0] == ("infill" if decoded else "causal"))), "wrong sampling order")
            info = spans[i]
            require(info["family"] not in held and info["bucket"] == bucket and info["split"] == "train", "invalid source")
            tokens, complete = unpack(data[i])
            group = exposure[info["family"]]
            group.update(targets=sum(row["loss_mask"]), source_exposures=len(tokens),
                         padding=row["tokens"].count(SPECIAL["pad"]))
            if decoded:
                original, (lo, hi) = decoded
                require(original == tokens and list(map(int, gap)) == [lo, hi-lo], "wrong span")
                require(all(hi <= a or b <= lo for a, b in intervals[i]), "reused infill targets")
                group["infill"] += 1
                intervals[i].append((lo, hi))
                continue
            require(i not in seen, "repeated causal Rust span")
            group.update(causal=1, distinct_tokens=len(tokens))
            seen.add(i)
            unique[bucket] += len(tokens)
            by_kind[info["kind"]] += len(tokens)
            if bucket == "deps":
                families[info["family"]] += 1
        else:
            require((legacy or spec[0] == bucket) and 0 <= i < len(prose[bucket]), "wrong prose allocation")
            tokens, complete = unpack(prose[bucket][i])
        length = len(tokens)
        require(not decoded and row["tokens"][1:length+1] == tokens
                and row["tokens"][length+1] == SPECIAL["eos"]
                and row["loss_mask"] == [1]*length+[int(complete)]+[0]*(1023-length),
                "invalid causal source or mask")
    require(all(i in seen for i in intervals), "unmatched infill")
    if legacy:
        require(max(families.values()) <= 1024 and 100*len(seen) == 60*rows.total(), "invalid historical v2 pack")
    elif config["sampling"]["profile"] == "broad":
        require(len(seen) == len(spans), "incomplete broad coverage")
    require(all(i in seen for i,t in enumerate(spans) if t["bucket"] in FOCUS), "lost focus rows")
    require(rows == config["exposure"]["rows"] and totals == config["exposure"]["targets"]
            and sum(rows.values()) == 8*config["steps"], "incorrect exposure totals")
    require(abs(100*len(seen) - 60*rows.total()) <= 240
            and 100*sum(map(len, intervals.values())) == 25*rows.total(), "wrong recipe")
    if report:
        with report.open("x") as output:
            print(json.dumps(dict(dataset=digest(root/"dataset.json"), families=exposure),
                             indent=2, sort_keys=True), file=output)
    return dict(dataset=digest(root/"dataset.json"), steps=config["steps"], rows=rows,
                targets=totals, distinct_span_tokens=unique, by_kind=by_kind,
                focus_gap_counts=Counter(len(intervals[i]) for i in seen if spans[i]["bucket"] in FOCUS),
                largest_dependency=families.most_common(1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("day", "split", "bank", "dev", "root"):
        p.add_argument(name, type=Path)
    p.add_argument("--report", type=Path)
    print(json.dumps(check(**vars(p.parse_args())), indent=2))
