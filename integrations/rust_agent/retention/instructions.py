"""Build the CPU-only, instruction-dependent version of the 512-position corpus."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from ..contracts import require
from . import compose, long_tasks
from .long_score import valid_body


# Alternative specs for the original parameter holdouts. No train template
# interpolation here: all 16 descriptions are independently written.
DEV = {
    "longest_band": "What is the largest block of adjacent samples all in [{a}, {h}]? Give its length.",
    "count_alarms": "Count trips of a switch initially off. A reading >= {h} turns it on, one <= {a} turns it off. Count only off-to-on transitions.",
    "first_window": "Slide a {b}-sample window along the input. Where does its sum first reach or exceed {product}? Use the zero-based left endpoint or the input length.",
    "closest_index": "I need the first index minimizing distance to {a}. If empty or the minimum is over {b}, give the length.",
    "distinct_buckets": "Drop everything smaller than {a}. Count occupied bins if the bin number is the nonnegative residue modulo {b}.",
    "exact_runs": "How many unbroken groups above {a} have length {b}? A group ends at a value <= {a} or at end of input.",
    "latest_valid": "Read backwards through at most {look} slots. Return the first nonempty value you see, defaulting to {a}.",
    "count_jumps": "Compare neighboring slots only when both have readings. Count rises of {b} or more whose left reading is not below {a}.",
    "first_valid_run": "Missing values and readings below {a} reset the run. Return the zero-based start of the first run reaching length {b}, or the input length.",
    "peak_value": "After excluding holes and numbers outside [{a}, {h}], what is the largest remaining number? Use i32::MIN if there isn't one.",
    "balanced_bytes": "Byte {a} increments depth and {h} decrements it. Other bytes do nothing. Starting at zero, does depth stay nonnegative and finish at zero?",
    "payload_bytes": "Switch counting on at byte {a} and off at {h}, initially off. Return the number of other bytes seen while on.",
    "cooldown_count": "Scan left to right. Every time a byte reaches or exceeds {a}, score one point and jump past the following {b} bytes. Return the score.",
    "weighted_total": "Multiply slot one by 1, slot two by 2 and so on, then add. Cap each input at {h} and floor it at {a} before multiplication.",
    "peak_count": "Join the ends into a circle. Count values of at least {a} that beat both adjacent values by {b} or more.",
    "pair_count": "Choose two different slots without regard to order. How many choices give a total between {a} and {h}, endpoints included?",
}


def make_splits():
    rng = Random(8128)
    splits = long_tasks.make_splits()
    for split, rows in splits.items():
        for t in rows:
            t["domain"] = "algorithm"
            t["prefix"] = t["prefix"].replace(f"fn {t['name']}(", "fn solve(")
            t["name"] = "solve"
            if split == "dev":
                a, b = t["pair"]
                t["prompt"] = DEV[t["family"]].format(a=a, b=b, h=a+b, product=a*b, look=b+1)
        rows.extend(compose.generate(split, rng))
        rng.shuffle(rows)
    return splits


def check_group(rows, size):
    """Each distinct instruction must change behavior on a common test input."""
    require(len(rows) == size, "incomplete contrast group")
    inputs = [arg for arg, _ in rows[0]["checks"]]
    outputs = set()
    for row in rows:
        require([arg for arg, _ in row["checks"]] == inputs, "unmatched check inputs")
        vector = tuple(value for _, value in row["checks"])
        require(len(set(vector)) > 1 and vector not in outputs, "weak or indistinguishable checks")
        outputs.add(vector)


def signature_baseline(train, dev):
    """Predict a task family from the function header alone, breaking ties lexically."""
    votes = defaultdict(Counter)
    for row in train:
        votes[row["prefix"]][row["family"]] += 1
    guess = {p: min(c, key=lambda name: (-c[name], name)) for p, c in votes.items()}
    return sum(guess.get(row["prefix"]) == row["family"] for row in dev)


def audit(splits):
    seen = set()
    ids = set()
    info = {}
    families = {}
    for split, rows in splits.items():
        groups = defaultdict(list)
        families[split] = set()
        for t in rows:
            require(t["split"] == split and t["id"] not in ids, "wrong split or repeated id")
            ids.add(t["id"])
            require(t["name"] == "solve" and t["prefix"].startswith("pub const fn solve("),
                    "function name reveals the family")
            prompt = (t["prefix"], t["prompt"], t["suffix"])
            require(prompt not in seen, "duplicate model input")
            seen.add(prompt)
            require(valid_body(t["answer"]), f"scorer rejects {t['id']}")
            families[split].add(t["family"])
            if t["domain"] != "algorithm":
                reserved = (t["condition"], t["action"]) in compose.RESERVED
                require(reserved == (split == "test"), "held-out combination in wrong split")
                groups[t["prefix"], tuple(t["pair"])].append(t)
        for group in groups.values():
            check_group(group, 8 if split == "test" else 56)
        info[split] = dict(contrast_groups=len(groups), families=len(families[split]),
                           domains=Counter(t["domain"] for t in rows))
    require(families["dev"] == families["train"] and families["test"].isdisjoint(families["train"]),
            "family partition changed")
    info["signature_only_dev_correct"] = signature_baseline(splits["train"], splits["dev"])
    return info


def prepare(prior, out):
    require(not out.exists(), "choose a new output directory")
    splits = make_splits()
    report = audit(splits)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        bank = Path(temp) / "bank"
        long_tasks.write_bank(prior, bank, splits)
        (bank / "audit.json").write_text(json.dumps(report, indent=2)+"\n")
        bank.rename(out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("out", type=Path)
    prepare(**vars(parser.parse_args()))
