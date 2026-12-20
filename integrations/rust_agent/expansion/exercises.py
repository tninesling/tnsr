"""Prepare synthetic training tasks without using any evaluation prompts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json
import os
from pathlib import Path
from random import Random
import subprocess
from tempfile import TemporaryDirectory

from ..contracts import digest, require
from ..evaluation.runner import Checker
from . import exercises_scalar, exercises_slice

SEED = 451219
PER_FAMILY = 1000
BATCH = 192


def variants(a, b, changed, style, kind):
    yield from exercises_scalar.cases(a, b, changed, style)
    yield from exercises_slice.cases(a, b, changed, style, kind)


def as_rust(arg, value):
    if arg.startswith("xs:"):
        return "&" + str(value)
    if "Option" in arg:
        return "None" if value is None else f"Some({value})"
    return str(value)


def generate(count=PER_FAMILY):
    """Keep a parameter tuple entirely within either pairs or standalone tasks."""
    rng = Random(SEED)
    # The pilot's coefficients end at 27. Keep the upper value above the
    # reserved evaluation range as well, without opening any evaluation data.
    params = [(a, b) for a in range(2, 28) for b in range(68, 168)]
    rng.shuffle(params)
    require(0 < count <= len(params) // 2, "too many parameter tuples")
    for idx, (a, b) in enumerate(params[:2 * count]):
        paired = idx % 2 == 0
        style, kind = rng.randrange(4), rng.randrange(5)
        options = zip(variants(a, b, False, style, kind),
                      variants(a, b, True, style, kind), strict=True)
        for choices in options:
            outputs = []
            rows = []
            for j, (family, arg, result, prompt, body, oracle, samples) in enumerate(choices):
                key = f"ex19-{family}-{a}-{b}"
                row = dict(id=f"{key}-{j}", family=family,
                           signature=f"pub const fn solve({arg}) -> {result}",
                           prompt=prompt + " Return only the missing Rust body.", answer=body)
                if paired:
                    row["pair_id"] = key
                checks = [(as_rust(arg, v), str(oracle(v)).lower()) for v in samples]
                require(len(dict(checks)) == len(samples), f"duplicate probe in {key}")
                outputs.append([v for _, v in checks])
                require(len(set(outputs[-1])) > 1, f"constant responses in {key}")
                rows.append((row, checks))
            require(rows[0][0]["signature"] == rows[1][0]["signature"]
                    and rows[0][0]["family"] == rows[1][0]["family"]
                    and [arg for arg, _ in rows[0][1]] == [arg for arg, _ in rows[1][1]]
                    and outputs[0] != outputs[1], f"undistinguished change in {key}")
            if paired:
                yield from rows
            else:
                yield rng.choice(rows)


def source(row, checks):
    assertions = " && ".join(f"solve({arg}) == {result}" for arg, result in checks)
    return (f"const _: () = {{\n{row['signature']} {{\n{row['answer']}\n}}\n"
            f"assert!({assertions});\n}};\n")


def start_checker():
    global checker
    checker = Checker(True, 30)


def verify(batch):
    program = "".join(source(row, checks) for row, checks in batch)
    outcome, errors = checker._compile(program)
    require(outcome == "ok", f"{batch[0][0]['id']}..{batch[-1][0]['id']}: {outcome} {errors}")
    return sum(len(checks) for _, checks in batch)


def batches(rows):
    while part := list(islice(rows, BATCH)):
        yield part


def prepare(output, count=PER_FAMILY):
    require(not output.exists(), "choose a new output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)
        data = path / "train.jsonl"
        seen = {field: set() for field in ("id", "prompt", "answer")}
        families = Counter()
        paired = Counter()
        probes = 0
        with ProcessPoolExecutor(max_workers=2, initializer=start_checker) as pool, \
                data.open("x") as stream:
            pending = []
            for batch in batches(generate(count)):
                pending.append(pool.submit(verify, batch))
                if len(pending) > 4:
                    probes += pending.pop(0).result()
                for row, _ in batch:
                    for field, keys in seen.items():
                        key = "".join(row[field].split())
                        require(key not in keys, f"duplicate {field} in {row['id']}")
                        keys.add(key)
                    if "pair_id" in row:
                        paired[row["pair_id"]] += 1
                    families[row["family"]] += 1
                    stream.write(json.dumps(row) + "\n")
                if len(seen["id"]) % (20 * BATCH) == 0:
                    print("Submitted", len(seen["id"]), "rows", flush=True)
            probes += sum(job.result() for job in pending)

        require(len(families) == 20 and set(families.values()) == {3 * count}, "balance")
        require(len(paired) == 20 * count and set(paired.values()) == {2}, "missing pair")
        metadata = dict(
            version=1, seed=SEED, permitted_use="local-training", split="train",
            source="Deterministic English templates with generated Rust reference bodies.",
            generator={name: digest(Path(__file__).with_name(name)) for name in
                       ("exercises.py", "exercises_scalar.py", "exercises_slice.py")},
            rustc=subprocess.check_output(["rustc", "-V"], text=True).strip(),
            rows=len(seen["id"]), standalone=20 * count, pairs=len(paired),
            families=families, train_sha256=digest(data), probes=probes,
            validation="All reference functions checked against host oracles with sandboxed Rust "
                       "constant assertions. Paired requirements have distinguishing inputs.",
            limits="Finite probes only. Generated language uses four wording styles per family "
                   "with parameter substitutions. No external or evaluation data used.",
        )
        (path / "report.json").write_text(json.dumps(metadata, indent=2) + "\n")
        path.rename(output)
        print(output, metadata["rows"], probes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    prepare(args.output)
