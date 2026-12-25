"""Run a tiny disposable CUDA restart check with synthetic data only."""
import argparse
import struct
import json
import math
from pathlib import Path
import subprocess
import tempfile

from .evaluation.harness import render
from .rl.checkpoint import archive, tensors
from .contracts import ROUTER_SPLIT, SPECIAL, Tokenizer, digest, require, validate_row


def synthetic(root):
    # Deterministic 512-entry vocabulary. Preserve boundary and merge tokens.
    codec = Tokenizer([[i, i] for i in range(244)])
    codec.save(root / "tokenizer.json")
    shards = []
    for split, n in [("train", 4), ("validation", 1)]:
        path = root / f"{split}.jsonl"
        valid = 0
        with path.open("w", encoding="utf-8") as out:
            for i in range(n):
                content = [97+i, 38, 41, 268+i] * (i+1) if split == "train" else [77, 40, 41, 300]
                tokens = [SPECIAL["bos"], *content, SPECIAL["eos"]]
                starts = [0]
                if i % 2:
                    starts.append(len(tokens))
                    tokens.extend([SPECIAL["bos"], 79, 36, SPECIAL["eos"]])
                tokens += [SPECIAL["pad"]] * (65-len(tokens))
                mask = [int(j > 0 and t not in (SPECIAL["bos"], SPECIAL["pad"]))
                        for j, t in enumerate(tokens[1:])]
                row = dict(version=1, id=f"{split}-{i}", tokens=tokens, starts=starts, loss_mask=mask)
                valid += validate_row(row, 64, codec.vocab_size)
                print(json.dumps(row), file=out)
        shards.append(dict(split=split, rows=n, valid_tokens=valid, file=path.name,
                           sha256=digest(path)))
    obj = dict(version=1, sequence=64, vocab_size=codec.vocab_size, shards=shards,
               split_sha256=digest(ROUTER_SPLIT), tokenizer_sha256=digest(root / "tokenizer.json"))
    (root / "dataset.json").write_text(json.dumps(obj), encoding="utf-8")


def compare_restart(left, right):
    # The optimizer checksum (and consequently the bundle identity) can differ
    # within the existing CUDA tolerance. Still verify both descriptors in full.
    reference, resumed = archive(left), archive(right)
    for part in ("model.safetensors", "state.json", "config.json"):
        require(reference[part] == resumed[part], f"restart changed {part}")
    descriptors = []
    for path in (left, right):
        desc = json.loads((path / "checkpoint.json").read_bytes())
        require(desc["application"] == "rust-lm" and desc["kind"] == "training",
                "expected complete Rust LM training checkpoint")
        del desc["files"]["optimizer.safetensors"]["sha256"]
        descriptors.append(desc)
    require(descriptors[0] == descriptors[1], "restart changed training layout")
    (header, a), (other, b) = (tensors(p / "optimizer.safetensors") for p in (left, right))
    require(header == other and all(t["dtype"] == "F32" for t in header.values()),
            "unexpected Adam moment layout")
    errors = [abs(x-y) for (x,), (y,) in zip(struct.iter_unpack("<f", a),
                                             struct.iter_unpack("<f", b), strict=True) if x != y]
    require(all(math.isfinite(e) and e <= 1e-9 for e in errors), "optimizer drift")
    print(f"Adam moments differing={len(errors)} max_abs={max(errors, default=0):.3g}")


def check_fp8_resume(metrics):
    # One layer, five block projections and one tied vocabulary projection.
    plan, = metrics[1]["execution_plans"]
    fp8 = plan["fp8"]
    require(plan["sequence"] == 64 and plan["native_fp8"] and plan["autotune_matmuls"]
            and all(fp8[key] == 6 for key in ("forward", "input_gradient", "weight_gradient"))
            and fp8["weight_cache_bytes"] > 0, "incomplete FP8 training plan")
    # Two packed rows expand to three microbatches. Neither validation
    # populates the cache or advances the complete-execution counters.
    counts = [(r["fp8_weight_cache_hits"], r["fp8_weight_cache_misses"]) for r in metrics]
    require(counts == [(0, 0), (2, 1), (0, 0)], f"unexpected FP8 cache counters {counts}")


def qualify(binary, root, native_fp8=False):
    synthetic(root)
    precision = ["--native-fp8", "--forward-only-validation"] if native_fp8 else []
    # The continuous reference uses no cache. Enable reuse only on restart.
    reuse = ["--fp8-weight-cache", "--autotune-matmuls"] if native_fp8 else []

    def run(*args, request=None, error=None):
        p = subprocess.run([binary, *args], text=True, input=request, capture_output=True, timeout=120)
        if error is None:
            require(p.returncode == 0, f"exit {p.returncode} {p.stderr}")
        else:
            require(p.returncode == 1 and error in p.stderr, f"expected {error}, got {p.stderr}")
        return p.stdout

    print(run("inspect", root), end="")
    full, restart = root / "full", root / "restart"
    train = ["train", root, full, "--steps", "2", "--rows-per-update", "2", "--interval", "1"]
    original = run(*train, "--async-checkpoint", *precision)
    print(original, end="")
    resume = ["train", root, restart, "--steps", "1", "--rows-per-update", "2",
              "--resume", full / "step-1", *precision, *reuse]
    log = root / "resume.jsonl"
    resumed = run(*resume, "--validate-initial", "--metrics", log)
    require(resumed.startswith("validation_targets=") and original.endswith(resumed),
            "validation, loss or norm mismatch")
    metrics = list(map(json.loads, log.read_bytes().splitlines()))
    require([(r["split"], r["step"], r["causal_targets"]) for r in metrics]
            == [("validation", 1, 4), ("train", 2, 31), ("validation", 2, 4)],
            "wrong validation or training counters")
    if native_fp8:
        check_fp8_resume(metrics)
    compare_restart(full / "step-2", restart / "step-2")
    print("Restart passed with matching weights and Adam moments within 1e-9.")
    task = dict(id="smoke", prompt="Return x", prefix="fn id(x:i32)->i32 {", suffix="}",
                max_new_tokens=1)
    codec = Tokenizer.load(root / "tokenizer.json")
    req = render(task, codec)
    answer = json.loads(run("generate", restart / "step-2", root / "tokenizer.json",
                            request=json.dumps(req)+"\n"))
    require(answer["id"] == req["id"] and answer["version"] == 1
            and len(answer["generated_ids"]) <= 1
            and all(type(i) is int and 0 <= i < codec.vocab_size and i not in req["stop_ids"]
                    for i in answer["generated_ids"]), "generator protocol mismatch")
    run(*resume, "--seed", "7", error="resume configuration or data mismatch")
    # Starting a new stage carries the weights only. The original step-one
    # validation must equal the new initial one, with a fresh cursor.
    new_log = root / "fresh.jsonl"
    run("train", root, root / "fresh", "--steps", "1", "--rows-per-update", "1",
        "--init-from", full / "step-1", "--validate-initial", "--metrics", new_log, *precision)
    fresh = list(map(json.loads, new_log.read_bytes().splitlines()))
    first_row = json.loads((root / "train.jsonl").read_bytes().splitlines()[0])
    require(fresh[0]["step"] == 0 and fresh[1]["step"] == 1
            and fresh[1]["valid_tokens"] == sum(first_row["loss_mask"])
            and math.isclose(fresh[0]["loss"], metrics[0]["loss"], abs_tol=1e-6),
            "new stage did not preserve weights and reset the training cursor")
    timed = root / "timed"
    timed_log = root / "timed.jsonl"
    run("train", root, timed, "--steps", "1", "--rows-per-update", "2",
        "--checkpoint-seconds", "60", "--metrics", timed_log)
    initial_time = json.loads((timed / "step-1/state.json").read_bytes())["training_seconds"]
    run("train", root, timed, "--steps", "1", "--rows-per-update", "2",
        "--checkpoint-seconds", "60", "--resume", timed / "step-1", "--metrics", root / "next.jsonl")
    final_time = json.loads((timed / "step-2/state.json").read_bytes())["training_seconds"]
    elapsed = sum(row["seconds"] for path in [timed_log, root / "next.jsonl"]
                  for row in map(json.loads, path.read_bytes().splitlines()) if row["split"] == "train")
    require(0 < initial_time < final_time and math.isclose(final_time, elapsed),
            "timed resume lost training time or counted validation")
    print("Cumulative training time preserved on resume.")
    with (root / "train.jsonl").open("a") as f:
        f.write("\n")
    run("inspect", root, error="shard digest mismatch")
    print("Generation, incompatible resume and shard corruption checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--native-fp8", action="store_true",
                        help="compare uncached FP8 with a cached FP8 restart on SM89+")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        qualify(args.binary.resolve(), Path(temp), args.native_fp8)
