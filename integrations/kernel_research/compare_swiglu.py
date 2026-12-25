"""Compare two swiglu_training_probe builds. No CUDA context unless --gpu."""
import argparse
import json
import math
import re
import statistics
import subprocess
import sys

# Include a partial final CTA, an odd hidden width, and aligned LM shapes.
SHAPES = [(257, 259), (512, 683), (4096, 683), (1024, 2048)]


def probe(binary, shape, args, extra=()):
    rows, width = shape
    cmd = [binary, "--rows", str(rows), "--width", str(width), *extra]
    if args.ptx or args.require_identical_ptx:
        cmd.append("--ptx")
    if args.gpu:
        cmd.append("--gpu")
    result = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE, timeout=180)
    records = [json.loads(line) for line in result.stdout.splitlines()]
    if len(records) != 1 + int(args.gpu):
        raise ValueError("unexpected number of probe records")
    info = records[0]
    if info["shape"] != list(shape) or info["elements"] != rows * width:
        raise ValueError("probe shape mismatch")
    if args.ptx or args.require_identical_ptx:
        if not re.fullmatch(r"[0-9a-f]{64}", info["ptx_sha256"]):
            raise ValueError("missing PTX digest")
    if "--generated" in extra and info["automatic_selection"] is not True:
        raise ValueError("generated route was not selected")
    if args.gpu:
        timing = records[1]
        if timing["qualified"] is not True:
            raise ValueError("GPU parity check failed")
        fused, = (r for r in timing["results"] if r["variant"] != "ordinary_primitive_fusion")
        samples = fused["samples_us"]
        if len(samples) < 2 or not all(math.isfinite(x) and x > 0 for x in samples):
            raise ValueError("invalid timing samples")
        info.update(median_us=statistics.median(samples), repeats=timing["repeats"],
                    samples=len(samples), preallocated_bytes=fused["preallocated_bytes"])
    return info


def compare(reference, candidate, args):
    if reference["abi"] != candidate["abi"]:
        raise ValueError("kernel parameter contract changed")
    record = dict(reference=reference, candidate=candidate, passed=True)
    if args.ptx or args.require_identical_ptx:
        identical = reference["ptx_sha256"] == candidate["ptx_sha256"]
        record.update(ptx_identical=identical, passed=identical or not args.require_identical_ptx)
    if args.gpu:
        if any(reference[k] != candidate[k] for k in ("repeats", "samples")):
            raise ValueError("inconsistent timing protocol")
        ratio = reference["median_us"] / candidate["median_us"]
        memory_ok = candidate["preallocated_bytes"] <= reference["preallocated_bytes"]
        record.update(throughput_ratio=ratio, preallocation_ok=memory_ok,
                      passed=record["passed"] and ratio >= 0.95 and memory_ok)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--candidate-arg", action="append", default=[], help="e.g. --candidate-arg=--generated")
    parser.add_argument("--ptx", action="store_true", help="record offline PTX identities")
    parser.add_argument("--require-identical-ptx", action="store_true")
    parser.add_argument("--gpu", action="store_true", help="also require parity and >= 95%% throughput")
    args = parser.parse_args()
    if any(arg.split("=")[0] in ("--gpu", "--rows", "--width", "--ptx", "--repeats", "--samples")
           for arg in args.candidate_arg):
        parser.error("device, shape and timing options must be shared")
    passed = True
    for i, shape in enumerate(SHAPES):
        try:
            # Alternate launch order without changing which result is the reference.
            cases = [(args.reference, ()), (args.candidate, args.candidate_arg)]
            results = {}
            for index in ((0, 1) if i % 2 == 0 else (1, 0)):
                binary, extra = cases[index]
                results[index] = probe(binary, shape, args, extra)
            record = compare(results[0], results[1], args)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
            print(json.dumps(dict(shape=shape, error=str(exc), passed=False)))
            return 1
        print(json.dumps(dict(shape=shape, gpu=args.gpu, **record)), flush=True)
        passed &= record["passed"]
    return int(not passed)


if __name__ == "__main__":
    sys.exit(main())
