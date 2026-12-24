"""Plan and validate the 45M single-GPU long-context experiment."""

import math
import re
from statistics import median

from ...contracts import require

ORACLE = ("ptx::mixed::attention_training_online::streaming::tests::"
          "streaming_window_forward_and_gradients_match_independent_oracle")
BUILD = ["cargo", "test", "--offline", "--locked", "-p", "tnsr-cuda", "--features", "cuda",
         "--lib", "--no-run", "--message-format=json"]
ORACLE_ARGS = [ORACLE, "--exact", "--test-threads=1", "--format=pretty"]
WARMUP = 2
STEPS = 12


def matrix(probe):
    cases = []
    for length in (1024, 2048, 4096, 8192):
        for variant in ("dense", "replay", "hybrid", "both"):
            local = variant in ("hybrid", "both")
            checkpoint = variant in ("replay", "both")
            args = [str(probe), str(length), "--model", "45m", "--streaming-swiglu",
                    "--steps", str(STEPS)]
            if local:
                args.extend(["--window", "512", "--global-every", "4"])
            if checkpoint:
                args.append("--checkpoint-ffn")
            baseline = "hybrid" if local else "dense"
            cases.append(dict(name=f"{length}-{variant}", sequence=length, variant=variant,
                              local_pairs=9 if local else 0, argv=args,
                              compare_to=f"{length}-{baseline}" if checkpoint else None))
    return dict(version=1, model="45m", steps=STEPS, warmup=WARMUP, cases=cases,
                oracle=dict(build=BUILD, args=ORACLE_ARGS, env={"TNSR_REQUIRE_CUDA": "1"}))


def verify_oracle(output):
    require(f"test {ORACLE} ... ok" in output.splitlines() and
            re.search(r"^test result: ok\. 1 passed; 0 failed; 0 ignored;", output, re.M),
            "CUDA oracle was absent, skipped, or failed")


def summarize(output, case):
    require(not re.search(r"out of memory|CUDA_ERROR_OUT_OF_MEMORY", output, re.I),
            "allocation failure in probe")
    rows = [dict(pair.split("=", 1) for pair in line.split() if "=" in pair)
            for line in output.splitlines()]
    rows = [row for row in rows if row]
    header = {k: v for row in rows if "step" not in row for k, v in row.items()}
    require(int(header["parameters"]) == case.get("parameters", 44_577_280) and
            int(header["sequence"]) == case["sequence"], "wrong probe model or context")
    require(int(header["streaming_pairs"]) == int(header["swiglu_pairs"]) == case.get("layers", 12),
            "incomplete attention or SwiGLU fusion")
    if case["compare_to"]:
        require(int(header["recomputed_nodes"]) > 0 and int(header["redirected_edges"]) > 0,
                "missing activation recomputation")
    else:
        require("recomputed_nodes" not in header, "unexpected recomputation")
    setup = float(header["setup_s"])
    require(math.isfinite(setup) and setup >= 0, "invalid setup time")
    steps = [r for r in rows if "step" in r]
    require([int(r["step"]) for r in steps] == list(range(1, STEPS+1)), "missing updates")
    trajectory, speeds = [], []
    used, reserved = 0, 0
    for row in steps:
        loss, norm, elapsed = map(float, (row["loss"], row["grad_norm"], row["seconds"]))
        require(all(math.isfinite(x) and x > 0 for x in (loss, norm, elapsed)),
                f"invalid metrics at step {row['step']}")
        speed = case["sequence"] / elapsed
        require(math.isclose(float(row["tokens_per_s"]), speed, abs_tol=1, rel_tol=1e-5),
                "inconsistent throughput")
        high, capacity = int(row["pool_used_high_mib"]), int(row["pool_reserved_high_mib"])
        require(0 < high <= capacity, "invalid memory high-water marks")
        used, reserved = max(used, high), max(reserved, capacity)
        speeds.append(speed)
        trajectory.append(dict(loss=loss, grad_norm=norm))
    return dict(setup_s=setup, trajectory=trajectory, pool_used_mib=used,
                pool_reserved_mib=reserved, median_tokens_per_s=median(speeds[WARMUP:]),
                streaming_pairs=int(header["streaming_pairs"]), swiglu_pairs=int(header["swiglu_pairs"]))


def compare(actual, baseline):
    """Fail even for a warmup mismatch at the probe's printed precision."""
    for step, (a, b) in enumerate(zip(actual["trajectory"], baseline["trajectory"], strict=True), 1):
        for key in ("loss", "grad_norm"):
            require(a[key] == b[key], f"checkpoint {key} mismatch at {step}: {a[key]} vs {b[key]}")
    return dict(parity="matched_printed_precision",
                throughput_ratio=actual["median_tokens_per_s"] / baseline["median_tokens_per_s"],
                saved_pool_mib=baseline["pool_reserved_mib"] - actual["pool_reserved_mib"],
                saved_device_mib=baseline["peak_device_mib"] - actual["peak_device_mib"])
