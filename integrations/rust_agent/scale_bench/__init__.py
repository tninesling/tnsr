"""Hybrid training memory and checkpoint comparisons on a single device."""
import json

from ..contracts import require
from ..long_context.bench import STEPS, WARMUP, compare, summarize

# Dense pool high-water marks from docs/rust-agent-scaling.md. Missing values
# are extrapolated linearly in positions from the two preceding lengths.
MODELS = {
    "126m": (125_854_464, 16, [4640, 5536, 7360, 11008]),
    "250m": (248_026_112, 18, [8544, 9856, 12544]),
    "350m": (353_354_112, 21, [12032, 13664]),
}
RESERVE = 1024
OUTSIDE_POOL = 384


def matrix(probe, models, muon=False, packed=False):
    cases = []
    require(len(set(models)) == len(models) > 0, "expected distinct model presets")
    for model in models:
        params, depth, observed = MODELS[model]
        pools = observed.copy()
        while len(pools) < 4:
            pools.append(pools[-1] + 2 * (pools[-1] - pools[-2]))
        for i, pool in enumerate(pools):
            length = 1024 << i
            prefix = f"{model}-{length}"
            for policy, interval in [("off", 0), ("ffn", 0), ("block1", 1), ("block2", 2)]:
                cmd = [str(probe), str(length), "--model", model, "--streaming-swiglu",
                       "--window", "512", "--global-every", "4", "--steps", str(STEPS)]
                if muon:
                    cmd.append("--muon")
                if packed:
                    cmd.append("--packed-moments")
                if interval:
                    cmd.extend(["--checkpoint-blocks", str(interval)])
                elif policy == "ffn":
                    cmd.append("--checkpoint-ffn")
                cases.append(dict(name=f"{prefix}-{policy}", argv=cmd, sequence=length,
                                  policy=policy, interval=interval, model=model, parameters=params,
                                  layers=depth, local_pairs=depth-depth//4,
                                  moment_bits=8 if packed else 32,
                                  optimizer="muon" if muon else "adamw",
                                  pool_estimate_mib=pool, extrapolated=i >= len(observed),
                                  compare_to=f"{prefix}-off" if policy != "off" else None))
    return dict(version=1, steps=STEPS, warmup=WARMUP, cases=cases,
                reserve_mib=RESERVE, outside_pool_mib=OUTSIDE_POOL)


def required_free(case, results):
    """Do not budget any hypothetical replay or optimizer savings."""
    base = results.get(case["compare_to"], {})
    predicted = max(case["pool_estimate_mib"], base.get("pool_reserved_mib", 0))
    return RESERVE + max(predicted + OUTSIDE_POOL, base.get("device_delta_mib", 0))


def validate_header(text, case, *, host):
    fields = text.split()
    expected = dict(parameters=case["parameters"], sequence=case["sequence"],
                    moment_bits=case["moment_bits"], optimizer=case["optimizer"], checkpoint_interval=case["interval"],
                    streaming_pairs=case["layers"], swiglu_pairs=case["layers"])
    if host:
        expected["local_pairs"] = case["local_pairs"]
    for key, value in expected.items():
        require([f for f in fields if f.startswith(key+"=")] == [f"{key}={value}"],
                f"unexpected {key} for {case['name']}")
    require(("checkpoint_ffn" in fields) == (case["policy"] == "ffn")
            and ("checkpoint_blocks" in fields) == (case["interval"] > 0),
            "checkpoint policy mismatch")


def evaluate(text, case, results, peak, idle):
    validate_header(text, case, host=False)
    stats = dict(**summarize(text, case), peak_device_mib=peak, device_delta_mib=peak-idle)
    profiles = [json.loads(row.split("=", 1)[1]) for row in text.splitlines()
                if row.startswith("reuse_profile=")]
    require(len(profiles) == 1, "expected exactly one allocation profile")
    profile = profiles[0]
    require(all(type(n) is int and n >= 0 for n in profile.values())
            and 0 < profile["peak_live_bytes"] <= profile["peak_allocated_bytes"]
            and profile["peak_pinned_bytes"] <= profile["peak_live_bytes"]
            and profile["peak_future_bytes"] >= profile["peak_future_f32_bytes"]
                + profile["peak_future_bf16_bytes"], "invalid allocation profile")
    stats["reuse"] = profile
    if case["compare_to"]:
        stats.update(compare(stats, results[case["compare_to"]]))
    return stats
