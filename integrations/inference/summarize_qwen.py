"""Compare complete JSONL trials for one trace. Pass the baseline first."""
import argparse
import json
from hashlib import sha256
from math import ceil, exp, fsum, isfinite, log, sqrt
from struct import iter_unpack
from pathlib import Path
from statistics import median


def stats(values):
    values = sorted(values)
    return dict(median=round(median(values), 3), p95=round(values[ceil(.95 * len(values)) - 1], 3))


def scores(path, header, run):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != run.get("logits_sha256"):
        raise ValueError(f"{path}: logits do not match the first trial")
    values = [v for v, in iter_unpack("<f", raw)]
    if not 0 < header["vocab"] <= len(values) or not all(map(isfinite, values)):
        raise ValueError(f"{path}: invalid vocabulary or nonfinite logits")
    return values[:header["vocab"]]  # exclude padding rows


def drift(before, after):
    if len(before) != len(after):
        raise ValueError("unequal vocabulary sizes")

    def log_probs(row):
        peak = max(row)
        normalizer = log(fsum(exp(x - peak) for x in row))
        return [x - peak - normalizer for x in row]

    errors = [a - b for a, b in zip(before, after)]
    kl = fsum(exp(a) * (a - b) for a, b in zip(log_probs(before), log_probs(after)))
    return dict(max_abs=max(map(abs, errors)), rmse=sqrt(fsum(x*x for x in errors) / len(errors)),
                kl_nats=kl)


def compare(files, logits=None):
    if logits and len(logits) != len(files):
        raise ValueError("supply one logits file per benchmark, in the same order")
    base_scores = None
    baseline = None
    for i, path in enumerate(files):
        header, *runs = map(json.loads, path.read_text().splitlines())
        if not runs or len(runs) != header["trials"] or header["tokens"] < 2:
            raise ValueError(f"{path}: incomplete trials or no decode steps")
        config = [header[k] for k in ("model_sha256", "trace_sha256", "tokens", "context",
                                      "device", "warmup_tokens", "trials")]
        prompt = runs[0]["prompt_tokens"]
        if baseline is None:
            baseline = (config, prompt, runs[0])
        if (config, prompt) != baseline[:2]:
            raise ValueError(f"{path}: incompatible inputs or settings")
        reference = baseline[2]
        for trial, run in enumerate(runs, 1):
            if (run["trial"] != trial or run["prompt_tokens"] != prompt
                    or len(run["generated"]) != header["tokens"]
                    or any(not isfinite(run[k]) or run[k] <= 0
                           for k in ("prefill_ms", "decode_ms", "ttft_ms", "total_ms"))):
                raise ValueError(f"{path}: invalid trial {trial}")
        result = dict(file=path.name, trials=len(runs), load_ms=round(header["load_ms"], 3),
                      prompt_tps=stats(1000 * prompt / r["prefill_ms"] for r in runs),
                      decode_tps=stats(1000 * (header["tokens"] - 1) / r["decode_ms"] for r in runs),
                      ttft_ms=stats(r["ttft_ms"] for r in runs),
                      total_ms=stats(r["total_ms"] for r in runs),
                      greedy_matches=sum(r["generated"] == reference["generated"] for r in runs))
        if "logits_sha256" in reference and header["engine"] == "tnsr":
            result["logits_matches"] = sum(r["logits_sha256"] == reference["logits_sha256"]
                                           for r in runs)
        if "bf16_prefill" in header:
            result["bf16_prefill"] = header["bf16_prefill"]
        if logits:
            current = scores(logits[i], header, runs[0])
            if base_scores is None:
                base_scores = current
            result["prompt_logit_drift"] = drift(base_scores, current)
        print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--logits", nargs="+", type=Path,
                        help="optional tnsr FP32 sidecars for first-step logit comparison")
    args = parser.parse_args()
    compare(args.files, args.logits)
