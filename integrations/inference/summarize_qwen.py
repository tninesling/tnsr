"""Compare complete JSONL trials for one trace. Pass the baseline first."""
import argparse
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median


def stats(values):
    values = sorted(values)
    return dict(median=round(median(values), 3), p95=round(values[ceil(.95 * len(values)) - 1], 3))


def compare(files):
    baseline = None
    for path in files:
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
        print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    compare(parser.parse_args().files)
