"""Measure CPU logit and greedy drift against a native FP32 GGUF export."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

from summarize_qwen import drift


PROMPTS = (
    "fn main() {\n    ",
    "pub fn add(a: usize, b: usize) -> usize {\n    ",
    "impl Default for Config {\n    fn default() -> Self {\n        ",
    "#[test]\nfn test_empty() {\n    assert_eq!(",
    "use std::collections::",
    "fn first(xs: &[i32]) -> Option<i32> {\n    xs.",
)


def run(binary, model, prompt, path):
    cmd = [binary, "generate", model, prompt, "--raw", "--tokens", "4", "--logits", path]
    result = json.loads(subprocess.check_output(cmd))
    logits = json.loads(path.read_text())
    if result["backend"] != "cpu" or not logits or not all(map(math.isfinite, logits)):
        raise ValueError(f"{model}: expected finite CPU logits")
    return result, logits


def compare(binary, models):
    headers = [json.loads(subprocess.check_output([binary, "inspect", m])) for m in models]
    base = headers[0]
    if base["architecture"] != "tnsr" or set(base["encodings"]) != {"F32"}:
        raise ValueError("first model must be native FP32")
    for header in headers[1:]:
        for field in ("architecture", "source_model_sha256", "config"):
            if header[field] != base[field]:
                raise ValueError(f"incompatible {field}")

    results = [dict(model=m.name, bytes=h["weight_file_bytes"], trials=[])
               for m, h in zip(models, headers)]
    with tempfile.TemporaryDirectory() as tmp:
        for prompt in PROMPTS:
            for i, (model, result) in enumerate(zip(models, results)):
                run_info, scores = run(binary, model, prompt, Path(tmp) / "logits.json")
                if result.setdefault("sha256", run_info["revision"]) != run_info["revision"]:
                    raise ValueError(f"{model}: changed during comparison")
                if i == 0:
                    baseline, reference = run_info, scores
                if baseline["ids"] != run_info["ids"]:
                    raise ValueError(f"{model}: prompt token mismatch")
                result["trials"].append(dict(
                    prompt=prompt, generated=run_info["generated"],
                    top1_match=scores.index(max(scores)) == reference.index(max(reference)),
                    greedy_match=run_info["generated"] == baseline["generated"],
                    **drift(reference, scores)))
    for result in results:
        trials = result["trials"]
        result.update(top1_matches=sum(t["top1_match"] for t in trials),
                      greedy_matches=sum(t["greedy_match"] for t in trials),
                      max_abs=max(t["max_abs"] for t in trials),
                      rmse=math.sqrt(sum(t["rmse"]**2 for t in trials) / len(trials)),
                      mean_kl_nats=sum(t["kl_nats"] for t in trials) / len(trials))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("fp32", type=Path)
    parser.add_argument("models", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(compare(args.binary, [args.fp32, *args.models]), indent=2, allow_nan=False))
