"""Opt-in comparison of local Qwen GGUF generation on CPU and CUDA.

Example after building tnsr-hf in release mode with --features cuda:
    python3 integrations/inference/check_cuda.py target/release/tnsr-hf model.gguf
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile


def compare(cpu, cuda, reference, candidate, max_abs):
    for key in ("revision", "prompt", "ids", "generated", "response"):
        if cpu[key] != cuda[key]:
            raise ValueError(f"{key} mismatch: {cpu[key]!r} vs {cuda[key]!r}")
    if not cpu["generated"]:
        raise ValueError("empty continuation")
    if len(reference) != 152064 or len(candidate) != len(reference):
        raise ValueError("incorrect Qwen vocabulary projection size")
    errors = [abs(a - b) for a, b in zip(reference, candidate)]
    if not all(map(math.isfinite, errors)) or max(errors) > max_abs:
        raise ValueError(f"logit mismatch, max absolute error {max(errors)}")
    return dict(max_abs=max(errors), mean_abs=math.fsum(errors) / len(errors),
                revision=cpu["revision"], prompt_tokens=len(cpu["ids"]),
                generated=cpu["generated"], response=cpu["response"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--prompt", default="Count from one to five using digits.")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--reserve-mib", type=int, default=1024)
    parser.add_argument("--max-abs", type=float, default=0.01)
    args = parser.parse_args()
    if not math.isfinite(args.max_abs) or args.max_abs < 0:
        parser.error("--max-abs must be finite and nonnegative")

    def run(backend, directory):
        logits = Path(directory) / f"{backend}.json"
        cmd = [args.binary, "generate", args.model, args.prompt, "--tokens",
               str(args.tokens), "--logits", str(logits)]
        if backend == "cuda":
            cmd.extend(["--cuda", "--context", str(args.context),
                        "--reserve-mib", str(args.reserve_mib)])
        record = json.loads(subprocess.check_output(cmd))
        if record["backend"] != backend:
            raise ValueError(f"expected {backend}, got {record['backend']}")
        return record, json.loads(logits.read_bytes())

    with tempfile.TemporaryDirectory() as directory:
        cuda, candidate = run("cuda", directory)
        cpu, reference = run("cpu", directory)
    report = compare(cpu, cuda, reference, candidate, args.max_abs)
    for result in (cpu, cuda):
        report[result["backend"]] = {k: result[k] for k in
                                     ("load_ms", "prefill_ms", "decode_ms", "context")}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
