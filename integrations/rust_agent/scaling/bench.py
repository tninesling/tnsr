"""Serial synthetic probes. Each child owns the GPU for one shape, then exits."""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess

from ..contracts import digest, require
from . import MODELS, CONTEXTS


def summarize(output, sequence, warmup, samples):
    lines = [dict(field.split("=", 1) for field in line.split() if "=" in field)
             for line in output.splitlines()]
    fields = {k: v for line in lines for k, v in line.items()}
    steps = [line for line in lines if "step" in line]
    require(len(steps) == warmup + samples and int(fields["sequence"]) == sequence,
            "unexpected probe output")
    times = [float(row["seconds"]) for row in steps[warmup:]]
    require(all(t > 0 and math.isfinite(t) for t in times), "invalid timing")
    return dict(parameters=int(fields["parameters"]), setup_s=float(fields["setup_s"]),
                median_positions_s=round(sequence / statistics.median(times)),
                pool_reserved_mib=max(int(row["pool_reserved_high_mib"]) for row in steps),
                pool_used_mib=max(int(row["pool_used_high_mib"]) for row in steps),
                seconds=times)


def forecast(previous):
    # With streaming attention, estimate the next doubling from the last two peaks.
    if len(previous) < 2:
        return None
    a, b = (x["pool_reserved_mib"] for x in previous[-2:])
    return b + 2 * max(0, b-a)


def device():
    line = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=name,driver_version,memory.free",
         "--format=csv,noheader,nounits"], text=True, timeout=10)
    name, driver, free = line.strip().split(", ")
    return dict(gpu=name, driver=driver, free_mib=int(free))


def sweep(args):
    require(args.warmup >= 1 and args.samples >= 1 and args.reserve_mib >= 0, "invalid probe limits")
    args.output.mkdir(parents=True)
    binary = args.binary.resolve()
    sha = digest(binary)
    with (args.output / "matrix.jsonl").open("x") as log:
        for model in args.models:
            previous = []
            for sequence in CONTEXTS:
                cmd = [str(binary), str(sequence), "--streaming-swiglu", "--model", model,
                       "--steps", str(args.warmup + args.samples)]
                record = dict(version=1, model=model, sequence=sequence, warmup=args.warmup,
                              binary_sha256=sha, **device())
                predicted = forecast(previous)
                if predicted is not None and predicted + args.reserve_mib > record["free_mib"]:
                    record.update(status="skipped", estimated_reserved_mib=predicted,
                                  reserve_mib=args.reserve_mib)
                else:
                    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, timeout=180)
                    (args.output / f"{model}-{sequence}.log").write_text(p.stdout)
                    if p.returncode:
                        record.update(status="failed", exit_code=p.returncode)
                    else:
                        record.update(status="ok", **summarize(
                            p.stdout, sequence, args.warmup, args.samples))
                        previous.append(record)
                print(json.dumps(record), file=log, flush=True)
                print(model, sequence, record["status"], record.get("median_positions_s"),
                      record.get("pool_reserved_mib"), flush=True)
                if record["status"] != "ok":
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path,
                        default=Path("target/release/examples/rotary_decoder_probe"))
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--reserve-mib", type=int, default=768)
    sweep(parser.parse_args())
