"""Print a CPU-only plan by default. Only --run uses the GPU."""
import argparse
import json
from pathlib import Path
import subprocess

from ..contracts import digest, require
from ..muon import gpu
from ..muon.__main__ import train
from . import MODELS, evaluate, matrix, required_free, validate_header


def perform(case, root, binary_hash, results, run, uuid):
    name = case["name"]
    cmd = case["argv"]
    require(digest(cmd[0]) == binary_hash, "probe changed during benchmark")
    if run and case["compare_to"] and case["compare_to"] not in results:
        return dict(status="skipped", reason="no baseline")
    host = root / f"{name}.plan.log"
    with host.open("x") as log:
        subprocess.run(cmd+["--plan-only"], stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
    validate_header(host.read_text(), case, host=True)
    if not run:
        return dict(status="host_only")
    threshold = required_free(case, results)
    with gpu.turn(name) as sample:
        idle = gpu.device.snapshot()
        require(uuid is None or idle["uuid"] == uuid, "GPU changed during benchmark")
        if idle["free_mib"] < threshold:
            return dict(status="skipped", reason="headroom", gpu=idle, required_free_mib=threshold)
        require(digest(cmd[0]) == binary_hash, "probe changed while waiting for GPU")
        log = root / f"{name}.log"
        timing = train(cmd, log, sample, 0)
    stats = evaluate(log.read_text(), case, results, timing["peak_device_mib"], idle["used_mib"])
    return dict(status="ok", gpu=idle, required_free_mib=threshold, wall_seconds=timing["wall_seconds"],
                **stats)


def execute(plan, root, run):
    results = {}
    uuid = None
    with (root/"results.jsonl").open("x") as stream:
        for case in plan["cases"]:
            name = case["name"]
            try:
                row = perform(case, root, plan["probe_sha256"], results, run, uuid)
                if "gpu" in row:
                    uuid = row["gpu"]["uuid"]
                if row["status"] == "ok":
                    results[name] = row
                    print(name, round(row["median_tokens_per_s"]), "positions/s",
                          row["pool_reserved_mib"], "MiB reserved", row.get("parity", "baseline"), flush=True)
                else:
                    print(name, row["status"], row.get("reason", ""), flush=True)
                print(json.dumps(dict(name=name, **row), allow_nan=False), file=stream, flush=True)
            except (Exception, KeyboardInterrupt) as exc:
                print(json.dumps(dict(name=name, status="failed", error=str(exc))), file=stream)
                raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--probe", type=Path, default=Path("target/release/examples/rotary_decoder_probe"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--muon", action="store_true")
    parser.add_argument("--packed-moments", action="store_true")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--host-only", action="store_true", help="check all graphs on CPU with --plan-only")
    mode.add_argument("--run", action="store_true", help="measure on physical GPU 0, one turn per case")
    args = parser.parse_args(argv)
    plan = matrix(args.probe.resolve(), args.models, args.muon, args.packed_moments)
    if args.host_only or args.run:
        if not args.output:
            parser.error("choose a new --output directory")
        plan["probe_sha256"] = digest(args.probe)
    text = json.dumps(plan, indent=2)+"\n"
    if args.output is None:
        print(text, end="")
        return
    args.output.mkdir(parents=True)
    (args.output/"plan.json").write_text(text)
    if args.host_only or args.run:
        execute(plan, args.output, args.run)


if __name__ == "__main__":
    main()
