"""CUDA preflight for the Muon comparison. Defaults to inspection only."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

from ..checkpoints import parts
from ..rl.checkpoint import native
from ..contracts import digest, require
from .__main__ import arguments, preflight, save, train
from .gpu import turn

TESTS = (
    "ptx::resident::muon::tests::muon_device_matches_reference_on_mixed_shapes",
    "ptx::resident::muon_tests::muon_mixed_update_matches_reference_and_restores",
    "ptx::resident::muon_tests::muon_tensor_core_projection_matches_cpu",
)


def validate_archive(cp):
    """Verify all 80 decoder matrices have one buffer, including packed QKV."""
    native_parts = parts(cp, training=True) if native(cp) else None

    def layout(kind):
        if native_parts is not None:
            return {t["name"]: t["count"] for t in native_parts[kind]["tensors"]}
        folder = cp / kind
        manifest = json.loads((folder/"manifest.json").read_bytes())
        sizes = {r["name"]: r["count"] for r in manifest["tensors"]}
        require(len(sizes) == len(manifest["tensors"])
                and 4*sum(sizes.values()) == (folder/"weights.f32").stat().st_size,
                "invalid archive size or duplicate tensors")
        return sizes

    model = layout("model")
    matrices = {f"layer.{i}.{name}.weight" for i in range(16)
                for name in ("qkv", "out", "up", "gate", "down")}
    require(matrices <= model.keys() and sum(model.values()) == 125854464, "wrong 126M layout")
    expected = {"first."+key: n for key, n in model.items()}
    expected.update({"second."+k: n for k, n in model.items() if k not in matrices})
    require(layout("optimizer") == expected, "bad hybrid checkpoint layout")
    return sum(model[k] for k in matrices)*4


def compare(full, resumed):
    """Compare trajectory and cursor across a real optimizer restore."""
    def metrics(folder):
        rows = list(map(json.loads, (folder/"metrics.jsonl").read_text().splitlines()))
        require(all(math.isfinite(r["loss"]) and math.isfinite(r.get("gradient_norm", 0))
                    for r in rows), "nonfinite smoke metrics")
        return [(r["step"], r["split"], r.get("valid_tokens"), r["loss"]) for r in rows]

    a, b = metrics(full), metrics(resumed)
    require([r[0] for r in a if r[1] == "train"] == [1, 2, 3, 4]
            and [r[0] for r in b if r[1] == "train"] == [3, 4]
            and a[-1][:2] == (4, "validation"), "missing smoke metrics")
    suffix = [r for r in a if r[0] > 2]
    require([r[:3] for r in suffix] == [r[:3] for r in b], "resume cursor mismatch")
    delta = max(abs(x[3]-y[3]) for x, y in zip(suffix, b, strict=True))
    require(delta < 0.002, f"resume loss differs by {delta}")
    states = [json.loads((root/"step-4"/"state.json").read_bytes()) for root in (full, resumed)]
    for s in states:
        s.pop("training_seconds", None)
    require(states[0] == states[1] and states[0]["next_row"] == 32
            and states[0]["optimizer"]["name"] == "Muon", "resume state mismatch")
    return delta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trainer", "dataset", "output", "cuda_tests"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    out = args.output.resolve()
    tests = args.cuda_tests.resolve()
    listed = subprocess.check_output([tests, "--list"], text=True).splitlines()
    require(all(name+": test" in listed for name in TESTS), "need current tnsr-cuda test binary")
    plan = preflight(arguments([str(args.trainer), str(args.dataset), str(out),
                                "--checkpoint-steps", "2,4"]))
    trainer = plan["commands"]["muon"][0]
    full, resumed = out/"full", out/"resumed"
    base = [trainer, "train", str(args.dataset.resolve())]
    flags = ["--model", "126m", "--optimizer", "muon", "--window", "512",
             "--global-every", "4", "--rows-per-update", "8", "--validation-rows", "8",
             "--peak-lr", "3e-4", "--schedule-targets", str(plan["schedule_targets"])]
    commands = [
        base+[str(full), *flags, "--steps", "4", "--checkpoint-steps", "2",
              "--metrics", str(full/"metrics.jsonl")],
        base+[str(resumed), *flags, "--steps", "2", "--resume", str(full/"step-2"),
              "--metrics", str(resumed/"metrics.jsonl")],
    ]
    report = dict(trainer_sha256=plan["trainer_sha256"], cuda_tests_sha256=digest(tests),
                  dataset_sha256=plan["dataset_sha256"], tests=TESTS, commands=commands)
    if not args.run:
        print(json.dumps(report, indent=2))
        return
    out.mkdir(parents=True)
    require(shutil.disk_usage(out).free >= 5*1024**3, "need 5 GiB for smoke checkpoints")
    save(out/"plan.json", report)
    with turn("Muon correctness") as sample:
        require(digest(tests) == report["cuda_tests_sha256"] and digest(trainer) == report["trainer_sha256"]
                and digest(args.dataset/"dataset.json") == report["dataset_sha256"], "changed gate inputs")
        with (out/"tests.log").open("x") as log:
            subprocess.run([tests, "--include-ignored", "--exact", "--test-threads=1", *TESTS],
                           env=dict(os.environ, TNSR_REQUIRE_CUDA="1"), stdout=log,
                           stderr=subprocess.STDOUT, timeout=300, check=True)
        text = (out/"tests.log").read_text()
        require(all("test "+name+" ... ok" in text for name in TESTS), "missing device test")
        for cmd, folder in zip(commands, (full, resumed), strict=True):
            folder.mkdir()
            report[folder.name] = train(cmd, folder/"train.log", sample, 60)
            report["checkpoint_bytes_saved"] = validate_archive(folder/"step-4")
    report["max_loss_delta"] = compare(full, resumed)
    report["passed"] = True
    save(out/"gate.json", report)
    print(out/"gate.json")


if __name__ == "__main__":
    main()
