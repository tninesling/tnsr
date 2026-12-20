"""Opt-in physical GPU 0 execution. No subprocesses run on import."""

import json
import os
from pathlib import Path
import subprocess
from time import monotonic, sleep

from ...contracts import digest, require
from . import BUILD, ORACLE_ARGS, compare, summarize, verify_oracle

RESERVE_MIB = 1024


def query(fields):
    return subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--format=csv,noheader,nounits", "--query-" + fields],
        text=True, timeout=5).strip()


def snapshot():
    raw = query("gpu=uuid,name,driver_version,memory.used,memory.free,utilization.gpu")
    uuid, name, driver, used, free, percent = map(str.strip, raw.split(","))
    require(uuid.startswith("GPU-"), "GPU 0 UUID unavailable")
    return dict(uuid=uuid, name=name, driver=driver, used_mib=int(used),
                free_mib=int(free), percent=int(percent))


def compute_pids():
    return {int(line) for line in query("compute-apps=pid").splitlines()}


def idle():
    # A previous benchmark process may briefly remain in the utilization average.
    for attempt in range(4):
        gpu = snapshot()
        require(os.environ.get("CUDA_VISIBLE_DEVICES") in (None, "0", gpu["uuid"]),
                "GPU visibility conflicts with physical GPU 0")
        require(not compute_pids(), "GPU busy with a compute process")
        require(gpu["free_mib"] >= 12288, "less than 12 GiB free on GPU 0")
        if gpu["percent"] < 20:
            return gpu
        if attempt < 3:
            sleep(1)
    raise ValueError("GPU busy")


def run_log(cmd, path, **options):
    with path.open("x") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True, **options)
    return path.read_text()


def oracle(root):
    gpu = idle()
    log = run_log(BUILD, root / "build.log", timeout=1800)
    tests = []
    for line in log.splitlines():
        if line.startswith("{"):
            item = json.loads(line)
            if (item.get("reason") == "compiler-artifact" and item["profile"]["test"]
                    and item["target"]["name"] == "tnsr_cuda" and item.get("executable")):
                tests.append(item["executable"])
    require(len(tests) == 1, "expected exactly one tnsr-cuda test binary")
    require(idle()["uuid"] == gpu["uuid"], "GPU changed during build")
    output = run_log([tests[0], *ORACLE_ARGS], root / "oracle.log", timeout=300,
                     env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"], TNSR_REQUIRE_CUDA="1"))
    verify_oracle(output)
    return dict(gpu=gpu, oracle_sha256=digest(tests[0]))


def measure(case, root, uuid):
    name = case["name"]
    cmd = [str(Path(case["argv"][0]).resolve()), *case["argv"][1:]]
    # The device log only reports aggregate fusion counts. Validate the exact
    # hybrid mask on the same binary and arguments before acquiring a context.
    plan = run_log([*cmd, "--plan-only"], root / f"{name}.plan.log", timeout=300)
    for field in ("streaming_pairs=12", "swiglu_pairs=12", f"local_pairs={case['local_pairs']}"):
        require(field in plan.split(), f"host graph missing {field}")
    baseline = idle()
    require(baseline["uuid"] == uuid, "GPU changed between probes")
    path = root / f"{name}.log"
    observed = []
    with path.open("x") as f, (root / f"{name}.samples.jsonl").open("x") as samples:
        start = monotonic()
        child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid))
        try:
            while child.poll() is None:
                require(monotonic() - start < 300, "probe timeout")
                pids = compute_pids()
                require(not pids - {child.pid}, "another compute job appeared")
                point = snapshot()
                require(point["uuid"] == uuid, "GPU changed during probe")
                point.update(seconds=monotonic() - start, active=child.pid in pids)
                print(json.dumps(point), file=samples, flush=True)
                require(point["free_mib"] >= RESERVE_MIB, "insufficient VRAM headroom")
                if point["active"]:
                    observed.append(point)
                try:
                    child.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()
        wall = monotonic() - start
    require(child.returncode == 0, f"probe exited {child.returncode}, see {path}")
    require(observed, "no device samples during the CUDA context")
    stats = summarize(path.read_text(), case)
    return dict(**stats, wall_s=wall, active_samples=len(observed),
                baseline_device_mib=baseline["used_mib"],
                peak_device_mib=max(p["used_mib"] for p in observed),
                min_free_mib=min(p["free_mib"] for p in observed))


def execute(plan, root):
    binary = Path(plan["cases"][0]["argv"][0])
    probe_sha = digest(binary)
    completed = {}
    with (root / "results.jsonl").open("x") as out:
        name = "oracle"
        try:
            meta = oracle(root)
            print(json.dumps(dict(name=name, status="ok", probe_sha256=probe_sha, **meta)),
                  file=out, flush=True)
            for case in plan["cases"]:
                name = case["name"]
                require(digest(binary) == probe_sha, "probe changed during experiment")
                stats = measure(case, root, meta["gpu"]["uuid"])
                if case["compare_to"]:
                    stats.update(compare(stats, completed[case["compare_to"]]))
                completed[name] = stats
                print(json.dumps(dict(name=name, status="ok", **stats)), file=out, flush=True)
                print(name, round(stats["median_tokens_per_s"]), "tokens/s",
                      stats["peak_device_mib"], "MiB device peak", flush=True)
        except (Exception, KeyboardInterrupt) as exc:
            print(json.dumps(dict(name=name, status="failed", error=str(exc))), file=out)
            raise
