"""Paired CPU replay. Only builds the adjacent, fixed Rust fixture."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
import xml.etree.ElementTree as ET

SOURCE = Path(__file__).with_name("comparator.rs")
CLOCK = time.perf_counter
ARMS = "ABCDE"
BASE = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64"]
LIMITS = ["prlimit", "--cpu=10", "--fsize=16777216", "--nofile=128",
          "--as=4294967296", "--core=0"]
FLAGS = ["--edition=2021", "-Ccodegen-units=1", "-Cstrip=symbols"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def build(where, version, env):
    where.mkdir()
    shutil.copyfile(SOURCE, where / "main.rs")
    command = LIMITS + ["--"] + BASE + [
        "--ro-bind", "/usr", "/usr", "--dev", "/dev", "--proc", "/proc",
        "--tmpfs", "/tmp", "--ro-bind", env["sysroot"], "/rust",
        "--ro-bind", env["cc_prefix"], "/gcc", "--setenv", "PATH", "/gcc/bin:/usr/bin",
        "--bind", str(where), "/job", "--chdir", "/job", "/rust/bin/rustc", *FLAGS,
        "main.rs", "-o", "tool"]
    if version == 2:
        command.extend(["--cfg", "thresholds"])
    subprocess.run(command, check=True, timeout=15, stdin=subprocess.DEVNULL)
    return where / "tool"


def run(exe, data, threshold):
    command = LIMITS + ["--"] + BASE + [
        "--ro-bind", "/usr/lib", "/usr/lib", "--ro-bind", "/usr/lib64", "/usr/lib64",
        "--ro-bind", str(exe), "/tool", "--ro-bind", "/usr/bin/prlimit", "/prlimit",
        "/prlimit", "--nproc=1", "--", "/tool"]
    if threshold is not None:
        command.append(str(threshold))
    result = subprocess.run(command, input=data, stdout=subprocess.PIPE, timeout=5, check=True)
    check(len(result.stdout) <= 1_000_000, "unexpected fixture output")
    return result.stdout


def admit(exe, version):
    data = b"b=100 c=100 a=0 e=1\ta=1 b=105 c=106 d=2\n"
    want = (b"0 a 0 1 undefined\n0 b 100 105 paired\n0 c 100 106 paired\n"
            b"0 d - 2 added\n0 e 1 - removed\n")
    check(run(exe, data, None) == want, "baseline failed")
    if version == 2:
        check(run(exe, data, 5) == want.replace(b"106 paired", b"106 regression"),
              "threshold failed")


def fixtures(seed, kind):
    rng = random.Random(seed)
    threshold = 5 if kind in ("threshold", "batch") else None
    payload, expected = [], []
    for index in range(100 if kind == "batch" else 1):
        keys = [f"bench_{seed}_{i:02}" for i in range(12)]
        before = {k: rng.randrange(1, 50000) for k in keys[:-1]}
        after = {k: rng.randrange(1, 50000) for k in keys[1:]}
        before.update({keys[1]: 0, keys[2]: 100, keys[3]: 100})
        after.update({keys[2]: 105, keys[3]: 106})

        def pack(values):
            names = list(values)
            rng.shuffle(names)
            return " ".join(f"{name}={values[name]}" for name in names)

        payload.append(pack(before) + "\t" + pack(after) + "\n")
        for k in keys:
            a, b = before.get(k), after.get(k)
            if kind == "plot":
                if b is not None:
                    expected.append(f"{index} {k} - {b} plot\n")
                continue
            if a is None:
                tag = "added"
            elif b is None:
                tag = "removed"
            elif a == 0:
                tag = "undefined"
            elif threshold is not None and (b - a) * 100 > threshold * a:
                tag = "regression"
            else:
                tag = "paired"
            expected.append(f"{index} {k} {before.get(k, '-')} {after.get(k, '-')} {tag}\n")
    return "".join(payload).encode(), threshold, "".join(expected).encode()


def plot(data):
    entries = data.decode().strip().split("\t")[1].split()
    return "".join(f"0 {item.replace('=', ' - ')} plot\n" for item in sorted(entries)).encode()


def draw(records):
    # Shared renderer. One SVG per pair with old/new bars on a common ns scale.
    charts = {}
    for line in records.decode().splitlines():
        run_id, name, old, new, tag = line.split()
        root = charts.get(run_id)
        if root is None:
            root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 800 336")
            charts[run_id] = root
        group = ET.SubElement(root, "g", transform=f"translate(0 {28 * len(root)})")
        ET.SubElement(group, "title").text = f"{name} {old} to {new} ns {tag}"
        ET.SubElement(group, "text", x="0", y="18").text = name
        for i, value in enumerate((old, new)):
            if value != "-":
                color = "#527688" if not i else ("#bf3827" if tag == "regression" else "#198461")
                ET.SubElement(group, "rect", x="240", y=str(3 + i * 11),
                              width=str(int(value) / 100), height="9", fill=color)
    outputs = [ET.tostring(root) for root in charts.values()]
    check(sum(len(ET.fromstring(svg)) for svg in outputs) == records.count(b"\n"), "chart rows")
    return outputs


def cpu_seconds():
    return sum(s.ru_utime + s.ru_stime for s in
               (resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)))


def request(arm, kind, fixture, directory, catalog, env):
    data, threshold, expected = fixture
    cpu = cpu_seconds()
    start = CLOCK()
    build_ms = admission_ms = size = 0
    route = "builtin"
    if kind == "plot":
        output = plot(data)
    else:
        version = 2 if threshold else 1
        registry = directory / f"v{version}"
        saved = registry / "tool"
        if version in catalog:
            exe, route = catalog[version], "fixed"
        elif arm in "CD" and saved.exists():
            exe, route = saved, "reuse"
        else:
            route = "build"
            candidate = directory / "candidate"
            t = CLOCK()
            exe = build(candidate, version, env)
            build_ms = (CLOCK() - t) * 1000
            size = exe.stat().st_size
            t = CLOCK()
            admit(exe, version)
            admission_ms = (CLOCK() - t) * 1000
            if arm in "CD":
                candidate.rename(registry)
                exe = saved
        output = run(exe, data, threshold)
    check(output == expected, f"incorrect {arm} {kind}")
    charts = draw(output)
    check(len(charts) == (100 if kind == "batch" else 1), "wrong batch size")
    elapsed = (CLOCK() - start) * 1000
    cpu_ms = (cpu_seconds() - cpu) * 1000
    if route == "build" and arm not in "CD":
        shutil.rmtree(candidate)
    return dict(arm=arm, kind=kind, route=route, wall_ms=elapsed, cpu_ms=cpu_ms,
                compile_ms=build_ms, admission_ms=admission_ms, bytes_built=size,
                output_sha256=hashlib.sha256(b"".join(charts)).hexdigest())


def replay(dest, n, seed):
    dest = dest.resolve()
    dest.mkdir(parents=True)
    env = dict(sysroot=subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip(),
               cc_prefix=str(Path(shutil.which("cc")).parent.parent),
               compiler=subprocess.check_output(["rustc", "-vV"], text=True),
               flags=FLAGS, count=n, seed=seed, cpus=sorted(os.sched_getaffinity(0)),
               sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (Path(__file__), SOURCE)})
    rng = random.Random(seed)
    sessions = [(mode, i) for mode in ("sequence", "single") for i in range(n)]
    rng.shuffle(sessions)
    with TemporaryDirectory(dir=dest) as work, (dest / "timings.jsonl").open("x") as log:
        root = Path(work)
        fixed = {}
        for version in [1, 2]:
            fixed[version] = build(root / f"fixed-{version}", version, env)
            admit(fixed[version], version)
        (dest / "config.json").write_text(json.dumps(env, indent=2) + "\n")
        for index, (mode, i) in enumerate(sessions):
            kinds = (["plot", "compare", "compare", "threshold", "batch"] if mode == "sequence"
                     else [["plot", "compare", "threshold"][i % 3]])
            inputs = [fixtures(seed + i * 10 + pos + (5 if mode == "single" else 0), k)
                      for pos, k in enumerate(kinds)]
            arms = list(ARMS)
            rng.shuffle(arms)
            hashes = set()
            for arm in arms:
                catalog = ({1: fixed[2], 2: fixed[2]} if arm == "E" else
                           {1: fixed[1]} if arm in "BD" else {})
                with TemporaryDirectory(dir=root) as tmp:
                    outputs = []
                    for pos, (kind, data) in enumerate(zip(kinds, inputs, strict=True), 1):
                        record = request(arm, kind, data, Path(tmp), catalog, env)
                        outputs.append(record["output_sha256"])
                        print(json.dumps(dict(record, mode=mode, session=i, pos=pos)), file=log,
                              flush=True)
                    hashes.add(tuple(outputs))
            check(len(hashes) == 1, "different charts across arms")
            if (index + 1) % 5 == 0 or index + 1 == len(sessions):
                print(f"Verified {index+1}/{len(sessions)} paired sessions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1219)
    args = parser.parse_args()
    check(1 <= args.count <= 100, "expected 1..100 sessions per type")
    replay(args.dest, args.count, args.seed)
