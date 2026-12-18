"""Bounded training and asynchronous development scoring for the overnight study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

from ..contracts import digest, require


def read(path):
    return json.loads(path.read_bytes())


def publish(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def evaluate(root, checkpoint, split="dev"):
    subprocess.run(["nice", "-n", "14", "python3", "-m", "integrations.rust_agent.night.score",
                    root, checkpoint, "--split", split], check=True, timeout=1500)


def train(root, model, corpus, name, marks, queue, init=None, equal=(), seed=42, splits=("dev",)):
    out = root / name
    out.mkdir()
    spec = read(corpus / "dataset.json")
    require(spec["tasks_sha256"] == digest(root / "verified.json"), "unverified tasks")
    count = sum(s["rows"] for s in spec["shards"] if s["split"] == "train")
    trainer = root / ("trainer" if init is None else "finetune")
    cmd = [str(trainer), "train", str(corpus), str(out), "--model", model, "--seed", str(seed),
           "--steps", str(count//16), "--rows-per-update", "16", "--validate-initial",
           "--validation-rows", "84", "--metrics", str(out / "metrics.jsonl"),
           "--checkpoint-seconds", ",".join(map(str, marks))]
    if equal:
        cmd += ["--checkpoint-steps", ",".join(map(str, equal))]
    if init:
        cmd += ["--init-from", str(init)]
    publish(out / "run.json", dict(command=cmd, trainer_sha256=digest(trainer), model=model,
                                    dataset_sha256=digest(corpus / "dataset.json"), started=time.time()))
    print("Starting", name, time.ctime(), flush=True)
    started = time.monotonic()
    jobs = {}
    with (out / "train.log").open("x") as log, subprocess.Popen(cmd, stdout=log) as proc:
        try:
            while True:
                done = proc.poll() is not None
                for p in sorted(out.glob("step-*"), key=lambda f: int(f.name.split("-")[1])):
                    if p not in jobs and (p / "state.json").is_file():
                        print(name, p.name, round(read(p / "state.json")["training_seconds"], 2),
                              time.ctime(), flush=True)
                        jobs[p] = [queue.submit(evaluate, root, p, split) for split in splits]
                if done:
                    break
                require(time.monotonic()-started < marks[-1]+900, "training watchdog")
                time.sleep(2)
        finally:
            if proc.poll() is None:
                proc.kill()
        require(proc.returncode == 0 and jobs, f"trainer failed for {name}")
    state = read(list(jobs)[-1] / "state.json")
    publish(out / "complete.json", dict(wall_s=time.monotonic()-started, train_s=state["training_seconds"],
                                        steps=state["step"], metrics_sha256=digest(out / "metrics.jsonl"),
                                        exhausted=state["training_seconds"] < marks[-1]))
    return [job for group in jobs.values() for job in group]


def pilot(root):
    with ThreadPoolExecutor(max_workers=1) as queue:
        jobs = []
        for model in ("32m", "126m"):
            jobs.extend(train(root, model, root / "pilot", "pilot-"+model,
                              [120, 600, 1200, 1800], queue, equal=[1000, 4000]))
        for job in jobs:
            job.result()
    print("Pilot finished", time.ctime(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    pilot(parser.parse_args().root)
