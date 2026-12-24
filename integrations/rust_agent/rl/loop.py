"""Run bounded, on-policy GRPO rounds. Preview by default, use --run to train."""
import argparse
from contextlib import nullcontext
import fcntl
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

from ..contracts import Tokenizer, digest, require
from ..expansion import reward
from . import loop_data, rollouts
from .overnight import gpu_guard, read
from .worker import OptimizerWorker, ReferenceWorker


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("trainer", "checkpoint", "tokenizer", "out"):
        parser.add_argument(field, type=Path)
    bank = parser.add_mutually_exclusive_group()
    bank.add_argument("--reward-bank", type=Path, help="additional verified training-only tasks")
    bank.add_argument("--bash-bank", type=Path, help="Bash training reservation, no shell execution")
    for field, value in (("rounds", 2), ("limit", 32), ("samples", 8), ("workers", 2),
                         ("seed", 1219), ("epochs", 1)):
        parser.add_argument("--"+field, type=int, default=value)
    for field, value in (("temperature", .8), ("lr", 1e-6), ("clip", .2), ("beta", .01)):
        parser.add_argument("--"+field, type=float, default=value)
    parser.add_argument("--cuda", action="store_true", help="CUDA optimizer")
    parser.add_argument("--cuda-inference", type=int, nargs="?", const=64, default=0,
                        metavar="BATCH", help="GPU decoding and reference scoring, batch 1-128 (default 64)")
    parser.add_argument("--resident", action="store_true",
                        help="keep the CUDA optimizer alive across eligible batches in this GPU turn")
    parser.add_argument("--resident-reference", type=int, nargs="?", const=16, default=0,
                        metavar="BATCH", help="keep a frozen reference scorer resident (default 16)")
    parser.add_argument("--adaptive-temperature", action="store_true",
                        help="adjust per-family Rust sampling from previous rounds of the same stage")
    parser.add_argument("--resume", action="store_true", help="continue to --rounds total batches")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    return args


def archive(path, persistent):
    files = ["model/manifest.json", "model/weights.f32", "state.json"]
    if persistent:
        files.extend(["optimizer/manifest.json", "optimizer/weights.f32"])
    hashes = {k: digest(path/k) for k in files}
    if persistent:
        require(read(path/"grpo.json") == hashes, "GRPO checkpoint checksum mismatch")
    return hashes


def plan(args):
    require(1 <= args.rounds <= 100 and 1 <= args.limit <= 128 and 2 <= args.samples <= 32
            and 1 <= args.workers <= 8 and 1 <= args.epochs <= 8
            and 0 <= args.seed < 2**64 - args.rounds*args.limit*args.samples
            and 0 < args.temperature <= 5 and 0 < args.clip < 1
            and math.isfinite(args.lr) and args.lr > 0
            and math.isfinite(args.beta) and args.beta >= 0, "invalid run configuration")
    require(args.out.exists() == args.resume, "use a fresh directory or --resume")
    trainer_help = subprocess.check_output([args.trainer, "grpo", "--help"], text=True)
    require("--persistent" in trainer_help, "rebuild the trainer with persistent GRPO support")
    require(not args.cuda or "--cuda" in trainer_help, "trainer lacks CUDA support")
    require(not args.resident or (args.cuda and "--worker" in trainer_help),
            "--resident requires --cuda and a worker-capable trainer")
    require(not args.adaptive_temperature or (args.bash_bank is None and .5 <= args.temperature <= 1.5),
            "adaptive sampling requires Rust tasks and base temperature in [0.5, 1.5]")
    require(not args.resident_reference or (args.resident and args.cuda_inference
            and 1 <= args.resident_reference <= 128),
            "--resident-reference needs --resident, --cuda-inference and a batch of 1-128")
    require(0 <= args.cuda_inference <= 128, "invalid CUDA inference batch")
    if args.cuda_inference:
        for mode in ("generate", "score-actions"):
            help_text = subprocess.check_output([args.trainer, mode, "--help"], text=True)
            if args.resident_reference and mode == "score-actions":
                require("--worker" in help_text, "trainer lacks a resident reference scorer")
            require("--cuda" in help_text and "--batch-size" in help_text, "trainer lacks CUDA inference")
    state = read(args.checkpoint/"state.json")
    require(state["schedule"]["name"] != "grpo" and state["tokenizer_sha256"] == digest(args.tokenizer),
            "start from the original non-GRPO checkpoint and its tokenizer")
    inputs = dict(tokenizer=state["tokenizer_sha256"], trainer=digest(args.trainer),
                  reference=archive(args.checkpoint, False))
    if args.reward_bank:
        bank = read(args.reward_bank/"report.json")
        require(bank["training_only"] and bank["rows"] == 10000
                and digest(args.reward_bank/"train.jsonl") == bank["sha256"]
                and bank["tokenizer_sha256"] == inputs["tokenizer"]
                and bank["generator_sha256"] == digest(reward.__file__), "invalid reward bank")
        inputs["bank"] = bank["sha256"]
    root = Path(__file__).resolve().parents[1]
    modules = ["rl/loop", "rl/worker", "rl/overnight", "rl/sampling", "rl/loop_data", "rl/rollouts",
               "rl/score", "rl/problems", "rl/contrast",
               "rl/curriculum", "expansion/bridge", "expansion/reward", "evaluation/harness",
               "evaluation/runner", "contracts", "night/build", "night/score", "retention/long_score"]
    if args.bash_bank is not None:
        from ..bash import reward as bash
        tasks, inputs["bash"] = bash.load(args.bash_bank, "train", args.tokenizer)
        require(args.rounds * args.limit <= len(tasks), "Bash reservation exhausted")
        modules += ["bash/reward", "bash/simulate", "bash/verify", "bash/pack", "bash/exercises/generate"]
    inputs["code"] = {k: digest(root/(k+".py")) for k in modules}
    settings = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()
                if k not in ("run", "resume", "rounds", "workers")}
    return dict(version=1, inputs=inputs, settings=settings)


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    temp.replace(path)


def check_gpu(worker):
    workers = (worker, worker.reference) if worker else ()
    owners = {pid for proc in workers if proc and (pid := proc.pid) is not None}
    if owners:
        gpu_guard(owner_pids=owners)
    else:
        gpu_guard()


def update(args, parent, folder, report, step, worker=None):
    groups = folder/"groups.jsonl"
    child = folder/"updated"
    cmd = [args.trainer, "grpo", parent, args.tokenizer, groups, child, "--persistent",
           "--lr", args.lr, "--clip", args.clip, "--beta", args.beta, "--epochs", args.epochs]
    if args.cuda:
        check_gpu(worker)
        cmd.append("--cuda")
    with (folder/"update.log").open("x") as log:
        try:
            command = list(map(str, cmd))
            if worker is None:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            else:
                worker.update(command, log, step + args.epochs)
        except subprocess.CalledProcessError as exc:
            # The provisional round is removed on failure. Surface the trainer's
            # diagnostics before the temporary directory disappears.
            log.flush()
            detail = (folder/"update.log").read_text(errors="replace")[-4096:]
            raise RuntimeError(f"GRPO trainer failed ({exc.returncode})\n{detail}") from exc
    state = read(child/"state.json")
    require(state["schedule"]["name"] == "grpo" and state["step"] == step + args.epochs
            and state["schedule"]["parent_weights_sha256"] == report["model_sha256"]
            and state["tokenizer_sha256"] == report["tokenizer_sha256"]
            and state["dataset_sha256"] == report["groups_sha256"] == digest(groups)
            and not state["optimizer"]["model_only"] and state["optimizer"]["cuda"] == args.cuda,
            "wrong optimizer state, parent or batch")
    return archive(child, True)


def round_path(out, number):
    return out/f"round-{number:04d}"


def current(args, history):
    last = next((r for r in reversed(history) if r["eligible"]), None)
    return round_path(args.out, last["round"])/"updated" if last else args.checkpoint


def sample_round(args, inputs, history, codec, folder, worker=None):
    started = monotonic()
    parent = current(args, history)
    before = history[-1]["archive"] if history else inputs["reference"]
    step = history[-1]["optimizer_step"] if history else 0
    if args.bash_bank is None:
        stage, options = loop_data.window(history, args.limit, args.reward_bank)
    else:
        stage = "bash"
        options = dict(limit=args.limit, offset=len(history)*args.limit, bridge=False,
                       level=None, reward_bank=None, bash_bank=args.bash_bank)
    if args.adaptive_temperature:
        options["sampling_plan"] = loop_data.sampling_plan(args.out, history, stage, args.temperature)
    seed = args.seed + len(history)*args.limit*args.samples
    print(f"Round {len(history)+1} {stage} offset {options['offset']} seed {seed}", flush=True)
    if args.cuda_inference:
        check_gpu(worker)
    report = rollouts.run(args.trainer, parent, args.tokenizer, folder, split="train",
                          samples=args.samples, workers=args.workers, seed=seed,
                          temperature=args.temperature, reference=args.checkpoint,
                          cuda_inference=args.cuda_inference,
                          reference_worker=worker.reference if worker else None, **options)
    expected = dict(seed=seed, temperature=args.temperature, split="train", checkpoint=str(parent),
                    offset=options["offset"], level=options["level"], decoder_sha256=inputs["trainer"],
                    model_sha256=before["model/weights.f32"], tokenizer_sha256=inputs["tokenizer"],
                    reference_sha256=inputs["reference"]["model/weights.f32"])
    if args.cuda_inference:
        expected["cuda_inference"] = args.cuda_inference
    if args.resident_reference:
        expected["resident_reference"] = args.resident_reference
    if options["bridge"]:
        expected["bridge_sha256"] = inputs["code"]["expansion/bridge"]
    if options["reward_bank"]:
        expected["reward_bank_sha256"] = inputs["bank"]
    if args.bash_bank is not None:
        expected["bash_sha256"] = inputs["bash"]
        options.update(tokenizer=args.tokenizer, fingerprint=inputs["bash"])
    kl = loop_data.audit(folder, report, expected, options, args.samples, codec)
    require(archive(args.checkpoint, False) == inputs["reference"]
            and (step == 0 or archive(parent, True) == before)
            and digest(args.trainer) == inputs["trainer"]
            and digest(args.tokenizer) == inputs["tokenizer"], "changed policy inputs")
    stats = report["stats"]
    eligible = report["eligible_updates"]
    start_update = monotonic()
    after = update(args, parent, folder, report, step, worker) if eligible else before
    return dict(round=len(history)+1, stage=stage, offset=options["offset"], seed=seed,
                parent=expected["model_sha256"], reference=expected["reference_sha256"],
                eligible=eligible, stats=stats, workers=args.workers,
                pass_fraction=stats["outcomes"].get("pass", 0)/stats["attempts"],
                sampled_kl=kl, sampling_seconds=report["sampling_seconds"],
                scoring_seconds=report["scoring_seconds"], reference_seconds=report["reference_seconds"],
                update_seconds=monotonic()-start_update if eligible else 0.,
                wall_seconds=monotonic()-started, report_sha256=digest(folder/"report.json"),
                groups_sha256=report.get("groups_sha256"), archive=after,
                optimizer_step=step+(args.epochs if eligible else 0),
                **({"worker": worker.last} if eligible and worker is not None else {}))


def restore(args, config):
    """Replay only complete records. An interrupted publication may leave progress one round behind."""
    out = args.out
    require(read(out/"plan.json") == config, "run configuration or input changed")
    previous = out/"plan.json"
    before = config["inputs"]["reference"]
    history = []
    for number, folder in enumerate(sorted(out.glob("round-*")), 1):
        require(folder == round_path(out, number) and number <= args.rounds,
                "missing round or requested cap below completed rounds")
        record = read(folder/"round.json")
        require(record["round"] == number and record["previous_sha256"] == digest(previous)
                and record["report_sha256"] == digest(folder/"report.json")
                and record["parent"] == before["model/weights.f32"]
                and record["reference"] == config["inputs"]["reference"]["model/weights.f32"],
                "broken round history")
        if record["eligible"]:
            require(record["groups_sha256"] == digest(folder/"groups.jsonl")
                    and read(folder/"updated/grpo.json") == record["archive"],
                    "changed groups or checkpoint identity")
        else:
            require(record["archive"] == before and not (folder/"updated").exists(),
                    "tied batch changed the policy")
        history.append(record)
        previous = folder/"round.json"
        before = record["archive"]
    if (out/"progress.json").exists():
        progress = read(out/"progress.json")
        n = progress["rounds"]
        require(0 <= n and 0 <= len(history)-n <= 1 and progress["history"] == history[:n],
                "changed published history")
    if history:
        require(archive(current(args, history), bool(history[-1]["optimizer_step"])) == before,
                "changed latest checkpoint")
    return history


def publish(args, history):
    summary = dict(checkpoint=str(current(args, history)), rounds=len(history),
                   updates=sum(bool(r["eligible"]) for r in history),
                   optimizer_step=history[-1]["optimizer_step"] if history else 0,
                   attempts=sum(r["stats"]["attempts"] for r in history), history=history)
    write(args.out/"progress.json", summary)
    return summary


def main(args):
    config = plan(args)
    if not args.run:
        history = restore(args, config) if args.resume else []
        print(json.dumps(dict(config=config, rounds=args.rounds, completed=len(history),
                              max_attempts=args.rounds*args.limit*args.samples), indent=2))
        return
    codec = Tokenizer.load(args.tokenizer)
    if not args.resume:
        args.out.mkdir(parents=True)
    reference = ReferenceWorker(args.resident_reference) if args.resident_reference else None
    session = OptimizerWorker(reference) if args.resident else nullcontext()
    with (args.out/".lock").open("a") as lock, reference or nullcontext(), session as worker:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            write(args.out/"plan.json", config)
        history = restore(args, config)
        progress = publish(args, history)
        if args.cuda and len(history) < args.rounds:
            gpu_guard()
        while len(history) < args.rounds:
            previous = round_path(args.out, len(history))/"round.json" if history else args.out/"plan.json"
            with TemporaryDirectory(dir=args.out, prefix=".sampling-") as tmp:
                folder = Path(tmp)/"batch"
                record = sample_round(args, config["inputs"], history, codec, folder, worker)
                record["previous_sha256"] = digest(previous)
                write(folder/"round.json", record)
                folder.rename(round_path(args.out, record["round"]))
            history.append(record)
            progress = publish(args, history)
            print("Committed", record["round"], "optimizer step", progress["optimizer_step"],
                  "checkpoint", progress["checkpoint"], flush=True)
        return progress


if __name__ == "__main__":
    main(arguments())
