"""CPU-only planning and checkpoint verification for the 45M context pilot."""

from hashlib import sha256
from itertools import islice
import json
from math import prod
from struct import pack, unpack
import subprocess

from ...checkpoints import parts
from ...rl.checkpoint import native
from ...contracts import ROUTER_SPLIT, SPECIAL, Tokenizer, digest, require, validate_row

LENGTHS = (2048, 4096, 8192)
ARMS = {"dense": {}, "hybrid": {"attention": {"window": 512, "global_every": 4}}}
MODEL = dict(epsilon=9.999999747378752e-6, heads=8, hidden=1280, layers=12,
             max_sequence=8192, theta=10000., vocab=16384, width=512)
OPTIMIZER = dict(beta1=0.9, beta2=0.95, clip=1.0, epsilon=1e-8,
                 groups=dict(matrix=0.1, vector=0.), name="AdamW")


def tensor_shapes():
    shapes = {"token.weight": [16384, 512], "final_norm.weight": [512]}
    block = {"qkv": [1536, 512], "out": [512, 512], "attn_norm": [512],
             "ffn_norm": [512], "up": [1280, 512], "gate": [1280, 512], "down": [512, 1280]}
    for layer in range(12):
        for name, shape in block.items():
            shapes[f"layer.{layer}.{name}.weight"] = shape
    return shapes


def archive(path, config, moments=False, generation=None):
    if generation is not None:
        manifest = generation[path.name]
        require(manifest["config"] == config, f"incompatible model configuration at {path}")
    else:
        manifest = json.loads((path / "manifest.json").read_bytes())
        require(manifest["config"] == config and manifest["version"] == 1
                and manifest["dtype"] == "f32-le" and manifest["data_file"] == "weights.f32",
                f"incompatible model or archive configuration at {path}")
    expected = tensor_shapes()
    if moments:
        expected = {f"{prefix}.{k}": v for k, v in expected.items() for prefix in ("first", "second")}
    offset = 0
    for t in manifest["tensors"]:
        shape = expected.pop(t["name"], None)
        require(shape and shape == t["shape"] and t["count"] == prod(shape)
                and t["offset"] == offset and t["group"] == "train", f"invalid tensor {t['name']}")
        offset += t["count"]
    if generation is not None:
        require(not expected, f"incomplete archive {path}")
        return {key: manifest[key] for key in ("manifest", "weights")}
    weights = path / "weights.f32"
    require(not expected and weights.stat().st_size == 4 * offset, f"incomplete archive {path}")
    return {"manifest": digest(path / "manifest.json"), "weights": digest(weights)}


def checked_checkpoint(root, arm, tokenizer, recovery=None):
    state = json.loads((root / "state.json").read_bytes())
    step = state["step"]
    require(state["version"] == (3 if arm == "hybrid" else 1) and type(step) is int
            and step > 0 and state["tokenizer_sha256"] == tokenizer
            and state["split_sha256"] == digest(ROUTER_SPLIT) and 2 <= state["sequence"] <= 8192,
            f"checkpoint policy, tokenizer or split mismatch at {root}")
    generation = parts(root, training=recovery is not None) if native(root) else None
    hashes = {"state": digest(root / "state.json"),
              "model": archive(root / "model", MODEL | ARMS[arm], generation=generation)}
    if recovery is not None:
        # The trainer compares the peak after rounding it to binary32.
        peak = state["schedule"]["peak"]
        state["schedule"]["peak"] = unpack("f", pack("f", peak))[0]
        for key, value in recovery.items():
            require(state.get(key) == value, f"resume mismatch: {key}")
        require(state.get("training_seconds") is None, "timed checkpoint incompatible with step pilot")
        hashes["optimizer"] = archive(root / "optimizer", {"step": step}, moments=True, generation=generation)
    return hashes


def stage_data(root, length, steps, tokenizer, inspect=None):
    path = root / "dataset.json"
    meta = json.loads(path.read_bytes())
    batch = 8192 // length
    require(meta["sequence"] == length and meta["version"] == 1
            and meta["rows_per_update"] == batch and meta["vocab_size"] == MODEL["vocab"]
            and meta["tokenizer_sha256"] == tokenizer == digest(root / "tokenizer.json")
            and meta["split_sha256"] == digest(ROUTER_SPLIT), f"dataset metadata mismatch at {root}")
    shards = meta["shards"]
    require([s["split"] for s in shards] == ["validation", "train"], "expected validation then train")
    for s in shards:
        require(s["file"] == s["split"] + ".jsonl" and digest(root / s["file"]) == s["sha256"]
                and s["rows"] > 0 and s["valid_tokens"] > 0, f"invalid {s['split']} shard at {root}")
    train = shards[1]
    require(steps * batch <= train["rows"], f"insufficient training rows at {length}")
    provenance = root / "provenance.jsonl"
    require(digest(provenance) == meta["provenance_sha256"], "provenance changed")
    families = {"train": set(), "validation": set()}
    ids = set()
    prefix = []
    with provenance.open() as records:
        for s in shards:
            split = s["split"]
            for index in range(s["rows"]):
                row = json.loads(next(records, "null"))
                require(row and row["split"] == split and row["id"] not in ids, "bad row lineage")
                families[split].add(row["family"])
                ids.add(row["id"])
                if split == "train" and index < batch * steps:
                    prefix.append(row["id"])
        require(not records.readline(), "unexpected provenance suffix")
    valid = padded = 0
    counters = [(0, 0)]
    with (root / train["file"]).open() as stream:
        for i, line in enumerate(islice(stream, batch * steps), 1):
            row = json.loads(line)
            require(row["starts"] == [0] and row["id"] == prefix[i-1], "invalid context or row order")
            valid += validate_row(row, length, meta["vocab_size"])
            padded += length - row["tokens"].index(SPECIAL["eos"])
            if i % batch == 0:
                counters.append((valid, padded))
    require(len(counters) == steps + 1 and valid <= train["valid_tokens"], "invalid training prefix")
    if inspect is not None:
        subprocess.run([inspect, "inspect", root], stdout=subprocess.PIPE, check=True)
    return dict(sequence=length, dataset_sha256=digest(path), rows_per_update=batch,
                policy_sha256=meta["policy_sha256"], schedule_targets=train["valid_tokens"],
                validation_rows=min(16, shards[0]["rows"]), pilot_targets=valid,
                prefix_sha256=sha256(json.dumps(prefix).encode()).hexdigest()), counters, families


def resume_state(data, step, counters, args):
    require(type(step) is int and 0 < step < args.steps, "expected a partial checkpoint")
    peak = unpack("f", pack("f", args.peak_lr))[0]
    total = data["schedule_targets"]
    optimizer = OPTIMIZER | ({"checkpoint_ffn": True} if args.checkpoint_ffn else {})
    valid, padded = counters[step]
    return dict(sequence=data["sequence"], dataset_sha256=data["dataset_sha256"], seed=args.seed,
                rows_per_update=data["rows_per_update"], next_row=step*data["rows_per_update"],
                valid_tokens=valid, padded_positions=padded, optimizer=optimizer, step=step,
                schedule=dict(name="cosine", peak=peak, total=total, warmup=(total+99)//100, floor_ratio=0.1))


def plan(args):
    require(args.steps > 0 and 0 < args.peak_lr <= 1 and 0 <= args.seed < 2**64,
            "invalid steps, seed or learning rate")
    require(not args.output.exists() and not args.output.is_symlink(), "choose a fresh output root")
    if args.plan:
        require(not args.plan.resolve().is_relative_to(args.output.resolve()), "keep plan outside run root")
    path = args.datasets / str(LENGTHS[0]) / "tokenizer.json"
    require(Tokenizer.load(path).vocab_size == MODEL["vocab"], "expected frozen 16K tokenizer")
    tokenizer = digest(path)
    trainer = args.trainer.resolve()
    if args.inspect:
        require(trainer.is_file(), "trainer missing")
    plan = dict(version=1, mode="dry-run", seed=args.seed, steps=args.steps, peak_lr=args.peak_lr,
                checkpoint_ffn=args.checkpoint_ffn, positions_per_update=8192, tokenizer_sha256=tokenizer,
                trainer_sha256=digest(trainer) if trainer.is_file() else None, inspected=args.inspect,
                stages=[], commands=[])
    if args.resume:
        state = json.loads((args.resume / "state.json").read_bytes())
        require(state["sequence"] in LENGTHS and state["version"] in (1, 3), "unexpected resume model")
        arms = ["dense" if state["version"] == 1 else "hybrid"]
        lengths = (state["sequence"],)
    else:
        arms, lengths = ARMS, LENGTHS
        plan["foundation"] = checked_checkpoint(args.foundation, "dense", tokenizer)
    index = args.datasets / "index.json"
    frozen = json.loads(index.read_bytes()) if index.exists() else None
    if frozen is not None:
        plan["index_sha256"] = digest(index)
    train, valid = set(), set()
    previous = {arm: args.foundation for arm in arms}
    for n in lengths:
        root = (args.datasets / str(n)).resolve()
        data, counters, families = stage_data(root, n, args.steps, tokenizer, trainer if args.inspect else None)
        if frozen is not None:
            require(frozen["datasets"][str(n)] == data["dataset_sha256"]
                    and frozen["policy_sha256"] == data["policy_sha256"], "dataset index mismatch")
        train.update(families["train"])
        valid.update(families["validation"])
        require(train.isdisjoint(valid), "repository families cross validation boundary")
        plan["stages"].append(data)
        for arm in arms:
            dest = args.output.resolve() / arm / str(n)
            steps = args.steps
            if args.resume:
                expected = resume_state(data, state["step"], counters, args)
                plan["recovery"] = checked_checkpoint(args.resume, arm, tokenizer, expected)
                steps -= state["step"]
                init = ["--resume", str(args.resume.resolve())]
            else:
                init = ["--init-from", str(previous[arm].resolve())]
            argv = [str(trainer), "train", str(root), str(dest), "--model", "45m", "--steps", str(steps),
                    "--rows-per-update", str(data["rows_per_update"]), "--seed", str(args.seed),
                    "--peak-lr", str(args.peak_lr), "--schedule-targets", str(data["schedule_targets"]),
                    "--validation-rows", str(data["validation_rows"]), "--validate-initial",
                    "--metrics", str(dest / "metrics.jsonl"), "--interval", str(max(1, args.steps // 2)), *init]
            if arm == "hybrid":
                argv += ["--window", "512", "--global-every", "4"]
            if args.checkpoint_ffn:
                argv.append("--checkpoint-ffn")
            previous[arm] = dest / f"step-{args.steps}"
            plan["commands"].append(dict(arm=arm, sequence=n, argv=argv, checkpoint=str(previous[arm])))
    require(len({d["policy_sha256"] for d in plan["stages"]}) == 1 and data["policy_sha256"],
            "expected consistent frozen split policy")
    return plan
