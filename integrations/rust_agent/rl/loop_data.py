"""Select an allowed training window, then bind every scored action to its prompt."""
from itertools import islice
import json
import math

from ..contracts import SPECIAL, digest, require
from ..evaluation.harness import render
from ..expansion import bridge, reward
from . import problems, rollouts
from .curriculum import TRAIN_PAIRS
from .sampling import sampling_plan as sampling_plan, temperature_for

# The original training generator emits 12 tasks per pair. The first 80 pairs
# belong to demonstrations. Never fall back to the generator's default offset.
RESERVED_START = TRAIN_PAIRS * 12
RESERVED_COUNT = (problems.SIZES["train"] - TRAIN_PAIRS) * 12
LADDER = ("reserved", "bridge", "reward-1", "reward-2", "reward-3", "reward-4")


def window(history, limit, bank):
    """Use the last batch's pass fraction to pick the next difficulty."""
    ladder = LADDER if bank else LADDER[:2]
    stage = "bridge"
    if history:
        previous = history[-1]
        index = ladder.index(previous["stage"])
        rate = previous["pass_fraction"]
        if rate < .25:
            index -= 1
        elif rate > .75:
            index += 1
        elif not previous["eligible"]:
            # All prompts tied, even though the overall pass rate looked good.
            index += 1 if index == 0 else -1
        stage = ladder[max(0, min(index, len(ladder)-1))]
    capacity = 2500 if stage.startswith("reward-") else RESERVED_COUNT
    visited = sum(r["stage"] == stage for r in history)
    # Include a short final window instead of repeatedly omitting the tail.
    start = (visited % math.ceil(capacity / limit)) * limit
    count = min(limit, capacity - start)
    if stage == "reserved":
        start += RESERVED_START
    return stage, dict(limit=count, offset=start, bridge=stage == "bridge",
                       level=int(stage[-1]) if stage.startswith("reward-") else None,
                       reward_bank=bank if stage.startswith("reward-") else None)


def selected(options):
    if options.get("bash_bank") is not None:
        from ..bash import reward as bash
        tasks, fingerprint = bash.load(options["bash_bank"], "train", options["tokenizer"])
        require(fingerprint == options["fingerprint"], "changed Bash inputs")
        start = options["offset"]
        batch = tasks[start:start + options["limit"]]
        require(start >= 0 and len(batch) == options["limit"], "outside Bash training pool")
        return batch
    if options["bridge"]:
        source = bridge.tasks()
    elif options["reward_bank"]:
        source = (t for t in reward.tasks() if t["level"] == options["level"])
    else:
        require(options["offset"] >= RESERVED_START, "demonstration pair")
        source = problems.tasks("train")
    start = options["offset"]
    rows = list(islice(source, start, start + options["limit"]))
    require(len(rows) == options["limit"] and all(t["split"] == "train" for t in rows),
            "outside the training bank")
    return rows


def verify_trace(group, statuses, temperature, task, codec, *, bash_task=False):
    if bash_task:
        from ..bash import reward as bash
        request = bash.render(task, codec)
    else:
        request = render(task, codec)
    require(group["prompt_ids"] == request["prompt_ids"] and group["temperature"] == temperature,
            "wrong prompt or sampling temperature")
    divergences = []
    for candidate, outcome in zip(group["candidates"], statuses, strict=True):
        ids = candidate["response_ids"]
        require(candidate["reward"] == float(outcome == "pass") and
                0 < len(ids) <= request["max_new_tokens"] and
                (len(ids) == request["max_new_tokens"] or ids[-1] == SPECIAL["eos"]) and
                SPECIAL["eos"] not in ids[:-1], "incorrect reward or stop action")
        if bash_task:
            require(all(type(i) is int and 0 <= i < codec.vocab_size for i in ids),
                    "invalid Bash action ID")
            try:
                edit = codec.decode(ids[:-1] if ids[-1] == SPECIAL["eos"] else ids).decode()
            except ValueError:
                edit = ""
            require(bash.status(task, edit) == outcome, "Bash action reward mismatch")
        old = candidate["old_logprobs"]
        ref = candidate["ref_logprobs"]
        require(len(ids) == len(old) == len(ref) and
                all(math.isfinite(x) and x <= 0 for x in old + ref),
                "log probabilities do not align with sampled actions")
        deltas = [r - p for p, r in zip(old, ref)]
        require(max(deltas) < 88, "sampled KL exceeds f32 range")
        divergences.append(sum(math.expm1(d) - d for d in deltas) / len(ids))
    return divergences


def audit(folder, report, expected, options, samples, codec):
    """Verify the scorer's complete report. Only mixed non-timeout groups may update."""
    persisted = json.loads((folder/"report.json").read_bytes())
    require(persisted == json.loads(json.dumps(report, allow_nan=False)), "changed report")
    require(all(report[k] == v for k, v in expected.items()), "rollout identity mismatch")
    plan = options.get("sampling_plan")
    require(report.get("sampling_plan") == plan, "changed sampling plan")
    usable = {}
    for n, (row, task) in enumerate(zip(report["groups"], selected(options), strict=True)):
        statuses = row["statuses"]
        require(row["id"] == task["id"] and len(statuses) == samples and
                row["passes"] == statuses.count("pass"), "unexpected training prompt or scores")
        temperature = temperature_for(plan, report["temperature"], task)
        if plan is not None:
            require(row["family"] == task["family"] and row["temperature"] == temperature
                    and row["first_seed"] == report["seed"] + n*samples,
                    "wrong group temperature or seed")
        if 0 < row["passes"] < samples and "timeout" not in statuses:
            usable[row["id"]] = (task, statuses, temperature)
    require(report["stats"] == rollouts.summarize(report["groups"], samples)
            and report["eligible_updates"] == len(usable), "inconsistent reward counts")
    path = folder/"groups.jsonl"
    if not usable:
        require(not path.exists(), "no eligible training groups")
        return None
    require(digest(path) == report["groups_sha256"], "changed training groups")
    estimates = []
    with path.open() as stream:
        for line in stream:
            group = json.loads(line)
            require(group["id"] in usable, "duplicate or ineligible group")
            task, statuses, temperature = usable.pop(group["id"])
            estimates.extend(verify_trace(group, statuses, temperature, task, codec,
                                          bash_task=options.get("bash_bank") is not None))
    require(not usable, "missing training groups")
    return sum(estimates) / len(estimates)
