"""Validate and compare checkpoints at fixed step and active-time milestones."""
import json
import math

from ..checkpoints import parts
from ..rl.checkpoint import native
from ..contracts import require


def verify_checkpoint(folder, plan, arm, step, targets, elapsed):
    cp = folder/f"step-{step}"
    state = json.loads((cp/"state.json").read_bytes())
    opt = state["optimizer"]
    scale = plan["scales"][arm]
    require(state["dataset_sha256"] == plan["dataset_sha256"]
            and state["tokenizer_sha256"] == plan["tokenizer_sha256"]
            and state["schedule"]["total"] == plan["schedule_targets"]
            and state["step"] == step and state["valid_tokens"] == targets
            and state["rows_per_update"] == 8 and state["next_row"] == step*8
            and state["seed"] == 42 and state["sequence"] == 1024
            and math.isclose(state["training_seconds"], elapsed)
            and opt["name"] == ("AdamW" if scale is None else "Muon")
            and (scale is None or opt["muon"]["lr_scale"] == scale),
            f"checkpoint mismatch at {cp}")
    if native(cp):
        parts(cp, training=True)
        return
    for part in ("model", "optimizer"):
        require((cp/part/"weights.f32").stat().st_size > 0 and (cp/part/"manifest.json").is_file(),
                f"missing {part} archive at {cp}")


def summarize(folder, plan, arm):
    """A timed milestone is the first complete update crossing its deadline."""
    step = targets = 0
    elapsed = 0.0
    validation = {}
    points = {"initial": dict(step=0, targets=0, seconds=0, targets_s=None)}
    with (folder/"metrics.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            require(all(math.isfinite(x) for x in r.values() if isinstance(x, float))
                    and r["loss"] is not None and r["seconds"] > 0,
                    "invalid loss or timing")
            if r["split"] == "validation":
                losses = validation.setdefault(step, {})
                i = r["group"]
                require(r["step"] == step and 0 <= i < len(plan["groups"]) and i not in losses,
                        "unexpected validation step or group")
                losses[i] = r["loss"]
                continue
            step += 1
            batch = r["causal_targets"] + r["infill_targets"]
            require(0 < batch <= 8192, "invalid training target count")
            targets += batch
            require(r["split"] == "train" and r["step"] == step and r["valid_tokens"] == targets
                    and math.isfinite(r["gradient_norm"]) and math.isfinite(r["learning_rate"])
                    and elapsed < plan["seconds"][-1], "invalid train metric or step sequence")
            previous = elapsed
            elapsed += r["seconds"]
            labels = [f"{t}s" for t in plan["seconds"] if previous < t <= elapsed]
            if step in plan["steps"]:
                labels.append(f"step {step}")
            if labels:
                verify_checkpoint(folder, plan, arm, step, targets, elapsed)
                for label in labels:
                    points[label] = dict(step=step, targets=targets, seconds=elapsed, targets_s=targets/elapsed)
    require(len(points) == 1 + len(plan["seconds"]) + len(plan["steps"]),
            "missing checkpoint, increase time budget or reduce fixed steps")
    for point in points.values():
        losses = validation.get(point["step"], {})
        require(len(losses) == len(plan["groups"]), "missing validation group")
        point["loss"] = {name: losses[i] for i, name in enumerate(plan["groups"])}
    return points


def compare(plan, results):
    lines = ["# 126M optimizer comparison", "",
             "Times and rates use active training updates. Validation, setup and saving are excluded.",
             "Memory is the peak sampled across the whole device during each arm.",
             "Muon 1.5× tests sensitivity to the matrix update scale. Each arm uses seed 42.", "",
             "| Arm | Wall seconds | Peak MiB |", "|---|---:|---:|"]
    for arm in plan["commands"]:
        run = results[arm]
        lines.append(f"| {arm} | {run['wall_seconds']:.1f} | {run['peak_device_mib']} |")
    labels = ["initial"] + [f"step {n}" for n in plan["steps"]] + [f"{t}s" for t in plan["seconds"]]
    lines += ["", "## Validation loss by group", "",
              "| Match | Arm | Step | Targets | Active seconds | Targets/s | " + " | ".join(plan["groups"]) + " |",
              "|---|---|" + "---:|"*(4+len(plan["groups"]))]
    for label in labels:
        rows = [(arm, results[arm]["checkpoints"][label]) for arm in plan["commands"]]
        if label.startswith("step"):
            require(len({r["targets"] for _, r in rows}) == 1, f"unmatched targets at {label}")
        for arm, r in rows:
            rate = f"{r['targets_s']:.0f}" if r["targets_s"] is not None else "—"
            losses = " | ".join(f"{r['loss'][g]:.5f}" for g in plan["groups"])
            lines.append(f"| {label} | {arm} | {r['step']} | {r['targets']} | {r['seconds']:.3f} | {rate} | {losses} |")
    return "\n".join(lines)+"\n"
