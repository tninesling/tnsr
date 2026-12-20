"""Evaluate paired behavior changes and write a live local experiment summary."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from ..contracts import require
from .contrast import evaluate
from .followup import assess, train
from .overnight import read


def table(head, rows):
    return "\n".join(["| "+" | ".join(head)+" |", "|:---|"+"---:|"*(len(head)-1),
                      *["| "+" | ".join(map(str,r))+" |" for r in rows]])


def report(root, status):
    sections = ["# Rust model follow-up · December 18, 2026", status,
                "The experiment uses development data only. The transfer panel and final tests remain sealed. "
                "Each checkpoint is separate. The GRPO child received two optimizer steps on one batch "
                "of 11 mixed-reward groups from training pairs excluded from supervised learning."]
    summary = []
    for label in ("grounded","step-64","grpo-64","step-374","64m-sft","32m-sft","paired"):
        paths = [root/f"{label}-dev-{level}/report.json" for level in (1,2)]
        if not all(p.exists() for p in paths):
            continue
        raw = [read(p) for p in paths]
        require(raw[0]["model_sha256"] == raw[1]["model_sha256"]
                and all(r["split"]=="dev" and r["stats"]["attempts"]==96 for r in raw),
                "inconsistent probes")
        stats = [r["stats"] for r in raw]
        summary.append([label, *[str(s["outcomes"].get("pass", 0))+"/96" for s in stats],
                        str(sum(s["first_pass"] for s in stats))+"/24"])
    sections += ["## Familiar prompt templates",
                 "Each level has 12 prompts with unseen parameter pairs and eight samples per prompt. "
                 "Only the first response contributes to the first-try column.",
                 table(["Checkpoint","Level 1","Level 2","First try"],summary)]
    contrasts = []
    for p in sorted(root.glob("*-contrast.json")):
        data = read(p)
        contrasts.append([p.name.removesuffix("-contrast.json"),
                          *[str(data["counts"][k].get("pass",0))+"/48" for k in
                            ("original","paraphrase","changed")], data["unchanged"], data["both"]])
    sections += ["## Following changed requirements",
                 "Greedy generation on 48 different development cases. Each reworded prompt has a second "
                 "version that requires different behavior. The Identical column counts matching outputs for those "
                 "two versions. The Both correct column counts pairs where both solutions passed. "
                 "The paired follow-up was designed after inspecting this panel, so treat it as development feedback.",
                 table(["Checkpoint","Original","Reworded","Changed","Identical","Both correct"],contrasts)]
    results = read(root/"progress.json") if (root/"progress.json").exists() else {}
    sections += ["## Size and retention",
                 "Fresh models share a tokenizer, seed, row order and 74,065,483-target schedule. "
                 "The budget allows up to 14,000 updates per size. A shorter run retains the same schedule. "
                 "The retention branch, if present, starts from the existing 32M focused checkpoint "
                 "and deliberately revisits Rust examples with more reading. "
                 "Loss is in nats per target token. Lower is better."]
    runs = []
    for name, task in results.items():
        if isinstance(task, dict) and "final" in task:
            runs.append([name, f"{task['targets']:,}", f"{task['seconds_per_update']:.3f}",
                         *[f"{task['final'][k]:.3f}" for k in ("english","papers","rust","infill")]])
    if runs:
        sections.append(table(["Segment","Cumulative targets","s/update","English","Papers","Rust","Infill"],runs))
        sections.append("The instruction-tuned checkpoints use 512 positions and different validation examples. "
                        "Compare these checkpoints with each other. Use the 1,024-position groups for the base models.")
    apollo = []
    for p in [root.parent/"run/focused-loss.json", *sorted(root.glob("*-loss.json"))]:
        data = read(p)
        s = data["scores"]["all"]
        completion = p.with_name(p.name.replace("-loss.json","-original.json"))
        generated = read(completion)["scores"]["all"] if completion.exists() else {}
        apollo.append([p.name.removesuffix("-loss.json"),s["n"],f"{s['nats_per_token']:.4f}",
                       generated.get("stopped","—"), generated.get("exact","—")])
    sections += ["## Apollo development results",
                 "Reference loss measures prediction with the correct preceding tokens provided. "
                 "Only two of the 100 tasks have executable checks. Stopping and exact matches are "
                 "separate greedy generation measurements. A dash means generation was not evaluated.",
                 table(["Checkpoint","Tasks","Reference loss","Stopped","Exact"],apollo),
                 "[Training progress](progress.json) · [Training log](tnsr-rust-followup-1218.log) · "
                 "[Policy update](policy-update.log) · [Targeted checkpoint](targeted/step-374)"]
    errors = {k:v for k,v in results.items() if k.endswith("-evaluation") and v!="complete"}
    if errors:
        sections.append("Evaluation errors\n\n"+json.dumps(errors))
    tmp = root/"STUDY.tmp"
    tmp.write_text("\n\n".join(sections)+"\n")
    tmp.replace(root/"STUDY.md")


def main(night, trainer, decoder, deadline, service):
    root = night/"followup"
    store = night.parent
    require(0 < deadline-time.time() <= 10800, "outside allocation")
    tok = store/"runs/rust-day/tokenizer.json"
    report(root, "Size comparison in progress.")
    while time.time() < deadline-120:
        active = subprocess.run(["systemctl","--user","is-active","--quiet",service]).returncode == 0
        for model in ("64m","32m"):
            label = model+"-sft"
            cp = root/label/"step-374"
            path = root/f"{label}-contrast.json"
            if (cp/"state.json").exists() and not path.exists() and deadline-time.time() > 300:
                try:
                    evaluate(cp, decoder, tok, path, 3)
                except Exception as exc:
                    print("Contrast check failed", label, exc, flush=True)
                    raise
        report(root, "Size comparison in progress.")
        if not active:
            break
        time.sleep(30)
    else:
        report(root, "Time limit near. See the last saved checkpoints.")
        return
    done = (root/"tnsr-rust-followup-1218.log").read_text().rstrip().endswith("Training complete")
    if not done or deadline-time.time() < 520:
        report(root, "Paired stage skipped. Check the main run log and remaining time.")
        return
    report(root, "Size comparison complete. Running the paired instruction study.")
    pack = root/"paired-pack"
    steps = read(pack/"dataset.json")["steps"]
    result = train(root, trainer, "paired", "32m", pack, 0, steps, [100],
                   root/"targeted/step-374", "1e-5")
    (root/"paired-summary.json").write_text(json.dumps(result, indent=2)+"\n")
    cp = root/"paired"/f"step-{steps}"
    evaluate(cp, decoder, tok, root/"paired-contrast.json", 3)
    report(root, "Paired behavior checks complete. Running final CPU evaluations.")
    assess(store,root,decoder,"paired",cp,True)
    report(root, "All training stages finished. See the tables for available evaluations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("night","trainer","decoder"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--service", required=True)
    parser.add_argument("--deadline", type=int, required=True)
    main(**vars(parser.parse_args()))
