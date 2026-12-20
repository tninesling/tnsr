"""Write the matched-step results and distinguish active-time checkpoints."""
import json


def table(head, rows):
    return "\n".join(["| "+" | ".join(head)+" |", "|:---|"+"---:|"*(len(head)-1),
                      *["| "+" | ".join(map(str, r))+" |" for r in rows]])


def publish(root, plan, stages):
    def write(name, text):
        tmp = root/(name+".tmp")
        tmp.write_text(text+"\n")
        tmp.replace(root/name)
    write("results.json", json.dumps(stages, indent=2, allow_nan=False))
    complete = sum(bool(v.get("complete")) for v in stages.values())
    sections = ["# Rust loop study", f"{complete} of 12 stages complete. Seed {plan['seed']}."]
    if plan["smoke"]:
        sections.append("Smoke mode checks execution only. No development scores were collected.")
    else:
        sections.append("The primary outcome is passing both versions of a changed requirement "
                        "after paired supervision. Each condition uses the same 48 development cases. "
                        "An identical answer to both versions ignores the change. This panel informed "
                        "the paired curriculum and does not measure transfer to new task families.")
    losses, pairs, times = [], [], []
    for label, entry in stages.items():
        final = entry["validation"][max(entry["validation"])]
        losses.append([label, f"{entry['targets']:,}", f"{entry['targets_per_second']:,.0f}",
                       round(entry["wall_seconds"], 1), entry["sampled_peak_mib"] or "—",
                       *[round(final[k], 4) if k in final else "—"
                         for k in ("english", "papers", "rust", "infill")],
                       round(entry["apollo"], 4) if "apollo" in entry else "—"])
        if "contrast" in entry:
            pairs.append([label, *[entry["contrast"][k] for k in
                                    ("original","paraphrase","changed","unchanged","both")]])
        if "snapshot" in entry and not plan["smoke"]:
            t = entry["snapshot"]
            times.append([label, t["step"], t["targets"], round(t["seconds"], 3),
                          round(t["validation"]["rust"], 4), round(t["validation"]["infill"], 4)])
    if pairs:
        sections += ["## Greedy hidden-check successes out of 48",
                     table(["Stage","Original","Reworded","Changed","Identical outputs","Both pass"], pairs)]
    sections += ["## Matched training targets",
                 "Compare losses within a stage. Lower is better. Targets per second use active updates. "
                 "Training wall seconds also include setup, cooling, checkpointing and validation. "
                 "VRAM is the highest process sample in MiB at two-second intervals. "
                 "Dashes mark unavailable measurements.",
                 table(["Stage","Targets","Targets/s","Wall s","VRAM","English","Papers","Rust",
                        "Fill-in","Apollo loss"], losses)]
    if times:
        sections += ["## Base validation at matched active training time",
                     f"First complete update at or after {plan['snapshot_seconds']} seconds. "
                     "This excludes cooling, checkpointing, validation, and startup.",
                     table(["Stage","Step","Targets","Active s","Rust","Fill-in"], times)]
    write("STUDY.md", "\n\n".join(sections))
