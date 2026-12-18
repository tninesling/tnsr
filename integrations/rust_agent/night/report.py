"""Build the local, seven-page Rust research report from audited checkpoints."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import textwrap
from zoneinfo import ZoneInfo

from .analysis import collect, examples
from .graphics import (Book, NAMES, INK, JADE, BLUE, MUTED, ORANGE, FINE, MINT, WHITE, WARM, PALE,
                       clock, percent, ratio)
from .tasks import GROUPS, GOALS


def local(ts):
    return datetime.fromtimestamp(ts, ZoneInfo("America/Chicago")).strftime("%H:%M")


def cover(b, data, final):
    b.page("Overnight results", "How much Rust did it learn?", True)
    test = final["test"]["all"]
    hard = final["challenge"]["all"]
    variant = final["transfer"]["all"]
    model = final["path"].split("/")[0].split("-")[1].upper()
    b.para(50, 155, f"One local 16 GB GPU. Two model sizes. The selected {model} checkpoint was "
           "trained from scratch to fill in short Rust function bodies.", 565, 16, 22, WHITE)
    for x, score, label in [(50, test, "Main benchmark"), (268, variant, "New phrasing"), (481, hard, "Handwritten")]:
        b.text(x, 274, f"{percent(score):.1f}%", 43, MINT, "bold")
        b.text(x, 303, label, 15, WHITE, "bold")
        b.text(x, 326, ratio(score) + " passed", 12, WHITE, "mono")
    b.label(50, 404, "01    /    What the scores mean")
    b.para(50, 438, "Each problem gets one greedy answer. An isolated Rust compiler checks the "
           "completed function against hidden constant assertions. A compiling answer can still be wrong. "
           "Scores reflect short, synthetic edits within a 128-token context.", max_lines=4)
    b.label(50, 545, "02    /    Where the result changes")
    combo = final["test"]["composition"]
    simple = test["passed"] - combo["passed"]
    b.para(50, 579, f"The model solved {simple} of 480 tasks in six familiar families and "
           f"{combo['passed']} of 80 tasks using two reserved combinations. On independently worded "
           f"functions it solved {ratio(hard)}. These sets differ in both wording and difficulty. "
           "A gap is a warning about transfer, not an estimate of production reliability.", max_lines=4)
    b.line(50, 675, 670, 675)
    for x, val, label in [(50, clock(data["training_s"]), "GPU update time"),
                          (265, f'{data["lineage_rows"]:,}', "Examples seen by winner"),
                          (509, "67,200", "Training bank")]:
        b.text(x, 719, val, 24, INK, "bold")
        b.text(x, 742, label, 12, MUTED)
    b.note(777, "Decision for the next run",
           "Keep this checkpoint for local experiments. Prioritize transfer to new function shapes, "
           "real compiler diagnostics and repository edits before funding a multiday Rust agent run.", 102)


def benchmark(b, final):
    b.page("Scorecard", "Which skills cleared the targets?")
    b.para(50, 154, "The 560 problems were frozen before training. Each category has 80 cases. "
           "A vertical marker shows the aspirational pass@1 target. The filled bar shows measured passes.")
    b.header(224, [(50, "Rust problem"), (472, "Pass rate"), (552, "Goal"), (667, "Compiled")])
    for i, (k, target) in enumerate(zip(GROUPS, GOALS)):
        s = final["test"][k]
        y = 265+46*i
        color = JADE if percent(s) >= target else ORANGE
        b.text(50, y, NAMES[i], 13, INK, "bold")
        b.rect(207, y-10, 190, 10, FINE)
        b.rect(207, y-10, 1.90*percent(s), 10, color)
        x = 207 + 1.90*target
        b.line(x, y-15, x, y+4, INK, 1.7)
        b.text(472, y, f"{percent(s):.1f}%", 13, color, "code", True)
        b.text(552, y, f"{target}%", 12, MUTED, "mono", True)
        b.text(667, y, f"{s['compiled']}/80", 12, INK, "mono", True)
    total = final["test"]["all"]
    b.line(50, 564, 670, 564)
    b.text(50, 592, "Overall", 14, INK, "bold")
    b.text(207, 592, ratio(total)+" passed", 13, JADE, "code")
    b.text(472, 592, f"{percent(total):.1f}%", 14, INK, "code", True)
    b.text(667, 592, f"{total['compiled']}/560", 13, INK, "code", True)
    b.label(50, 646, "Failure accounting    /    first attempt")
    outcomes = total["outcomes"]
    for i, (label, status) in enumerate([("Test failure", "wrong"), ("Compiler error", "compile"),
                                        ("Invalid output", "invalid"), ("Timeout", "timeout")]):
        x = 50+158*i
        b.text(x, 690, outcomes.get(status, 0), 26, ORANGE, "bold")
        b.text(x, 715, label, 12, MUTED)
    n = sum(percent(final["test"][g]) >= target for g, target in zip(GROUPS, GOALS))
    b.note(757, f"{n} of 7 goals met",
           f"{total['stopped']} of 560 answers stopped before the generation limit. "
           f"{total['exact']} were byte-for-byte matches. Passing solutions may differ from the "
           "reference. The repair category supplies an error in the prompt and allows one answer.", 119)


def pilots(b, data):
    b.page("Size comparison", "What changed in 30 minutes?")
    runs = [r for r in data["runs"] if r["phase"] == "pilot"]
    colors = [JADE, BLUE]
    b.para(50, 152, "Each model started from random weights with seed 42. Both saw the same sequence of "
           "shuffled examples, in batches of 16. Validation and disk writes are excluded from training time.")
    for x, run, c in zip([468, 568], runs, colors):
        b.dot(x, 197, 4, c)
        b.text(x+10, 201, run["model"].upper(), 12, c, "bold")
    lines = [(color, [(p["seconds"]/60, percent(p["dev"]["all"])) for p in r["points"]])
             for r, color in zip(runs, colors)]
    b.plot(221, "Development pass@1    /    84 cases", lines, 30, 100, [0,25,50,75,100], "%", 128)
    lines = [(color, [(0, r["initial"])]+[(p["seconds"]/60, p["loss"]) for p in r["points"]])
             for r, color in zip(runs, colors)]
    b.plot(433, "Answer loss    /    log scale, nats per target", lines, 30, 10, [10,1,.1,.01,.001,.0001], "", 135, True)
    b.header(662, [(50,"Size"),(221,"Examples"),(370,"Targets/s"),(513,"Dev passes"),(670,"Final passes")])
    for i, run in enumerate(runs):
        p = run["points"][-1]
        y = 701 + 32*i
        b.text(50, y, run["model"].upper(), 14, colors[i], "bold")
        for x, val in [(221, f"{p['rows']:,}"), (370, f"{p['targets']/p['seconds']:,.0f}"),
                       (513, ratio(p["dev"]["all"])), (670, ratio(p["test"]["all"]))]:
            b.text(x, y, val, 13, INK, "mono", True)
    a, z = [next(p for p in r["points"] if p["step"] == 4000) for r in runs]
    b.note(770, "Same data    /    64,000 examples",
           f"At update 4,000, 32M solved {ratio(a['dev']['all'])} and 126M solved {ratio(z['dev']['all'])}. "
           "This controls exposure. The time comparison also captures differences in throughput. "
           "One seed cannot establish a reliable size ranking.", 111)


def phases(b, data, final):
    b.page("Curriculum", "How the checkpoint was chosen")
    b.para(50, 154, "Development performance determined the training branch and the release checkpoint. "
           "The final tasks stayed out of these decisions. Each stage began with a fresh optimizer and schedule.")
    b.header(220, [(50,"Stage"),(235,"Time"),(359,"Rows seen"),(493,"Dev peak"),(670,"Targets/s")])
    for i,r in enumerate(data["runs"]):
        y = 259+37*i
        p = r["points"][-1]
        n = max(sum(point[s]["all"]["passed"] for s in ("dev", "wide") if s in point)
                for point in r["points"])
        b.text(50,y,r["name"].upper(),12,INK,"code")
        for x,val in [(235,clock(p["seconds"])),(359,f"{p['rows']:,}"),
                      (493,f"{n}/{154 if 'wide' in p else 84}"),(670,f"{p['targets']/p['seconds']:,.0f}")]:
            b.text(x,y,val,12,INK,"mono",True)
    b.line(50, 432, 670, 432)
    b.label(50, 469, "A    /    Short completions")
    b.para(50, 494, "25,200 synthetic examples taught the model to read an instruction, fill a Rust body "
           "and stop. Only the answer and stop token contributed to loss. We carried forward each size's "
           "highest development pass count, breaking ties by lower loss.", size=13.5, leading=19)
    b.label(50, 577, "B    /    Broader signatures and wording")
    b.para(50, 602, "We added 42,000 verified cases, including two-argument functions, loops and two compiler "
           "error families. We compared both sizes using the original 84 development cases and 70 new ones. "
           "A tie favored the smaller model, then lower original development loss.", size=13.5, leading=19)
    b.label(50, 687, "C    /    Focused practice")
    focus = next((r for r in data["runs"] if r["phase"] == "repair"), None)
    if focus:
        b.para(50, 712, f"The {focus['model'].upper()} branch received more sampling weight on weak skills. "
               "Repair examples had weight four and combinations at least two. All broader and focused "
               "checkpoints remained eligible, allowing a rollback if focused practice hurt performance.",
               size=13.5, leading=19)
    b.note(792, "Selected path", "  >  ".join(data["lineage"]) +
           f"\n{data['lineage_targets']:,} supervised targets across {clock(data['lineage_s'])} of updates.", 92)


def samples(b, primary, hand):
    b.page("Generated code", "Inside three first attempts")
    b.para(50, 152, "Excerpts show the model's answer before any correction. The harness supplies the signature "
           "and braces. Each reference is one valid solution. Long lines wrap for display.")
    first = next((x for x in primary if x["status"] == "pass" and x["kind"]=="variants"), primary[0])
    second = next((x for x in primary if x["kind"]=="composition" and x["status"]!="pass"),
                  next(x for x in primary if x["kind"]=="composition"))
    third = next(x for x in hand if x["name"]=="sum_even")
    for i, task in enumerate((first,second,third)):
        y = 206 + i*228
        status = task["status"]
        tag = {"pass":"Passed","wrong":"Wrong result","compile":"Compiler error",
               "invalid":"Invalid output","timeout":"Timed out"}[status]
        b.rect(50, y, 620, 214, WHITE)
        b.label(64, y+21, f"0{i+1}   /   " + ("Handwritten" if i==2 else NAMES[GROUPS.index(task["kind"])]))
        b.text(653,y+21,tag.upper(),10.5,JADE if status=="pass" else ORANGE,"code",True)
        b.para(64,y+45,task["prompt"],585,12.5,15,max_lines=3)
        b.text(64,y+87,task["prefix"].strip(),11,INK,"code",limit=580)
        for j,(name,field) in enumerate([("MODEL","prediction"),("REFERENCE","answer")]):
            yy = y + 98 + j*55
            b.rect(64,yy,590,52,INK if not j else PALE)
            b.text(74,yy+17,name,9,MINT if not j else JADE,"code")
            code = task[field] or "(empty or invalid tokens)"
            wrapped = textwrap.wrap(" ".join(code.split()),width=76)
            if len(wrapped)>3:
                wrapped = wrapped[:3]
                wrapped[-1] = wrapped[-1][:66]+" [...]"
            for k,line in enumerate(wrapped):
                b.text(147,yy+15+k*14,line,10.6,WHITE if not j else INK,"mono",limit=497)


def transfer(b, data, final, hand):
    b.page("Generalization", "How far did the skills transfer?")
    b.para(50, 153, "The main test changes phrasing and reserves operand pairs. Its combination category adds "
           "two unseen operation trees. The expanded test changes wording and function names. The last "
           "suite is a deliberately small set of handwritten requests.", max_lines=4)
    b.header(242, [(50,"Category"),(315,"Main"),(469,"Expanded"),(663,"Handwritten")])
    for i,group in enumerate(GROUPS):
        y = 279+i*38
        b.text(50,y,NAMES[i],13,INK,"bold")
        for x,split in [(315,"test"),(469,"transfer"),(663,"challenge")]:
            s=final[split][group]
            b.rect(x-119,y-8,55,7,FINE)
            b.rect(x-119,y-8,.55*percent(s),7,JADE if split!="challenge" else BLUE)
            b.text(x,y,ratio(s),12,INK,"mono",True)
    b.line(50,529,670,529)
    b.label(50,566,"Handwritten problems    /    all 21 outcomes")
    for i,t in enumerate(hand):
        x=50+(i//7)*211
        y=596+(i%7)*21
        c=JADE if t["status"]=="pass" else ORANGE
        b.dot(x+4,y-4,3,c)
        b.text(x+15,y,t["name"],11.5,INK,"mono")
    b.label(50,757,"Green = passed      /      Orange = failed",MUTED)
    a,z=[r["points"][-1]["challenge"]["all"] for r in data["runs"] if r["phase"]=="pilot"]
    b.note(783,"Pilot comparison",
           f"The 30-minute 32M checkpoint passed {ratio(a)} handwritten requests. The 126M checkpoint "
           f"passed {ratio(z)}. The selected checkpoint passed {ratio(final['challenge']['all'])}. "
           "Each item moves this score by 4.8 percentage points.",103)


def close(b,data,final):
    b.page("Engineering notes", "What to carry into the next run")
    b.para(50,154,"The experiment measures short Rust completion from an instruction and a supplied "
           "signature. It does not measure repository navigation, editing across files, calling tools "
           "or running a cargo test suite.")
    total=sum(r["points"][-1]["rows"] for r in data["runs"])
    targets=sum(r["points"][-1]["targets"] for r in data["runs"])
    overhead=sum(r["wall"]-r["points"][-1]["seconds"] for r in data["runs"])
    b.label(50,248,"Compute ledger    /    Central time")
    for i,(name,value) in enumerate([
        ("First pilot to final scoring", f"{local(data['runs'][0]['start'])} to {local(data['finished'])}"),
        ("All training stages", f"{total:,} examples   /   {targets:,} targets"),
        ("Supervised share of 128 positions", f"{100*targets/(128*total):.1f}%"),
        ("Trainer setup, validation and checkpoint overhead",clock(overhead)),
        ("Local experiment directory",f"{data['bytes']/2**30:.1f} GiB")]):
        y=283+i*34
        b.text(50,y,name,13,INK)
        b.text(670,y,value,12,INK,"code",True,limit=320)
        b.line(50,y+11,670,y+11)
    b.label(50,469,"Framework priorities")
    b.para(50,494,"Reduce padding with length-aware batching and isolated attention across examples. "
           "Keep the cached decoder alive across a scoring suite. Add forward-only validation to avoid "
           "computing gradients that the trainer discards. The loss here includes answers and EOS only.",
           size=13.5,leading=19)
    b.label(50,588,"Interpreting the benchmark")
    b.para(50,613,"Each answer is checked by rustc in an isolated process with constant assertions. "
           "The checker limits syntax, generation length and time. It never runs generated binaries. "
           "Synthetic tasks share templates, training rows repeat and only one seed was used. "
           "Handwritten tasks include the motivating sum-even example. They are probes, not a blind external benchmark.",
           size=13.5,leading=19)
    b.rect(50,727,620,149,INK)
    b.label(66,752,"Try the saved model locally    /    from the tnsr root",MINT)
    b.text(66,783,'python3 -m integrations.rust_agent.night.ask "Find x times 7 plus 4"',12,WHITE,"mono",limit=584)
    b.text(66,815,"Checkpoint    data/rust-night/"+final["path"],11.5,MINT,"mono",limit=588)
    b.text(66,842,"Audit         data/rust-night/measurements.json",11.5,MINT,"mono")
    b.text(66,862,"The command prints Rust. Review the generated answer before use.",11,WHITE)


def render_report(root, data, path, preview=False, records=None):
    final = data["selected"]
    if records is None:
        records = [examples(root,final["path"],s) for s in ("test","challenge")]
    b = Book(path,preview)
    cover(b,data,final)
    benchmark(b,final)
    pilots(b,data)
    phases(b,data,final)
    samples(b,*records)
    transfer(b,data,final,records[1])
    close(b,data,final)
    b.c.save()


def build(root):
    from pypdf import PdfReader
    import subprocess
    data = collect(root)
    temp = root / "report.tmp.pdf"
    out = root / "rust-overnight.pdf"
    render_report(root,data,temp)
    pages = PdfReader(temp).pages
    if len(pages) != 7 or any(len(page.extract_text())<300 for page in pages):
        raise ValueError("PDF text or page count check failed")
    images = root / "pages"
    images.mkdir(exist_ok=True)
    subprocess.run(["pdftoppm", "-scale-to", "1100", "-png", temp, images/"page"], check=True)
    temp.replace(out)
    print("Ready for visual review", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    build(cli.parse_args().root)
