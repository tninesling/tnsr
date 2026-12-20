"""Build the local Rust research report from audited checkpoints."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import textwrap

from .analysis import collect, examples
from .graphics import (Book, NAMES, INK, JADE, BLUE, MUTED, ORANGE, FINE, MINT, WHITE, PALE,
                       clock, percent, ratio)
from .tasks import GROUPS, GOALS


def utc_time(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%H:%M")


def cover(b, data, final):
    b.page("Overnight results", "How much Rust did it learn?", True)
    test = final["test"]["all"]
    hard = final["challenge"]["all"]
    variant = final["transfer"]["all"]
    model = final["path"].split("/")[0].split("-")[1].upper()
    b.para(50, 155, f"Two model sizes. The selected {model} checkpoint was "
           "trained from scratch to fill in short Rust function bodies.", 565, 16, 22, WHITE)
    for x, score, label in [(50, test, "Main benchmark"), (268, variant, "Expanded templates"), (481, hard, "Handwritten")]:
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
           "The gap shows why short synthetic edits alone cannot establish production reliability.", max_lines=4)
    b.line(50, 675, 670, 675)
    for x, val, label in [(50, clock(data["training_s"]), "GPU update time"),
                          (265, f'{data["lineage_rows"]:,}', "Examples seen by winner"),
                          (509, "67,200", "Training bank")]:
        b.text(x, 719, val, 24, INK, "bold")
        b.text(x, 742, label, 12, MUTED)
    b.note(777, "Recommendation    /    change the curriculum before scaling",
           "Use 32M to test a more varied curriculum. Defer a multiday run until the model can "
           "combine familiar operations in new ways and handle ordinary requests. Both sizes "
           "struggled with these skills.", 102)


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
    b.plot(433, "Answer loss    /    log scale, nats per target", lines, 30, 10, [10,1,.1,.01,.001,.0001,.00001], "", 135, True)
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
        base = next(p for r in data["runs"] for p in r["points"] if p["path"] == focus["parent"])
        n = sum(base[k]["all"]["passed"] for k in ("dev", "wide"))
        b.para(50, 712, f"The {focus['model'].upper()} branch passed {n} of 154 development cases before this stage. "
               f"Repair examples had weight {focus['weights'][5]} and combinations weight {focus['weights'][6]}. All broader and focused "
               "checkpoints remained eligible, allowing a rollback if focused practice hurt performance.",
               size=13.5, leading=19)
    b.note(792, "Selected path", "  >  ".join(data["lineage"]) +
           f"\n{data['lineage_targets']:,} supervised targets across {clock(data['lineage_s'])} of updates.", 92)


def samples(b, primary, hand, retry=None):
    b.page("Generated code", "Inside three first attempts")
    b.para(50, 152, "The harness supplies the signature and outer braces. Each status refers to the first "
           "attempt. The retry adds one instruction to the same request and is excluded from the score.")
    first = next((x for x in primary if x["status"] == "pass" and x["kind"]=="variants"), primary[0])
    second = next((x for x in primary if x["kind"]=="composition" and x["status"]=="wrong"),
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
        again = i == 2 and retry and retry["status"] == "pass"
        for j,(name,field) in enumerate([("MODEL","prediction"),("RETRY" if again else "REFERENCE","answer")]):
            yy = y + 98 + j*55
            b.rect(64,yy,590,52,INK if not j else PALE)
            b.text(74,yy+17,name,9,MINT if not j else JADE,"code")
            code = (retry["generated"] if again and j else task[field]) or "(empty or invalid tokens)"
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
    overlap = data["answer_overlap"]
    b.note(783,"Check for repeated answers",
           f"Training contained {overlap['test']} of 560 main reference bodies verbatim, "
           f"{overlap['transfer']} of 112 expanded bodies and {overlap['challenge']} of 21 handwritten bodies. "
           "No complete request and signature pair was repeated. Shared solution patterns were common.",103)


def sensitivity(b, data):
    b.page("Prompt sensitivity", "Does the wording change the code?")
    b.para(50,154,"These follow-up checks kept the chosen weights, required behavior, compiler tests "
           "and greedy decoding fixed. We altered one part of each of the 480 familiar requests. "
           "The original scores and the checkpoint choice stayed locked.")
    b.label(50,243,"Same 480 functions    /    first-attempt passes")
    checks = data["sensitivity"]
    main = data["selected"]["test"]
    original = main["all"]["passed"]-main["composition"]["passed"]
    rows = [("Original request", original, JADE), ("Rename solve to execute_task", checks["rename"]["all"]["passed"], BLUE),
            ("Rephrase selected words", checks["reword"]["all"]["passed"], BLUE),
            ("Remove final instruction", checks["omit"]["all"]["passed"], ORANGE)]
    for i,(name,n,color) in enumerate(rows):
        y = 286+45*i
        b.text(50,y,name,14,INK,"bold")
        b.rect(281,y-11,285,11,FINE)
        b.rect(281,y-11,n/480*285,11,color)
        b.text(670,y,f"{n}/480",14,color,"code",True)
    b.rect(50,467,620,123,INK)
    b.label(66,493,"Instruction removed in the last condition",MINT)
    b.text(66,528,"Return just the missing expression.",18,WHITE,"mono")
    b.para(66,557,"The Rust signature and prefix/suffix markers still delimit the hole. The rewording "
           "condition keeps this instruction and substitutes phrases such as 'is greater than' for 'exceeds'.",
           586,12.5,17,WHITE)
    b.label(50,635,"Can the same instruction rescue the 21 handwritten tasks?")
    a = data["selected"]["challenge"]["all"]["passed"]
    z = checks["append"]["all"]["passed"]
    c = checks["normalize"]["all"]["passed"]
    b.para(50,668,f"The original prompts produced {a} passes. Appending the instruction yielded {z}. "
           f"Adding it and renaming each function to solve yielded {c}. The sum_even retry on page 5 "
           f"used a loop body that occurred {data['sum_even_copies']} times in the training bank. "
           "That success alone cannot distinguish recall from generalization.")
    b.note(761,"What to try next",
           "Vary the instructions and function names independently while holding behavior fixed. "
           "Hold back entire operator trees, then score equivalent requests in several phrasings. "
           "Require improvement on both before extending the training budget.",119)


def outcomes(b, data):
    b.page("Paired tests", "Did more training help?")
    b.para(50,153,"After locking the choice, we scored the last checkpoint from each run on the same "
           "560 problems and 21 handwritten requests. The selected step can be earlier than the last "
           "step. All figures here count first-attempt passes.")
    b.header(239, [(50,"Endpoint"),(272,"Familiar"),(405,"Combinations"),(522,"Main"),(667,"Handwritten")])
    for i,run in enumerate(data["runs"]):
        point = run["points"][-1]
        y = 276+i*39
        test = point["test"]
        easy = test["all"]["passed"] - test["composition"]["passed"]
        b.text(50,y,run["name"].upper(),12,INK,"code")
        for x,v in [(272,f"{easy}/480"),(405,ratio(test["composition"])),(522,ratio(test["all"])),
                    (667,ratio(point["challenge"]["all"]))]:
            b.text(x,y,v,12,JADE if x==522 else INK,"code" if x==522 else "mono",True)
    b.line(50,452,670,452)
    model = next(r["model"] for r in data["runs"] if r["phase"] == "repair")
    b.label(50,490,"Before and after focused practice    /    "+model)
    totals = data["paired"]
    pieces = [("Kept passing",totals["kept"],JADE),("Gained",totals["gained"],BLUE),
              ("Lost",totals["lost"],ORANGE),("Still failing",totals["missed"],MUTED)]
    start = 50
    for i, (name,n,col) in enumerate(pieces):
        width = 620*n/560
        b.rect(start,516,width,21,col)
        start += width
        x = 50 + 157*i
        b.text(x,579,n,24,col,"bold")
        b.text(x,603,name,12,MUTED)
    focus = next(r for r in data["runs"] if r["phase"] == "repair")
    last = focus["points"][-1]
    picked = data["selected"]
    b.para(50,646,"The bars compare the broader starting checkpoint with the last focused update. "
           f"The checkpoint chosen on development data scored {ratio(picked['test']['all'])} on the main test. "
           f"The last focused checkpoint scored {ratio(last['test']['all'])}. "
           "The extra training did not produce a steady improvement.",
           size=13.5,leading=19)
    b.note(746,"How to read the size comparison",
           "126M led at both matched stage endpoints on the main test. Its single handwritten success "
           "was sum_even, whose body appeared in training. Neither size solved the reserved combinations. "
           "The broader stages started from different pilot steps. One seed and shared templates limit "
           "what we can conclude about capacity.",132)


def close(b,data,final):
    b.page("Engineering notes", "What to carry into the next run")
    b.para(50,154,"The experiment measures short Rust completion from an instruction and a supplied "
           "signature. It does not measure repository navigation, editing across files, calling tools "
           "or running a cargo test suite.")
    total=sum(r["points"][-1]["rows"] for r in data["runs"])
    targets=sum(r["points"][-1]["targets"] for r in data["runs"])
    overhead=sum(r["wall"]-r["points"][-1]["seconds"] for r in data["runs"])
    b.label(50,248,"Compute ledger    /    UTC")
    for i,(name,value) in enumerate([
        ("First pilot to primary comparisons", f"{utc_time(data['runs'][0]['start'])} to {utc_time(data['finished'])}"),
        ("All training stages", f"{total:,} examples   /   {targets:,} targets"),
        ("Supervised share of 128 positions", f"{100*targets/(128*total):.1f}%"),
        ("Trainer setup, validation and checkpoint overhead",clock(overhead)),
        ("Local experiment directory",f"{data['bytes']/2**30:.1f} GiB")]):
        y=283+i*34
        b.text(50,y,name,13,INK)
        b.text(670,y,value,12,INK,"code",True,limit=320)
        b.line(50,y+11,670,y+11)
    b.label(50,462,"Where the 128 positions went")
    pad = sum(r["points"][-1]["padding"] for r in data["runs"])
    fractions = [targets/(128*total),1-(targets+pad)/(128*total),pad/(128*total)]
    x = 50
    for i,(label,color,share) in enumerate(zip(("Supervised","Masked prompt","Padding"),
                                              (JADE,BLUE,MUTED),fractions)):
        b.rect(x,479,620*share,13,color)
        x += 620*share
        b.text(50+i*210,512,f"{label}   {share:.1%}",12,color,"code")
    b.para(50,544,"Start with length-aware batching and attention boundaries that isolate packed examples. "
           "The scorer already reuses a cached decoder. Forward-only validation would avoid discarded gradients, "
           "but training overhead was small here.",size=13.5,leading=18)
    b.label(50,615,"Interpreting the benchmark")
    b.para(50,640,"Each answer is checked by rustc in an isolated process with constant assertions. "
           "The checker limits syntax, generation length and time. It never runs generated binaries. "
           "Synthetic tasks share templates, training rows repeat and only one seed was used. "
           "Handwritten tasks include the motivating sum-even example. They serve as diagnostics only.",
           size=13.5,leading=19)
    b.rect(50,727,620,149,INK)
    b.label(66,752,"Try the saved model locally    /    from the tnsr root",MINT)
    b.text(66,778,'python3 -m integrations.rust_agent.night.ask --name sum_even \\',12,WHITE,"mono")
    b.text(66,796,'  --argument "values: &[i32]" "Return the sum of all even numbers."',12,WHITE,"mono")
    b.text(66,820,"The default adds the instruction from page 7. Append --raw to omit it. Review before use.",11,WHITE)
    b.text(66,845,"Checkpoint    data/rust-night/"+final["path"],11.5,MINT,"mono",limit=588)
    b.text(66,863,"Audit         data/rust-night/measurements.json",11.5,MINT,"mono")


def render_report(root, data, path, preview=False, records=None):
    final = data["selected"]
    if records is None:
        records = [examples(root,final["path"],s) for s in ("test","challenge")]
    finished = datetime.fromtimestamp(data["finished"], timezone.utc)
    b = Book(path, preview, 7 + int("paired" in data) + int("sensitivity" in data),
             run_date=finished.strftime("%Y-%m-%d UTC"))
    cover(b,data,final)
    benchmark(b,final)
    pilots(b,data)
    phases(b,data,final)
    samples(b,*records,retry=data.get("sum_even_retry"))
    transfer(b,data,final,records[1])
    if "sensitivity" in data:
        sensitivity(b,data)
    if "paired" in data:
        outcomes(b,data)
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
    expected = 7 + int("paired" in data) + int("sensitivity" in data)
    if len(pages) != expected or any(len(page.extract_text())<300 for page in pages):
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
