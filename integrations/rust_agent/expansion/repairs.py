"""Create synthetic, training-only Rust repair and algorithm rows. Never execute binaries."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
import re
import subprocess
from tempfile import TemporaryDirectory

from ..contracts import digest, require
from ..evaluation.runner import bounded, compiler_command
from .repairs_tasks import SPECS, task


# Each defect occurs once in the body. Use separate crates for distinct
# classes so an early error in name resolution cannot mask borrow checking.
def break_body(body, defect):
    name = "lo" if "let mut lo =" in body else "i"
    index = re.search(r"\ba\[([^\]]+)\]", body)[1]
    parts = {
        "immutable": (f"let mut {name} =", f"let {name} ="),
        "method": ("a.len()", "a.length()"),
        "field": ("a.len()", "a.len"),
        "missing_name": (f"a[{index}]", f"items[{index}]"),
        "signed_index": (f"a[{index}]", f"a[({index}) as i32]"),
        "borrow_index": (f"a[{index}]", f"a[&({index})]"),
        "arity": ("a.len()", f"a.len({name})"),
        "deref": (f"a[{index}]", f"*a[{index}]"),
        "called_slice": (f"a[{index}]", f"a({index})"),
        "length": ("a.len()", "a.len() as i32"),
        "unit": (body, body + ";"),
        "result": (body, body.rsplit("\n", 1)[0] + "\n(" + body.splitlines()[-1] + ") > 0"),
        "unsized": ("a.len()", "a.len() as [usize]"),
        "missing_call": ("a.len()", "a.size()"),
        "immutable_copy": (f"let mut {name} =", f"let mut {name}: bool ="),
        "wrong_slice": (f"a[{index}]", f"a[{index}..]"),
    }
    before, after = parts[defect]
    require(before in body, f"missing target for {defect}")
    return body.replace(before, after, 1)


DEFECTS = ("immutable", "method", "field", "missing_name", "signed_index", "borrow_index",
           "arity", "deref", "called_slice", "length", "unit", "result", "unsized",
           "missing_call", "immutable_copy", "wrong_slice")


def generate():
    rows = []
    for j, family in enumerate(SPECS):
        for k in range(1000):
            p, d = k // 8 + 1, k % 8 + 2
            prompt, answer, checks = task(family, p, d)
            ident = f"rust-alg-{family}-{p}-{d}"
            require(len({y for _,y in checks}) > 1, f"constant tests for {ident}")
            row = dict(id=ident, family=family, prompt=prompt, kind="algorithm",
                       signature=f"fn {family}(a: &[i32]) -> i32", answer=answer, checks=checks)
            if (j + k) % 3:
                defect = DEFECTS[(j*13+k) % len(DEFECTS)]
                row.update(kind="repair", defect=defect, broken=break_body(answer, defect))
            rows.append(row)
    for key in ("id", "prompt", "answer"):
        require(len({r[key] for r in rows}) == len(rows), f"duplicate {key}")
    return rows


def crate(rows, broken):
    lines = []
    for i, r in enumerate(rows):
        body = r["broken"] if broken else r["answer"]
        keyword = "" if broken else "const "
        code = f"mod m{i} {{ {keyword}{r['signature']} {{ {body} }}"
        if not broken:
            # Exercise the exact answer in a const context without running native code.
            for a, expected in r["checks"]:
                code += f" const _: () = assert!({r['family']}(&{a}) == {expected});"
        lines.append(code.replace("\n", " ") + " }")
    return ("\n".join(lines) + "\n").encode()


def verify_answers(command, rows):
    for start in range(0, len(rows), 64):
        group = rows[start:start+64]
        code, _, errors = bounded(command, crate(group, False), 15, compiler=True)
        require(code == 0, f"invalid references at {start} ({group[0]['id']}): {errors}")


def diagnostics(command, rows):
    """Capture one primary rustc short-format diagnostic per broken function."""
    code, _, errors = bounded(command, crate(rows, True), 15, compiler=True)
    require(code == 1, f"compiler failure or accepted mutant ({rows[0]['id']}): {errors}")
    messages = {}
    for line in errors.decode().splitlines():
        match = re.fullmatch(r"<anon>:(\d+):\d+: (error\[(E\d+)\]: .+)", line)
        if match:
            messages.setdefault(int(match[1]), (match[2], match[3]))
    # The bounded compiler transport caps stderr at 4 KiB. Retry smaller groups
    # instead of accepting incomplete diagnostics or dropping a row.
    if len(messages) != len(rows) or len(errors) >= 4096:
        require(len(rows) > 1, f"no diagnostic for {rows[0]['id']}: {errors}")
        mid = len(rows) // 2
        diagnostics(command, rows[:mid])
        diagnostics(command, rows[mid:])
        return
    for i, row in enumerate(rows, 1):
        diagnostic, error = messages[i]
        row.update(diagnostic=diagnostic, error=error)
        row["prompt"] = (f"Repair this Rust body. {row['prompt']}\n"
                         f"{row['broken']}\nrustc: {diagnostic}\nReturn just the fixed body.")


def prepare(out):
    require(not out.exists(), "choose a fresh destination")
    rows = generate()
    command = compiler_command(True)
    groups = defaultdict(list)
    for row in rows:
        if row["kind"] == "repair":
            groups[row["defect"]].append(row)
    for defect, group in groups.items():
        for start in range(0, len(group), 16):
            diagnostics(command, group[start:start+16])
        print(defect, Counter(row["error"] for row in group), flush=True)
    verify_answers(command, rows)
    Random(5272).shuffle(rows)
    summary = dict(
        version=1, source="Local deterministic Rust templates with synthetic integer inputs",
        split="train", permitted_use="local-training", shuffle_seed=5272,
        generator_sha256=digest(Path(__file__)), tasks_sha256=digest(Path(__file__).with_name("repairs_tasks.py")),
        rustc=subprocess.check_output(["rustc", "-V"], text=True).strip(), rows=len(rows),
        kinds=Counter(r["kind"] for r in rows),
        families=Counter(r["family"] for r in rows),
        defects=Counter(r["defect"] for r in rows if "defect" in r),
        diagnostics=Counter(r["error"] for r in rows if "error" in r),
        reference_assertions=sum(len(r["checks"]) for r in rows),
        verification="Bubblewrap rustc metadata only. One line per module. Original body in const fn with eight Python-computed expected results. Broken body must trigger a numbered diagnostic at its own line.",
        limitations="Synthetic parameters within 15 reusable algorithm patterns. Finite input checks are incomplete. A single defect can cause multiple diagnostics. Prompts contain only the first short error per function.",
    )
    require(summary["kinds"] == {"algorithm": 5000, "repair": 10000}, "unexpected totals")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp)
        train = path/"train.jsonl"
        with train.open("x") as f:
            for row in rows:
                print(json.dumps(row, separators=(",",":")), file=f)
        summary["sha256"] = digest(train)
        (path/"report.json").write_text(json.dumps(summary, indent=2)+"\n")
        path.rename(out)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    prepare(parser.parse_args().out)
