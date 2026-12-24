"""Post-selection prompt diagnostics. Never used in training, selection or primary scores."""
import argparse
from pathlib import Path

from ..checkpoints import model_digest
from ..contracts import digest, require
from ..evaluation.runner import Checker
from .build import read_tasks
from .run import publish, read
from .score import predictions, judge, summarize

SUFFIX = " Return just the missing expression."


def rename(task, name):
    old = "fn " + task.get("name", "solve") + "("
    require(old in task["prefix"], "unexpected function name")
    return dict(task, name=name, prefix=task["prefix"].replace(old, "fn "+name+"("))


def rewrite(task):
    # Use only the public request. Preserve the numbers, variables and order.
    text = task["prompt"]
    for original, alternative in [
            ("The result should be ", "Provide "), ("Your function should return ", "Produce "),
            (" plus ", " added to "), (" times ", " multiplied by "),
            ("exceeds ", "is greater than "),
            ("is below ", "is less than "), ("otherwise", "else"),
            ("the sum of", "the total of"),
            ("the fixed expression", "the corrected expression"),
            ("Use the parameter", "Use the argument")]:
        text = text.replace(original, alternative)
    require(text != task["prompt"] and text.endswith(SUFFIX), "unchanged prompt")
    return dict(task, prompt=text)


def variants(main, challenges):
    familiar = [t for t in main if t["kind"] != "composition"]
    require(all(t["prompt"].endswith(SUFFIX) for t in familiar), "missing standard instruction")
    styled = [dict(t, prompt=t["prompt"]+SUFFIX) for t in challenges]
    return {
        "rename": [rename(t, "execute_task") for t in familiar],
        "reword": [rewrite(t) for t in familiar],
        "omit": [dict(t, prompt=t["prompt"].removesuffix(SUFFIX)) for t in familiar],
        "append": styled,
        "normalize": [rename(t, "solve") for t in styled],
    }


def measure(root):
    selected = (root / "SELECTED").read_text().strip()
    cp = root / selected
    require(read(root / "primary.json")["selected"] == str(cp), "primary results required")
    checker = Checker(True, 5)
    trials = variants(read_tasks(root, "test"), read_tasks(root, "challenge"))
    folder = root / "sensitivity"
    folder.mkdir(exist_ok=True)
    for key, tasks in trials.items():
        target = folder / (key+".json")
        if target.exists():
            continue
        rows = []
        for t, answer, n in predictions(root, cp, tasks):
            rows.append(dict(id=t["id"], kind=t["kind"], generated=answer,
                             exact=answer==t["answer"], status=judge(checker,t,answer),
                             stopped=n<t["max_new_tokens"]))
        publish(target, dict(scores=summarize(rows), rows=rows, selected=selected,
                             decoder_sha256=digest(root/"eval_cpu"),
                             model_sha256=model_digest(cp)))
        print(key, summarize(rows)["all"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    measure(cli.parse_args().root)
