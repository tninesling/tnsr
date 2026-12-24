"""Score fixed Rust tasks with the same decoder and compiler isolation in every arm."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

from ..checkpoints import model_digest
from ..contracts import Tokenizer, digest, require
from ..evaluation.harness import render
from ..evaluation.runner import Checker
from ..night.build import read_tasks
from ..night.score import judge, predictions, summarize
from . import trees
from .sft import SEQUENCE, SUFFIX

DEV = ("dev","wide","tree_dev")
FINAL = ("test","transfer","fresh","challenge","bare")


def tasks(root, split, codec):
    if split in ("tree_dev","fresh"):
        examples = trees.read(root, split)
    else:
        examples = read_tasks(root, "test" if split=="bare" else split)
    for record in examples:
        if split=="bare":
            record["prompt"] = record["prompt"].removesuffix(SUFFIX)
        # Keep budget independent of the reference. The mixed tokenizer makes a
        # few loop bodies longer than the overnight 48-token generation cap.
        n = len(render(record,codec)["prompt_ids"])
        record["max_new_tokens"] = min(64, SEQUENCE-n)
        require(len(codec.encode(record["answer"].encode())) < record["max_new_tokens"],
                "budget would truncate the reference")
    return examples


def score(root, checkpoint, split):
    target = checkpoint/(split+".json")
    require(not target.exists(), "score exists")
    started = time.monotonic()
    records = tasks(root, split, Tokenizer.load(root/"tokenizer.json"))
    checker = Checker(True, 5)
    rows = []
    for task, edit, n in predictions(root, checkpoint, records):
        status = judge(checker, task, edit)
        rows.append(dict(id=task["id"], kind=task["kind"], tree=task.get("tree"),
                         generated=edit, tokens=n, stopped=n<task["max_new_tokens"],
                         status=status, exact=edit==task["answer"]))
    result = dict(checkpoint=str(checkpoint), split=split, decoder_sha256=digest(root/"eval_cpu"),
                  tasks_sha256=sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
                  model_sha256=model_digest(checkpoint), rows=rows,
                  scores=summarize(rows), seconds=time.monotonic()-started)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(target)
    print(checkpoint, split, result["scores"]["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("splits",nargs="+",choices=DEV+FINAL)
    args=parser.parse_args()
    for split in args.splits:
        score(args.root, args.checkpoint, split)
