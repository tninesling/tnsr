"""Balanced subject-number minimal pairs. No fine-tuning on these prompts."""
import argparse
import json
from pathlib import Path
import subprocess

from ..checkpoints import model_digest
from ..contracts import SPECIAL, Tokenizer, digest, require

PAIRS = (
    ("key","to","cabinet"), ("picture","of","boat"), ("book","on","shelf"),
    ("label","on","jar"), ("letter","from","student"), ("painting","by","artist"),
    ("owner","of","dog"), ("ticket","for","concert"), ("window","in","building"),
    ("chair","near","table"), ("map","of","city"), ("wheel","on","cart"),
    ("bridge","over","river"), ("child","near","tree"), ("box","of","toy"),
    ("bottle","beside","plate"), ("teacher","at","school"), ("flower","in","garden"),
    ("report","about","accident"), ("road","through","forest"), ("bag","of","apple"),
    ("lamp","above","desk"), ("captain","of","ship"), ("guest","at","hotel"),
)
IRREGULAR = {"box":"boxes", "shelf":"shelves", "city":"cities", "child":"children"}


def plural(noun):
    return IRREGULAR.get(noun,noun+"s")


def prompts():
    for group in ("simple","distractor"):
        for i,(noun,prep,other) in enumerate(PAIRS):
            for number in (0,1):
                head = plural(noun) if number else noun
                tail = other if number else plural(other)
                text = "The "+head
                if group=="distractor":
                    text += f" {prep} the {tail}"
                yield dict(id=f"{group}-{i}-{number}", group=group, text=text, number=number)


def probe(root, checkpoint):
    codec = Tokenizer.load(root/"tokenizer.json")
    candidates = [codec.encode(w) for w in (b" is", b" are")]
    require(all(len(k)==1 for k in candidates), "expected single-token verbs")
    examples = list(prompts())
    requests = [dict(version=1,id=e["id"],candidate_ids=[k[0] for k in candidates],
                     prompt_ids=[SPECIAL["bos"]]+codec.encode(e["text"].encode())) for e in examples]
    cmd = [root/"language_cpu","score-next",checkpoint,root/"tokenizer.json"]
    data = b"".join(json.dumps(req).encode()+b"\n" for req in requests)
    results = subprocess.check_output(cmd,input=data,timeout=120).splitlines()
    for e, r in zip(examples,map(json.loads,results),strict=True):
        require(e["id"]==r["id"], "probe order changed")
        a,b = r["log_probs"]
        e.update(log_is=a,log_are=b,correct=(b>a if e["number"] else a>b))
    summary = {}
    for group in ("simple","distractor"):
        rows = [e for e in examples if e["group"]==group]
        summary[group] = dict(correct=sum(e["correct"] for e in rows), n=len(rows),
                              both=sum(a["correct"] and b["correct"]
                                       for a,b in zip(rows[::2],rows[1::2],strict=True)))
    out = dict(summary=summary,examples=examples,weights=model_digest(checkpoint),
               decoder=digest(root/"language_cpu"))
    print(checkpoint,summary,flush=True)
    with (checkpoint/"agreement.json").open("x") as f:
        json.dump(out,f,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("checkpoints",nargs="+",type=Path)
    args=parser.parse_args()
    for checkpoint in args.checkpoints:
        probe(args.root,checkpoint)
