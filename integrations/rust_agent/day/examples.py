"""Collect short, literal checkpoint examples alongside their reference text."""
import argparse
import json
from pathlib import Path
import subprocess

from ..contracts import SPECIAL, Tokenizer, digest, require
from ..night.build import read_tasks
from . import trees

# Use named validation rows and fixed cuts. Each excerpt is a greedy continuation.
CUTS = [
    (32000, [(2,"The kontakion was"), (6,"with marble walls and floors")]),
    (52000, [(64,"into an art store"), (65,"the role of a jury"), (66,"some with her big sister,")]),
    (66000, [(133,"out-of-domain settings such as"), (136,"because the response rewards are")]),
    (86000, [(194,"pub use self::{"), (197,"use proc_macro2::{"),
             (288,None), (304,None), (269,None), (311,None)]),
]


def prompts(rows, cuts, codec):
    s = SPECIAL

    def text(ids):
        return codec.decode(ids).decode(errors="replace")

    for index, end in cuts:
        tokens = rows[index]["tokens"]
        ids = tokens[1:tokens.index(s["eos"])]
        if end:
            length = next(j for j in range(1,len(ids)) if text(ids[:j]).endswith(end))
            prompt = [s["bos"]]+ids[:length]
            visible = text(ids[:length])
            reference = text(ids[length:length+18])
        else:
            start = ids.index(s["fim_suffix"])
            finish = ids.index(s["fim_middle"])
            prompt = [s["bos"]]+ids[:finish+1]
            visible = text(ids[1:start])[-104:]+"⟦GAP⟧"+text(ids[start+1:finish])[:88]
            reference = text(ids[finish+1:])
        request = dict(id=rows[index]["id"], version=1, prompt_ids=prompt, stop_ids=[s["eos"]],
                       max_new_tokens=min(18 if end else 48, 1024-len(prompt)))
        yield request, visible, reference


def collect(root):
    source = root/"pretrain"/"validation.jsonl"
    codec = Tokenizer.load(root/"tokenizer.json")
    rows = list(map(json.loads,source.read_bytes().splitlines()))
    results = []
    for step,cuts in CUTS:
        cp = root/"foundation"/f"step-{step}"
        state = json.loads((cp/"state.json").read_bytes())
        require(state["tokenizer_sha256"]==digest(root/"tokenizer.json"), "wrong tokenizer")
        batch = list(prompts(rows,cuts,codec))
        data = b"".join(json.dumps(q).encode()+b"\n" for q,_,_ in batch)
        output = subprocess.check_output([root/"eval_cpu","generate",cp,root/"tokenizer.json","--cached"],
                                         input=data,timeout=120)
        for (q,visible,reference),r in zip(batch,map(json.loads,output.splitlines()),strict=True):
            require(q["id"]==r["id"], "bad example ID")
            predicted = codec.decode(r["generated_ids"]).decode(errors="replace")
            results.append(dict(id=q["id"],step=step,prompt=visible,inputs=len(q["prompt_ids"]),
                                predicted=predicted,reference=reference,limit=q["max_new_tokens"]))
    return results


def write(root):
    out = ["# Held-out completions", "",
           "Greedy decoding from saved 32M checkpoints. These are selected illustrations. "
           "For prose and ordinary Rust, the reference is a possible continuation. "
           "For infill, only the edges of the visible context are printed. "
           "Outputs stop at EOS or the displayed limit, sometimes in mid-word.", ""]
    for r in collect(root):
        out.extend([f'## {r["id"]} · step {r["step"]:,}',
                    f'{r["inputs"]} input tokens · {r["limit"]} new tokens allowed', "",
                    "Visible text", "~~~~", r["prompt"], "~~~~",
                    "Model", "~~~~", r["predicted"], "~~~~",
                    "Reference", "~~~~", r["reference"], "~~~~", ""])
    out.extend(["## Supervised Rust tasks", "",
                "The same exercises at the final step of each available arm. "
                "The compiler checks generated expressions using constant assertions.", ""])
    for split,ids in (("fresh",[0,1]),("challenge",[0,1]),("test",["repair"])):
        tasks = (trees.read if split=="fresh" else read_tasks)(root,split)
        for index in ids:
            task = tasks[index] if isinstance(index,int) else next(t for t in tasks if t["kind"]==index)
            out.extend([f'### {task["id"]}', "",task["prompt"],"",
                        "~~~~rust",task["prefix"]+"⟦GAP⟧"+task["suffix"],"~~~~",
                        "Reference", "~~~~rust",task["answer"],"~~~~"])
            for f in sorted(root.glob(f"*-*/step-17100/{split}.json")):
                rows = json.loads(f.read_bytes())["rows"]
                result = next(r for r in rows if r["id"]==task["id"])
                out.extend([f'{f.parent.parent.name} · {result["status"]}',"~~~~rust",
                            result["generated"],"~~~~"])
            out.append("")
    (root/"examples.md").write_text("\n".join(out)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    write(parser.parse_args().root)
