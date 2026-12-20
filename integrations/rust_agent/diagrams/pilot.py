"""An offline, syntax-grounded diagram experiment. Never execute the input Rust."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import statistics
import subprocess
from tempfile import TemporaryDirectory

from ..contracts import Tokenizer, digest, require
from ..day.codec import encoder
from ..expansion.apollo import candidates, coverage, read

CRATES = {"apollo-router": "prototype", "apollo-federation": "reserved"}
NAME = re.compile(r"[a-z][a-z0-9_]{0,60}")


def extract(store, parser):
    bank = store/"night-2026-12-18/bank"
    source = store/"apollo-source/source/train.jsonl"
    day = store/"runs/rust-day"
    index = read(bank/"bank.json")
    meta = read(source.with_name("manifest.json"))
    require(index["permitted_use"] == "local-training" and
            digest(source) == index["inputs"]["source"] == meta["files"]["train.jsonl"] and
            digest(bank/"spans.jsonl") == index["spans"] and
            digest(day/"tokenizer.json") == meta["tokenizer_sha256"], "changed source bank")
    native = encoder(Tokenizer.load(day/"tokenizer.json"))
    docs = []
    modules = defaultdict(set)
    for t, spans in candidates(source, bank/"spans.jsonl", day/"bank/rust.jsonl", Counter()):
        crate, sep, rest = t["path"].partition("/src/")
        if crate not in CRATES or not sep or t["kind"] != "snapshot":
            continue
        name = rest.split("/")[0].removesuffix(".rs")
        if name in ("lib", "main") or not NAME.fullmatch(name):
            continue
        modules[crate,t["revision"]].add(name)
        docs.append((crate,name,t,spans))
    payload = "".join(json.dumps(t["text"])+"\n" for _,_,t,_ in docs)
    lines = subprocess.run([parser], input=payload, text=True, capture_output=True, check=True,
                           timeout=120).stdout.splitlines()
    files = []
    counts = Counter()
    for (crate,name,t,spans), line in zip(docs,lines,strict=True):
        counts["files_checked"] += 1
        imports = json.loads(line)
        if imports is None:
            counts["parse_excluded"] += 1
            continue
        if not imports:
            continue
        raw = t["text"].encode()
        ranges = coverage(native,raw,spans)
        edges = {}
        for i,j,target in imports:
            if target == name or target not in modules[crate,t["revision"]]:
                continue
            if not any(lo <= i and j <= hi for lo,hi in ranges):
                counts["uncovered"] += 1
                continue
            text = raw[i:j].decode()
            require(text.startswith("use") and text.endswith(";"), "invalid source offset")
            edges.setdefault(target,dict(start=i,end=j,statement=text))
        if not edges:
            continue
        counts["files_with_edges"] += 1
        files.append(dict(crate=crate, module=name, imports=edges,
                          **{k:t[k] for k in ("path","family","revision","git_blob","sha256","license")}))
    return files, counts


def views(files):
    # Keep the two source files on the same revision. Sample deterministically.
    ordered = sorted(files, key=lambda f:f["path"])
    for first in ordered:
        a = first["module"]
        for second in ordered:
            b = second["module"]
            if first["crate"] != second["crate"] or first["revision"] != second["revision"]:
                continue
            if b not in first["imports"]:
                continue
            edges = sorted((f["module"],k) for f in (first, second) for k in f["imports"])
            nodes = sorted({x for edge in edges for x in edge})
            if not (4 <= len(nodes) <= 8 and len(edges) <= 10):
                continue
            indirect = sorted(set(second["imports"]) - set(first["imports"]) - {a})
            if not indirect:
                continue
            graph = "".join(f"{x} -> {y}\n" for x,y in edges)
            yield dict(id=sha256(graph.encode()).hexdigest()[:16], crate=first["crate"],
                       split=CRATES[first["crate"]], files=[first,second], edges=edges,
                       nodes=nodes, text=graph, focus=a, via=b, indirect=indirect[0])


def mermaid(row):
    ids = {n:f"n{i}" for i,n in enumerate(row["nodes"])}
    return ("flowchart LR\n" + "".join(f'  {i}["{n}"]\n' for n,i in ids.items())
            + "".join(f'  {ids[a]} --> {ids[b]}\n' for a,b in row["edges"]))


def dot(row, direction=None):
    require(direction in (None, "LR","TB") and all(NAME.fullmatch(n) for n in row["nodes"]),
            "unsupported graph input")
    require(all(a in row["nodes"] and b in row["nodes"] for a,b in row["edges"]), "unknown node")
    lines = ["digraph G {"]
    if direction:
        lines += [f'graph [rankdir={direction}, bgcolor="#F6F8F5", pad=0.32, ranksep=0.78, nodesep=0.36];',
                  'node [shape=box, style="filled,rounded", fontname="DejaVu Sans", fontsize=13, margin="0.19,0.12", color="#BACDCA", fillcolor="#FFFFFF", fontcolor="#133C40"];',
                  'edge [arrowsize=0.72, color="#729692", penwidth=1.5];']
    for a,b in row["edges"]:
        lines.append(f'"{a}" -> "{b}";')
    return "\n".join(lines+["}"])+"\n"


def decode(text):
    """Only parse the restricted language. No raw model strings are sent to Graphviz."""
    edges = set()
    for line in text.splitlines():
        parts = line.split(" -> ")
        require(len(parts)==2 and all(NAME.fullmatch(p) for p in parts) and
                parts[0]!=parts[1] and tuple(parts) not in edges, "bad edge")
        edges.add(tuple(parts))
    require(0 < len(edges) <= 32, "invalid graph size")
    return edges


def score(gold, answer):
    truth = decode(gold)
    try:
        pred = decode(answer)
    except ValueError:
        return {"valid":False, "exact":False, "edge_f1":0.}
    return dict(valid=True, exact=truth==pred, edge_f1=2*len(truth & pred)/(len(truth)+len(pred)))


def questions(row):
    a,b,c = row["focus"],row["via"],row["indirect"]
    u,v = next((x,y) for x,y in row["edges"] if (x,y) not in {(a,b),(b,c)})
    return [
        [f"Which modules does {a} directly import in this view?",
         sorted(y for x,y in row["edges"] if x==a)],
        [f"Is there a direct arrow from {a} to {b} in this view?",True],
        [f"Is there a direct arrow from {a} to {c} in this view?",False],
        [f"Give a two-edge path from {a} to {c} in this view.", [a,b,c]],
        [f"If the arrow from {u} to {v} is removed, is {c} still reachable from {a} in this view?",True],
        [f"If the arrow from {a} to {b} is removed, is {c} still reachable from {a} in this view?",False],
    ]


def build(store, parser, dest, limit):
    require(1<=limit<=128 and not dest.exists(), "use a fresh output directory and a bounded sample")
    files, counts = extract(store,parser)
    codec = Tokenizer.load(store/"runs/rust-day/tokenizer.json")
    # Keep one pair of witnesses per distinct labeled graph, and group all its renderings.
    examples = {}
    for row in views(files):
        examples.setdefault(row["id"],row)
    selected = []
    for crate in CRATES:
        pool = sorted((r for r in examples.values() if r["crate"]==crate),key=lambda r:r["id"])
        counts[crate+"_pool"] = len(pool)
        selected.extend(pool[:limit])
    require(len({r["split"] for r in selected})==2, "both sources required")
    with TemporaryDirectory(dir=dest.parent) as temp:
        root=Path(temp)
        with (root/"graphs.jsonl").open("x") as stream:
            for row in selected:
                key=row["id"]
                forms={"edges":row["text"],"mmd":mermaid(row),"dot":dot(row)}
                row["tokens"]={k:len(codec.encode(v.encode())) for k,v in forms.items()}
                row["qa"]=questions(row)
                require(decode(forms["edges"]) == set(row["edges"]), "roundtrip failure")
                for kind,text in forms.items():
                    (root/f"{key}.{kind}").write_text(text)
                for layout in ("LR","TB"):
                    spec=dot(row,layout)
                    subprocess.run(["dot","-Tsvg","-o",root/f"{key}-{layout}.svg",
                                    "-Tpng","-o",root/f"{key}-{layout}.png"],
                                   input=spec.encode(),check=True,timeout=10)
                print(json.dumps(row),file=stream)
        stats = dict(source=counts, splits=Counter(t["split"] for t in selected),
                     graphs=len(selected), layouts_per_graph=2, questions=6*len(selected),
                     counts={k:dict(median=statistics.median(t["tokens"][k] for t in selected),
                                    maximum=max(t["tokens"][k] for t in selected))
                             for k in ("edges","mmd","dot")},
                     tokenizer=digest(store/"runs/rust-day/tokenizer.json"),
                     corpus=digest(root/"graphs.jsonl"),permitted_use="local-training",
                     revisions={k:sorted({t["files"][0]["revision"] for t in selected if t["crate"]==k})
                                for k in CRATES})
        (root/"report.json").write_text(json.dumps(stats,indent=2)+"\n")
        root.rename(dest)
    print(json.dumps(stats,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("store","parser","dest"):
        p.add_argument(field,type=Path)
    p.add_argument("--limit",type=int,default=32)
    build(**vars(p.parse_args()))
