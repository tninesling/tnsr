"""Local implementation exercises drawn only from approved Rust training spans."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from ..contracts import Tokenizer, digest, require
from ..day.codec import encoder, glyphs

RETIRED = "github.com/apollographql/apollo-rs"
LIMIT = 462
SKIP = re.compile(r'(?:^|/)(?:tests?|testing|benches|examples|fuzz|fixtures|generated|mocks?|build)(?:/|\.)|_tests?\.rs|/(?:test_|fake_|mock_)')
UNUSABLE = re.compile(r'\b(?:unimplemented|todo|compile_error|assert|assert_eq|assert_ne|'
                      r'assert_snapshot|panic)\s*!|\bunsafe\b|\btests?::')
KEYS = ("family", "path", "kind", "license", "license_blobs", "git_blob", "revision",
        "sha256", "byte_start", "byte_end", "bucket")
BUCKETS = {"compiler": "Apollo Compiler", "parser": "Apollo Parser",
           "router": "Apollo Router", "other_apollo": "Apollo"}
COMMON_CALLS = frozenset("""collect map filter_map flat_map get iter iter_mut with_capacity insert
    replace unwrap_or_default unwrap_or ok_or_else ok_or map_err is_empty flatten filter and_then
    next fold sort join finish extend copied cloned into_iter unwrap_or_else take push any enumerate
    find field or_else as_str to_owned try_from to_vec is_some is_none""".split())


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def validation_metadata(path):
    held, documents, paths = set(), set(), set()
    for row in records(path):
        if row["split"] != "validation":
            continue
        held.add(row["family"])
        documents.add(row["sha256"])
        if row["family"] == RETIRED:
            paths.add("crates/" + row["crate"] + "/" + row["path"].split("/", 1)[1])
    require(RETIRED in held and paths, "missing old validation metadata")
    return held, documents, paths


def candidates(source, bank, history, excluded):
    held, docs, paths = validation_metadata(history)
    approved = defaultdict(list)
    for row in records(bank):
        if row.get("origin") == "source":
            require(row["split"] == "train" and row["permitted_use"] == "local-training",
                    "unexpected bank split")
            approved[row["sha256"]].append(row)
    for row in records(source):
        spans = approved.get(row["sha256"])
        if not spans:
            excluded["outside_bank"] += 1
            continue
        require(row["split"] == "train" and row["permitted_use"] == "local-training"
                and row["bucket"] in BUCKETS and row["license"] and row["license_blobs"]
                and all(all(item[k] == row[k] for k in KEYS) for item in spans)
                and sha256(row["text"].encode()).hexdigest() == row["sha256"],
                "source metadata mismatch")
        if (row["sha256"] in docs or row["day_exact_split"] == "validation"
                or row["family"] in held - {RETIRED}
                or (row["family"] == RETIRED and row["path"] in paths)):
            excluded["foundation_overlap"] += 1
        elif SKIP.search(row["path"]):
            excluded["non_production_path"] += 1
        else:
            yield row, spans


def coverage(native, raw, spans):
    tokens = native.encode(glyphs(raw))
    ranges = []
    for span in sorted(spans, key=lambda x: x["offset"]):
        i, j = span["offset"], span["offset"] + span["length"] - 1
        a, b = tokens.offsets[i][0], tokens.offsets[j][1]
        key = sha256(b"".join(raw[a:b].split())).hexdigest()
        require(key == span["span_key"], "bank span mismatch")
        if ranges and ranges[-1][1] == a:
            ranges[-1][1] = b
        else:
            ranges.append([a, b])
    return ranges


def rustdoc(docs):
    parts = []
    for line in docs.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "~~~", "```", "<", "[", "* ", "- ")):
            break
        parts.append(line)
    text = " ".join(parts)
    if len(text) > 420:
        text = text[:420].rsplit(". ", 1)[0]
        if len(text) == 420:
            return ""
    return text if len(text) > 16 else ""


def question(t, f, answer):
    name, owner = f["name"], f["owner"]
    scope = f" for `{owner}`" if owner and len(owner) < 84 else ""
    where = BUCKETS[t["bucket"]]
    path = "/".join(t["path"].split("/")[-2:])
    text = f"Implement `{name}`{scope} in {where} (`{path}`)."
    doc = rustdoc(f["docs"])
    if doc and "".join(answer.split()) not in "".join(doc.split()):
        return f"{text} {doc}", "doc"
    calls = list(dict.fromkeys(k for k in f["calls"] if k != name and len(k) > 2
                               and k not in {"Some", "None", "Err", "new", "from", "into", "clone",
                                             "unwrap", "to_string", "as_ref", "default", "expect", "len"}))
    if calls:
        calls.sort(key=lambda k: (k in COMMON_CALLS, "_" not in k))
        refs = " and ".join(f"`{k}`" for k in calls[:2])
        return f"{text} Use {refs} in the implementation.", "call_hint"
    return text, "signature"


def exercise(t, f, raw, ranges, native, excluded):
    if not any(a <= f["attr_start"] and f["close"] < b for a, b in ranges):
        excluded["outside_selected_span"] += 1
        return
    sig = raw[f["start"]:f["open"]].decode().strip()
    body = raw[f["open"]+1:f["close"]].decode().strip()
    if (re.search(r"(?:^|_)(?:test|mock|bench|fixture|fake|example|tests)(?:_|$)", f["name"])
            or f["name"] == "main" or UNUSABLE.search(body) or len(body) > 2000
            or re.search(r"\b(?:tests?|testing|test_harness|mock|fake|fixture)(?:_|::)", body)
            or len(sig) > 540 or len(body) < 15 or "{" in sig):
        excluded["body_or_signature"] += 1
        return
    prompt, kind = question(t, f, body)
    def size(text):
        return len(native.encode(glyphs(text.encode())).ids)

    n = size(body)
    total = n + size(sig) + size(prompt)
    if n < 8 or total > LIMIT:
        excluded["budget"] += 1
        return
    offset = t["byte_start"]
    info = {k:t[k] for k in KEYS}
    info.update(function_start=offset + f["start"], function_end=offset + f["close"] + 1,
                function_name=f["name"])
    key = sha256(body.encode()).hexdigest()[:24]
    return dict(id="apollo-"+key, family="apollo-"+t["bucket"].removesuffix("_apollo"), prompt=prompt, signature=sig,
                answer=body, source=info, retired_family=t["family"] == RETIRED, prompt_kind=kind,
                permitted_use="local-training", split="train", answer_tokens=n, total_tokens=total)


def select(pool, n, excluded):
    def priority(x):
        s = x["source"]
        return (s["bucket"] not in ("compiler", "parser"),
                ("doc", "call_hint", "signature").index(x["prompt_kind"]),
                s["kind"] != "snapshot", x["answer_tokens"] < 24, x["id"])
    bodies, requests, functions = set(), set(), set()
    primary, replacement = [], []
    reserve = 0
    for row in sorted(pool, key=priority):
        normalized = "".join(row["answer"].split())
        task = (" ".join(row["prompt"].split()), "".join(row["signature"].split()))
        key = (row["source"]["path"], task[1])
        if normalized in bodies or task in requests or key in functions:
            excluded["duplicate"] += 1
        elif len(primary) == n and (row["retired_family"] or len(replacement) >= reserve):
            excluded["quota"] += 1
        else:
            bodies.add(normalized)
            requests.add(task)
            functions.add(key)
            if len(primary) < n:
                primary.append(row)
                if len(primary) == n:
                    reserve = sum(x["retired_family"] for x in primary)
            else:
                replacement.append(row)
    return primary, replacement


def build(store, parser, dest, n=5000):
    require(n > 0 and not dest.exists(), "need a positive count and a fresh directory")
    bank = store/"night-2026-12-18/bank"
    day = store/"runs/rust-day"
    source = store/"apollo-source/source/train.jsonl"
    history = day/"bank/rust.jsonl"
    index = read(bank/"bank.json")
    src = read(source.with_name("manifest.json"))
    tokenizer = day/"tokenizer.json"
    require(index["permitted_use"] == "local-training"
            and digest(source) == index["inputs"]["source"] == src["files"]["train.jsonl"]
            and digest(bank/"spans.jsonl") == index["spans"]
            and digest(tokenizer) == src["tokenizer_sha256"], "incompatible inputs")
    native = encoder(Tokenizer.load(tokenizer))
    excluded = Counter()
    docs = list(candidates(source, bank/"spans.jsonl", history, excluded))
    payload = b"".join(json.dumps(t["text"], ensure_ascii=False).encode()+b"\n" for t, _ in docs)
    structs = subprocess.run([parser], input=payload, stdout=subprocess.PIPE, check=True).stdout
    pool = []
    for (t, spans), line in zip(docs, structs.splitlines(), strict=True):
        items = json.loads(line)
        if items is None:
            excluded["parse_failure"] += 1
            continue
        if not items:
            continue
        raw = t["text"].encode()
        ranges = coverage(native, raw, spans)
        for f in items:
            item = exercise(t, f, raw, ranges, native, excluded)
            if item:
                pool.append(item)
    selected, replacement = select(pool, n, excluded)
    require(len(selected) == n and len(replacement) == sum(x["retired_family"] for x in selected),
            "insufficient examples for both splits")
    require(len({x["id"] for x in selected + replacement}) == len(selected + replacement),
            "invalid IDs")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp)/"train.jsonl"
        backup = Path(tmp)/"replacement.jsonl"
        for file, rows in ((path, selected), (backup, replacement)):
            with file.open("x") as stream:
                for t in rows:
                    print(json.dumps(t, ensure_ascii=False), file=stream)
        report = dict(rows=len(selected), requested=n, candidates=len(pool), excluded=excluded,
                      replacement_rows=len(replacement), replacement_sha256=digest(backup),
                      replacement_answer_tokens=sum(t["answer_tokens"] for t in replacement),
                      families=Counter(t["family"] for t in selected),
                      prompts=Counter(t["prompt_kind"] for t in selected),
                      licenses=Counter(t["source"]["license"] for t in selected),
                      retired_family=sum(t["retired_family"] for t in selected),
                      answer_tokens=sum(t["answer_tokens"] for t in selected),
                      max_total_tokens=max(t["total_tokens"] for t in selected),
                      train_sha256=digest(path), tokenizer_sha256=digest(tokenizer),
                      bank_manifest_sha256=digest(bank/"bank.json"),
                      source_sha256=digest(source), foundation_metadata_sha256=digest(history),
                      permitted_use="local-training", validation="syn parsed source and reconstructed function",
                      limits=["No macro expansion, type checking or functional verification.",
                              "Prompts use Rustdoc or structural hints. Some require repository context.",
                              "Approved training spans only. No sealed test or dev examples are read.",
                              "Foundation validation hashes and old apollo-rs crate paths excluded. "
                              "Replace retired_family rows with replacement.jsonl for strict foundation family separation.",
                              "Byte offsets use half-open UTF-8 ranges into the source Git blob."])
        (Path(tmp)/"report.json").write_text(json.dumps(report, indent=2)+"\n")
        Path(tmp).rename(dest)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("store","parser","out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    build(args.store, args.parser, args.out)
