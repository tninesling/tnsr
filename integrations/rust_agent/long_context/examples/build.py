"""Link Rust declarations to uses in the same crate and reviewed revision."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import TemporaryDirectory

from ...contracts import ROUTER_SPLIT, Tokenizer, digest, require

LENGTHS = (2048, 4096, 8192)


def rows(path):
    with path.open() as src:
        yield from map(json.loads, src)


def module(path):
    """Conventional Rust modules under a single Cargo source root."""
    parts = PurePosixPath(path).with_suffix("").parts
    if "src" not in parts or ".." in parts or not path.endswith(".rs"):
        return None
    idx = parts.index("src")
    suffix = parts[idx+1:]
    if not suffix or suffix[0] in ("bin", "main"):
        return None
    if suffix == ("lib",) or suffix[-1] == "mod":
        suffix = suffix[:-1]
    return parts[:idx], suffix


def resolve(scope, path):
    if path[0] == "crate":
        return tuple(path[1:])
    if path[0] == "self":
        return scope + tuple(path[1:])
    if path[0] == "super":
        while path and path[0] == "super":
            if not scope:
                return None
            scope, path = scope[:-1], path[1:]
        return scope + tuple(path)
    return None


def links(documents, facts):
    # A link is explicit path evidence. We do not infer links from names alone.
    declarations = defaultdict(list)
    for i, (doc, ast) in enumerate(zip(documents, facts, strict=True)):
        if ast:
            root, scope = module(doc["path"])
            for name, kind, byte in ast["declarations"]:
                key = doc["family"], doc["revision"], root, scope + (name,)
                declarations[key].append((i, kind, byte))
    for j, (doc, ast) in enumerate(zip(documents, facts, strict=True)):
        if not ast:
            continue
        root, scope = module(doc["path"])
        imports = defaultdict(list)
        for prefix, name, alias in ast["imports"]:
            imports[alias].append(resolve(scope, prefix + [name]))
        locals_ = {x[0] for x in ast["declarations"]}
        for path, role, use_byte in ast["uses"]:
            if path[0] in locals_:
                continue
            bindings = imports.get(path[0], [])
            if len(bindings) == 1 and bindings[0]:
                full = bindings[0] + tuple(path[1:])
            else:
                full = resolve(scope, path)
            if not full:
                continue
            for n in range(len(full), 0, -1):
                matches = declarations.get((doc["family"], doc["revision"], root, full[:n]))
                if not matches:
                    continue
                if len(matches) != 1:
                    break
                i, kind, decl_byte = matches[0]
                if i == j or (role == "trait_impl" and kind != "trait"):
                    break
                # Only use byte positions verified against the original UTF-8.
                if (documents[i]["text"].encode()[decl_byte:].startswith(full[n-1].encode())
                        and doc["text"].encode()[use_byte:].startswith(path[-1].encode())):
                    yield i, j, dict(role=role, kind=kind, qualified="::".join(full[:n]),
                                     path="::".join(path), declaration_byte=decl_byte,
                                     use_byte=use_byte)
                break


def provenance(doc):
    keys = ("path", "license", "revision", "sha256", "target_tokens", "bucket", "git_blob",
            "archive_sha256", "day_exact_split", "origin")
    return {k: doc[k] for k in keys if k in doc}


def load(root, stats):
    day = root / "runs/rust-day"
    base = root / "oxide-v2/screened"
    bank = base / "apollo-oxide"
    policy = root / "rust-data/split-v2/policy.json"
    manifest = json.loads((bank / "bank.json").read_text())
    frozen = json.loads(policy.read_text())
    require(digest(policy) == manifest["inputs"]["policy"] and
            frozen["router_split"] == digest(ROUTER_SPLIT), "split policy changed")
    require(digest(bank / "spans.jsonl") == manifest["spans"], "bank index changed")
    for path in ("tokenizer.json", "bank/rust.jsonl"):
        require(digest(day / path) == frozen["inputs"][path], f"changed {path}")
    held, retired = set(frozen["held"]), set(frozen["retired"])
    forbidden = {t["sha256"] for t in rows(day / "bank/rust.jsonl")
                 if t["split"] == "validation" and t["family"] not in retired}
    accepted = {(t["origin"], t["family"], t["revision"], t["path"], t["sha256"])
                for t in rows(bank / "spans.jsonl") if t["kind"] == "snapshot"}
    router = json.loads(ROUTER_SPLIT.read_text())
    docs = []
    for source, path in (("source", root / "apollo-source/source/train.jsonl"),
                         ("oxide", base / "train.jsonl")):
        require(digest(path) == manifest["inputs"][source], "source file changed")
        for t in rows(path):
            if t["kind"] != "snapshot" or module(t["path"]) is None or t["target_tokens"] >= 8192:
                continue
            if ((source, t["family"], t["revision"], t["path"], t["sha256"]) not in accepted
                    or t["split"] != "train" or t["permitted_use"] != "local-training"
                    or not t["license"] or t["sha256"] in forbidden or t["family"] in held
                    or (t.get("day_exact_split") == "validation" and t["family"] not in retired)):
                stats["excluded"] += 1
                continue
            if t["family"] == "github.com/" + router["repository"]:
                require(t["revision"] == router["train_revision"], "wrong router revision")
            require(sha256(t["text"].encode()).hexdigest() == t["sha256"], "source hash mismatch")
            t["origin"] = source
            docs.append(t)
    stats["inputs"] = {k: manifest["inputs"][k] for k in ("source", "oxide", "policy")}
    stats["inputs"].update(spans=manifest["spans"], tokenizer=digest(day / "tokenizer.json"))
    stats["candidate_files"] = len(docs)
    return docs, retired


def select(docs, facts, encoder, retired):
    from ...day.codec import glyphs

    pairs = defaultdict(list)
    for i, j, evidence in links(docs, facts):
        pairs[i, j].append(evidence)
    candidates = []
    for (i, j), evidence in pairs.items():
        approx = docs[i]["target_tokens"] + docs[j]["target_tokens"]
        if not any(0.70 * n <= approx < n for n in LENGTHS):
            continue
        first, second = docs[i], docs[j]
        start = f"// File: {first['path']}\n".encode()
        mid = f"\n// File: {second['path']}\n".encode()
        prefix = start + first["text"].encode() + mid
        raw = prefix + second["text"].encode()
        enc = encoder.encode(glyphs(raw), add_special_tokens=False)
        count = len(enc.ids)
        seq = next((n for n in LENGTHS if 3*n//4 <= count < n), None)
        if not seq:
            continue
        offsets = [t[0] for t in enc.offsets]
        for link in evidence:
            link["declaration_token"] = bisect_right(offsets, len(start)+link["declaration_byte"])-1
            link["use_token"] = bisect_right(offsets, len(prefix)+link["use_byte"])-1
            link["distance"] = link["use_token"] - link["declaration_token"]
        priority = lambda e: (e["role"] in {"trait_impl", "test_path"}, e["distance"])
        best = max((e for e in evidence if e["distance"] > 512), key=priority, default=None)
        if best:
            candidates.append((priority(best), i, j, best, raw, seq, count))

    seen = set()
    for _, i, j, evidence, raw, seq, count in sorted(candidates, reverse=True):
        first, second = docs[i], docs[j]
        ids = {first["sha256"], second["sha256"]}
        if len(ids) != 2 or ids & seen:
            continue
        seen.update(ids)
        yield dict(version=1, family=first["family"], path=second["path"],
                   revision=first["revision"], split="train", text=raw.decode(),
                   sha256=sha256(raw).hexdigest(), sequence=seq, tokens=count,
                   permitted_use="local-training", retired_validation=first["family"] in retired,
                   relation=evidence, sources=[provenance(first), provenance(second)])


def build(root, parser, output):
    from ...day.codec import encoder
    require(not output.exists(), "use a new output directory")
    stats = Counter()
    docs, retired = load(root, stats)
    result = subprocess.run([parser], input="".join(json.dumps(t["text"])+"\n" for t in docs),
                            text=True, stdout=subprocess.PIPE, check=True)
    facts = list(map(json.loads, result.stdout.splitlines()))
    stats["parse_failures"] = facts.count(None)
    codec = encoder(Tokenizer.load(root / "runs/rust-day/tokenizer.json"))
    pairs = list(select(docs, facts, codec, retired))
    require(bool(pairs), "no eligible pairs")
    stats.update(dict(rows=len(pairs), text_tokens=sum(r["tokens"] for r in pairs)))
    report = dict(stats, windows=Counter(r["sequence"] for r in pairs),
                  roles=Counter(r["relation"]["role"] for r in pairs),
                  families=Counter(r["family"] for r in pairs),
                  retired_validation_rows=sum(r["retired_validation"] for r in pairs),
                  minimum_distance=min(r["relation"]["distance"] for r in pairs),
                  evidence="Syntax only, no type checking. For training under split v2 only.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        with (folder/"train.jsonl").open("w") as f:
            for pair in pairs:
                f.write(json.dumps(pair, ensure_ascii=False, sort_keys=True)+"\n")
        report["sha256"] = digest(folder/"train.jsonl")
        (folder/"report.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
        folder.rename(output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("parser", type=Path)
    cli.add_argument("output", type=Path)
    build(**vars(cli.parse_args()))
