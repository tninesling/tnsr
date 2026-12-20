"""Freeze real Rust dev tasks without touching Router test objects.

From the checkout run python3 -m integrations.rust_agent.apollo.eval DAY ROUTER.
DAY is the original rust-day directory. A new data/eval directory contains the
private dev references, a hash manifest, and a boundary-only sealed-test lock.
Only the selected compiler subset is executable under the offline const harness.
Historical edits are reference reconstruction, not verified bug repairs. Prompts
use previous code and paths only. Crate tasks complete original function bodies.
"""

import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re
import tomllib

from ..contracts import ROUTER_SPLIT, Tokenizer, digest, require
from ..corpus.collect import SECRET, GENERATED
from ..evaluation.harness import render
from ..evaluation.router import TEST, git, history
from ..evaluation.runner import Checker
from ..night.build import source
from ..night.score import admissible

BUDGET = 64
ROUTER = "github.com/apollographql/router"
EXCLUDE = re.compile(r"test|bench|fixture|vendor|generated|snapshot|/examples/|/bindings", re.I)
FUNCTION = re.compile(
    r"^(?P<indent> *)(?:(?:pub(?:\([^)]*\))?|async|const) )*fn "
    r"(?P<name>\w+)(?:<[^\n{};]+>)?\([^\n{};]*\)[^{}\n;]*\{\n", re.M)
DOMAINS = [
    ("graphql", r"graphql|selection_set|operation_type|subgraph"),
    ("async", r"\bawait\b|\basync\b|Future|Poll::"),
    ("iterators", r"\.(?:iter|into_iter|filter|collect|fold|flat_map|map)\("),
    ("validation", r"validat|check_|is_valid|\bensure!"),
    ("ownership", r"\.clone\(|\.to_owned\(|\bArc\b|borrow|\.take\("),
    ("option_result", r"Option<|Result<|\bSome\(|\bNone\b|\bErr\(|\bOk\("),
]


def sha(data):
    return sha256(data).hexdigest()


def normalized(text):
    return b"".join(text.encode().split())


def domain(text):
    return next((key for key, pattern in DOMAINS if re.search(pattern, text, re.I)), "other")


def functions(text):
    for match in FUNCTION.finditer(text):
        close = "\n" + match["indent"] + "}"
        start = match.end()
        end = text.find(close, start, start+400)
        if end < 0:
            continue
        body = text[start:end]
        if body.count("{") != body.count("}") or "fn " in body or "#[" in body:
            continue
        yield match["name"], match[0], start, end, close


def diff_spans(before, after):
    """Small replacements only, with unchanged neighboring lines in both files."""
    old = before.splitlines(keepends=True)
    new = after.splitlines(keepends=True)
    matches = SequenceMatcher(None, old, new).get_opcodes()
    for i, (op, a, b, c, d) in enumerate(matches):
        if op != "replace" or b-a > 4 or d-c > 4 or not a or b == len(old):
            continue
        if any(e[0] != "equal" or e[2]-e[1] < 3 for e in matches[i-1:i+2:2]):
            continue
        left, right = "".join(old[:a]), "".join(old[b:])
        previous = "".join(old[a:b]).rstrip("\n")
        edit = "".join(new[c:d]).rstrip("\n")
        if normalized(previous) == normalized(edit) or normalized(edit) in normalized(before):
            continue
        yield (len("".join(new[:c])), left, previous, edit, right)


def router_tasks(repo, counts):
    for parent, revision in history(repo, "dev"):
        counts["dev_commits"] += 1
        raw = git(repo, "diff-tree", "-r", "--no-commit-id", "--raw", "--no-abbrev",
                  "--no-renames", "--diff-filter=M", "-z", parent, revision, "--", "*.rs")
        parts = iter(raw.rstrip(b"\0").split(b"\0"))
        for header, path in zip(parts, parts):
            path = path.decode(errors="replace")
            if not re.fullmatch(r"apollo-(router|federation)/src/[\w./-]+\.rs", path):
                continue
            oldmode, mode, old, new, _ = header.decode().split()
            if (EXCLUDE.search(path) or (oldmode, mode) != (":100644", "100644")
                    or max(int(git(repo, "cat-file", "-s", blob)) for blob in [old,new]) > 400000):
                counts["router_excluded_file"] += 1
                continue
            before, after = [git(repo, "cat-file", "blob", blob).decode() for blob in (old,new)]
            if any(GENERATED.search(text[:1024].encode()) or SECRET.search(text.encode())
                   for text in (before, after)):
                counts["router_flagged_file"] += 1
                continue
            for start, left, previous, edit, right in diff_spans(before, after):
                counts["router_hunks"] += 1
                if (TEST.search(left + previous + edit) or len(previous) > 160
                        or previous.strip().startswith(("//", "#"))
                        or re.search(r"^\s*(?:use |mod |pub use )", edit)):
                    counts["router_unsupported"] += 1
                    continue
                root = path.split("/")[0]
                manifest = tomllib.loads(git(repo, "show", f"{revision}:{root}/Cargo.toml").decode())
                license_id = manifest["package"]["license"]
                info = dict(family=ROUTER, source="router", path=path, revision=revision,
                            parent=parent, parent_blob=old, git_blob=new, sha256=sha(after.encode()),
                            license=license_id, license_sha256=sha(git(repo, "show", f"{revision}:{root}/LICENSE")),
                            parent_byte_start=len(left.encode()),
                            parent_byte_end=len((left+previous).encode()))
                tail = TEST.split(right, maxsplit=1)[0]
                prefix = "".join(left.splitlines(keepends=True)[-5:])
                suffix = "\n"+"".join(tail.splitlines(keepends=True)[:4])
                prompt = f"Replace the following old code in {path}.\n{previous}\n"
                yield record(info, "historical", domain(path+previous+prefix), prompt,
                             prefix, suffix, edit, len(after[:start].encode()))


def record(info, kind, topic, prompt, prefix, suffix, answer, start):
    content = answer.encode()
    target_hash = sha(content)
    return dict(info, id="dev-"+target_hash[:20], version=1, split="dev", kind=kind,
                domain=topic, prompt=prompt, prefix=prefix, suffix=suffix, answer=answer,
                max_new_tokens=BUDGET, target_sha256=target_hash,
                duplicate_group=sha(normalized(answer)), byte_start=start, byte_end=start+len(content),
                verification="workspace_unverified", requires_workspace=True)


def oracle(crate, name):
    if (crate, name) == ("tower-http", "is_whitespace"):
        return [(str(n), str(n in (*range(9,14),32)).lower())
                for n in (0, 8, 9, 10, 11, 12, 13, 14, 32, 160, 265)]
    if (crate, name) == ("zlib-rs", "isgraph"):
        return [(str(n), str(33 <= n <= 126).lower()) for n in (0,32,33,65,126,127,255)]
    allowed = {"is_alpha": "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_-",
               "is_hex": "0123456789abcdefABCDEF", "is_flow": ",[]{}"}
    if crate == "yaml-rust" and name in allowed:
        return [(repr(c), str(c in allowed[name]).lower()) for c in " A0z-_9fFG[,]:{}"]
    return None


def crates(records, counts):
    for item in records:
        path = item["path"]
        if (not "/src/" in path or EXCLUDE.search(path)
                or re.search(r"crypto|security|keccak|elliptic|primeorder|rustls", item["family"]+path)):
            counts["crate_excluded_file"] += 1
            continue
        text = item["text"]
        if sha(text.encode()) != item["sha256"] or not item.get("license"):
            counts["unverified_file"] += 1
            continue
        info = {k:item[k] for k in ("path", "family", "source", "archive_sha256", "license",
                                     "sha256", "crate", "crate_version")}
        for name, signature, start, end, close in functions(TEST.split(text, maxsplit=1)[0]):
            counts["crate_bodies"] += 1
            prompt = f"Complete the Rust function {name} from {item['crate']}.\n"
            answer = text[start:end]
            topic = domain(signature+answer+" "+path)
            row = record(info, "function", topic, prompt, signature, close, answer,
                         len(text[:start].encode()))
            checks = oracle(item["crate"], name)
            if checks and signature.lstrip().startswith("fn "):
                row.update(name=name, checks=checks)
            yield row


def safe_edit(edit):
    # Permit simple single-character literals in these predicates.
    return admissible(re.sub(r"'[a-zA-Z0-9_,\[\]{} -]'", "0", edit))


def check(checker, task, edit):
    if not safe_edit(edit):
        return "invalid"
    wrapped = dict(task, prefix="const "+task["prefix"].lstrip())
    result, detail = checker._compile(source(wrapped, edit))
    if result == "ok":
        return "pass"
    if result == "error" and "E0080" in detail:
        if checker._compile(source(wrapped, edit, False))[0] == "ok":
            return "wrong"
    require(result in ("timeout", "error"), "compiler unavailable")
    return "timeout" if result == "timeout" else "compile"


def eligible(row):
    answer = row["answer"]
    if (len(normalized(answer)) < 24 or len(answer) > 320 or "//" in answer
            or "/*" in answer or answer.lstrip().startswith(("#", "}", ".", "unsafe"))
            or not row["prefix"].strip() or not row["suffix"].strip()
            or normalized(answer) in normalized(row["prefix"]+row["suffix"]+row["prompt"])
            or not re.search(r"[a-zA-Z_]{3}", answer)):
        return False
    return True


def choose(pool, codec, seen, counts, limit, checker, router=False):
    out = []
    families, files, changes = Counter(), Counter(), Counter()
    topics = defaultdict(list)
    for row in pool:
        if not eligible(row):
            counts["generic_or_unsuitable"] += 1
            continue
        topics[row["domain"]].append(row)
    # Deterministic round robin by domain with the executable subset first.
    order = []
    for entries in topics.values():
        entries.sort(key=lambda r: (not r.get("checks"), r["id"]))
        order.extend(enumerate(entries))
    for _, row in sorted(order, key=lambda e:(not e[1].get("checks"), e[0], e[1]["id"])):
        if len(out) == limit:
            break
        family, path = row["family"], row["path"]
        if (files[path] >= (3 if row.get("checks") else 1)
                or (not router and families[family] >= 6)
                or (router and changes[row["revision"]] >= 3)):
            counts["concentration_cap"] += 1
            continue
        size = len(codec.encode(row["answer"].encode()))
        n = len(render(row, codec)["prompt_ids"])
        if size >= BUDGET or n > 230:
            counts["token_budget"] += 1
            continue
        target = normalized(row["answer"])
        if target in seen or any(target in normalized(t["answer"]) or normalized(t["answer"]) in target
                                 for t in out):
            counts["prior_or_duplicate"] += 1
            continue
        if row.get("checks"):
            if check(checker, row, row["answer"]) != "pass" or check(checker, row, "false") != "wrong":
                counts["insufficient_check"] += 1
                continue
            row.update(verification="const_gold_and_negative", requires_workspace=False)
        row.update(input_tokens=n, target_tokens=size, fits_1024=n+BUDGET<=1024)
        out.append(row)
        files[path] += 1
        families[family] += 1
        changes[row.get("revision")] += 1
    return out


def build(day, repo, out):
    require(not out.exists(), "use an empty destination")
    prior = day/"rust.jsonl"
    metadata = json.loads((day/"bank/rust.json").read_bytes())
    require(digest(prior) == metadata["inputs"]["source"], "prior source mismatch")
    codec = Tokenizer.load(day/"tokenizer.json")
    require(digest(day/"tokenizer.json") == metadata["inputs"]["tokenizer"], "wrong codec")
    counts = Counter()
    prior_code = bytearray()
    validation = []
    for item in map(json.loads, prior.open("rb")):
        if item["split"] == "train" or "apollo" in item["family"]:
            prior_code.extend(normalized(item["text"])+b"\0")
            counts["train_or_apollo_files"] += 1
        else:
            require(item["split"] == "validation", "unknown split")
            validation.append(item)
    inputs = {"rust.jsonl":digest(prior)}
    for name in ("train", "extra", "siblings"):
        path = day/(name+".jsonl")
        inputs[path.name] = digest(path)
        for item in map(json.loads, path.open("rb")):
            prior_code.extend(normalized(item["answer"])+b"\0")
    for name, revision in [("router", json.loads(ROUTER_SPLIT.read_bytes())["train_revision"]),
                           ("apollo-rs", "8b64f55db8843e6f90e087e6bc77a91b8c45a537"),
                           ("apollo-mcp-server", "eebbacbd0df63931889f03a21ad9ee924ae93b3c")]:
        inputs[name] = revision
        checkout = repo.parent/name
        for entry in git(checkout, "ls-tree", "-r", "-z", revision).split(b"\0"):
            if entry.endswith(b".rs") and entry.startswith(b"100"):
                oid = entry.split(b"\t",1)[0].split()[2].decode()
                prior_code.extend(b"".join(git(checkout, "cat-file", "blob", oid).split())+b"\0")
                counts[name+"_snapshot_files"] += 1
    print("Prior-source index ready", flush=True)
    checker = Checker(True, 10)
    tasks = choose(router_tasks(repo, counts), codec, prior_code, counts, 24, checker, True)
    print("Historical edits", len(tasks), flush=True)
    for row in tasks:
        prior_code.extend(normalized(row["answer"])+b"\0")
    tasks.extend(choose(crates(validation, counts), codec, prior_code, counts, 100-len(tasks), checker))
    require(tasks and len({t["id"] for t in tasks}) == len(tasks), "no unique dev tasks")
    hashes = [t["duplicate_group"] for t in tasks]
    manifest = dict(version=1, split="dev", split_sha256=digest(ROUTER_SPLIT),
                    tokenizer_sha256=digest(day/"tokenizer.json"), inputs=inputs,
                    tasks=len(tasks), counts=counts, duplicate_groups=hashes,
                    by_domain=Counter(t["domain"] for t in tasks),
                    by_kind=Counter(t["kind"] for t in tasks),
                    by_verification=Counter(t["verification"] for t in tasks))
    pins = json.loads(ROUTER_SPLIT.read_bytes())
    sealed = dict(version=1, split="test", excluded_left=pins["dev_end"],
                  included_right=pins["test_end"], status="sealed", split_sha256=digest(ROUTER_SPLIT))
    out.mkdir(parents=True, mode=0o700)
    with (out/"dev.jsonl").open("x") as stream:
        for task in tasks:
            print(json.dumps(task, sort_keys=True, separators=(",",":")), file=stream)
    manifest["dev_sha256"] = digest(out/"dev.jsonl")
    (out/"sealed-test.json").write_text(json.dumps(sealed, indent=2)+"\n")
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(manifest["dev_sha256"], manifest["by_kind"], manifest["by_verification"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("day", type=Path)
    cli.add_argument("repo", type=Path)
    cli.add_argument("--out", type=Path, default=Path("data/eval"))
    args = cli.parse_args()
    build(args.day, args.repo, args.out)
