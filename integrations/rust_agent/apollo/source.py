"""Offline candidate mining for the second Apollo split. No checkouts, builds or compilation."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
import tomllib

from ..contracts import ROUTER_SPLIT, Tokenizer, digest, require
from ..corpus.collect import EXCLUDED, GENERATED, SECRET
from .source_history import Repo, functions

PINS = {
    "apollo-rs": "8b64f55db8843e6f90e087e6bc77a91b8c45a537",
    "apollo-mcp-server": "eebbacbd0df63931889f03a21ad9ee924ae93b3c",
    "router": "6fb9d0cc21e79d3cab8d4fa7f00b6d853917b54d",
}
PRIVATE = re.compile(
    rb"eyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}"
    rb"|(?:graph|service|user):[A-Za-z0-9_-]{3,}:[A-Za-z0-9_-]{16,}"
    rb"|xox[baprs]-[\w-]{12,}|[A-Za-z0-9+/=_-]{160,}"
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def token_counter(path):
    # Native encoder dependency is only needed for the full data runs.
    from ..day.codec import encoder, glyphs

    native = encoder(Tokenizer.load(path))
    return lambda raw: len(native.encode(glyphs(raw)).ids)


def write(stream, item):
    stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")


def bucket(repo, path):
    if repo == "router":
        return "router"
    if repo == "apollo-rs":
        for name in ("compiler", "parser"):
            if f"apollo-{name}" in path.split("/"):
                return name
    return "other_apollo"


def classify(raw, history=False):
    if len(raw) < (320 if history else 96):
        return "small"
    if len(raw) > 512 * 1024:
        return "large"
    if b"\0" in raw:
        return "binary"
    try:
        raw.decode()
    except UnicodeDecodeError:
        return "encoding"
    if SECRET.search(raw) or PRIVATE.search(raw):
        return "possible_secret_or_opaque_literal"
    if GENERATED.search(raw[:1024]):
        return "generated_header"
    if b"SPDX-License-Identifier" in raw[:1024]:
        return "review_license"
    if history and (b"#[test]" in raw or b"::test" in raw[:256]):
        return "historical_test"
    return None


class Novelty:
    """Prefer snapshots, then newer functions. Detect formatting and release churn."""
    def __init__(self):
        self.exact = set()
        self.shingles = set()

    def admit(self, raw, history):
        key = sha(b"".join(raw.split()))
        if key in self.exact:
            return "duplicate", {}
        code = [b"".join(line.split()) for line in raw.splitlines()
                if not line.lstrip().startswith((b"//", b"#["))]
        lines = [line for line in code if len(line) >= 7]
        triples = {b"\n".join(chunk) for chunk in zip(lines, lines[1:], lines[2:])}
        if history and len(triples) < 5:
            return "thin_function", {}
        fresh = len(triples - self.shingles)
        if len(triples) >= 5 and fresh < len(triples) * (.55 if history else .12):
            return "near_duplicate", {}
        self.exact.add(key)
        self.shingles.update(triples)
        return None, dict(duplicate_group=key, fresh_triples=fresh, triples=len(triples))


def inventory(repo, tree, read):
    packages = {}
    for path, oid in tree.items():
        if PurePosixPath(path).name != "Cargo.toml":
            continue
        package = tomllib.loads(read(oid).decode()).get("package")
        if package:
            packages[path] = {key: package[key] for key in
                              ("name", "license", "license-file", "repository") if key in package}
    return dict(revision=repo.revision, packages=packages,
                rust_files=sum(p.endswith(".rs") for p in tree))


class Collector:
    def __init__(self, out, stack, tokens, prior):
        self.tokens = tokens
        self.prior = prior
        self.seen = Novelty()
        self.streams = {name: stack.enter_context((out / f"{name}.jsonl").open("x", encoding="utf8"))
                        for name in ("train", "edits", "rejected")}
        self.counts = defaultdict(Counter)
        self.rejects = defaultdict(Counter)
        self.inventory = {}
        self.samples = defaultdict(list)

    def reject(self, meta, reason):
        self.rejects[meta["family"] + "/" + meta["kind"]][reason] += 1
        item = dict(meta, reason=reason)
        write(self.streams["rejected"], item)
        pool = self.samples["reject", reason]
        if not pool:
            pool.append(item)

    def accept(self, raw, meta):
        history = meta["kind"] == "history"
        reason = classify(raw, history)
        if not reason:
            reason, novelty = self.seen.admit(raw, history)
        if reason:
            self.reject(meta, reason)
            return None
        key = sha(raw)
        prior = self.prior.get(key)
        count = self.tokens(raw)
        row = dict(meta, **novelty, version=1, split="train", sha256=key, bytes=len(raw),
                   day_exact_split=prior, input_tokens=0, target_tokens=count,
                   verification="git_blob_only", permitted_use="local-training")
        write(self.streams["train"], dict(row, text=raw.decode()))
        stats = self.counts[meta["family"] + "/" + meta["kind"] + "/" + meta["bucket"]]
        stats.update(records=1, bytes=len(raw), tokens=count,
                     new_exact_tokens=count if prior is None else 0)
        pool = self.samples["accept", meta["bucket"], meta["kind"]]
        if len(pool) < 5:
            pool.append(row)
        return row

    def snapshots(self, repo, licenses):
        tree = dict(repo.tree(repo.revision))
        with repo.blobs() as read:
            self.inventory[repo.family] = inventory(repo, tree, read)
            for path, oid in tree.items():
                if not path.endswith(".rs"):
                    continue
                raw = read(oid)
                meta = dict(family=repo.family, revision=repo.revision, path=path,
                            bucket=bucket(repo.path.name, path), kind="snapshot", git_blob=oid,
                            byte_start=0, byte_end=len(raw), **licenses[repo.revision])
                if EXCLUDED.intersection(path.lower().split("/")):
                    self.reject(meta, "excluded_path")
                else:
                    self.accept(raw, meta)

    def history(self, repo, licenses):
        stats = Counter()
        commits = set()
        with repo.blobs() as read:
            for change in repo.changes():
                stats["file_changes"] += 1
                commits.add(change.revision)
                meta = dict(family=repo.family, revision=change.revision, parent=change.parent,
                            path=change.path, bucket=bucket(repo.path.name, change.path),
                            kind="history", git_blob=change.after, **licenses[change.revision])
                parts = set(change.path.lower().split("/"))
                if parts & (EXCLUDED | {"tests", "benches", "fixtures", "fuzz"}):
                    self.reject(meta, "excluded_path")
                    continue
                if sum(stop - first for first, stop in change.additions) < 4:
                    self.reject(meta, "small_diff")
                    continue
                raw = read(change.after)
                if GENERATED.search(raw[:1024]) or b"SPDX-License-Identifier" in raw[:1024]:
                    self.reject(meta, "review_header")
                    continue
                candidates = list(functions(raw, change.additions))
                if not candidates:
                    self.reject(meta, "no_changed_function")
                    continue
                parent = None
                matches = defaultdict(list)
                for fn in candidates:
                    stats["candidate_functions"] += 1
                    body = raw[fn.start:fn.end]
                    row = self.accept(body, dict(meta, byte_start=fn.start, byte_end=fn.end,
                                                 function=fn.name, added_lines=fn.added))
                    if not row:
                        continue
                    stats["accepted_functions"] += 1
                    if change.before == "0" * 40 or licenses[change.parent] != licenses[change.revision]:
                        continue
                    if parent is None:
                        parent = read(change.before)
                        for prev in functions(parent):
                            matches[prev.name].append(prev)
                    if len(matches[fn.name]) != 1 or len(list(re.finditer(
                            rb"\bfn\s+" + fn.name.encode() + rb"\b", raw))) != 1:
                        continue
                    prev = matches[fn.name][0]
                    before = parent[prev.start:prev.end]
                    if classify(before) or b"".join(body.split()) == b"".join(before.split()):
                        continue
                    edit = dict(row, kind="function_replacement", before=before.decode(),
                                after=body.decode(), before_sha256=sha(before),
                                before_git_blob=change.before, before_byte_start=prev.start,
                                before_byte_end=prev.end, input_tokens=self.tokens(before))
                    write(self.streams["edits"], edit)
                    stats["edit_pairs"] += 1
        self.inventory[repo.family]["history"] = dict(stats, commits_with_diff=len(commits))

    def review(self, out):
        with (out / "review.jsonl").open("x", encoding="utf8") as stream:
            for group, limit in (("accept", 20), ("reject", 10)):
                pools = [pool for key, pool in sorted(self.samples.items()) if key[0] == group]
                rows = [pool[i] for i in range(5) for pool in pools if i < len(pool)]
                for item in rows[:limit]:
                    write(stream, dict(item, decision=group))


def collect(code, day, output):
    require(not output.exists(), "choose a new output directory")
    require(PINS["router"] == json.loads(ROUTER_SPLIT.read_bytes())["train_revision"],
            "Router cutoff changed")
    output.parent.mkdir(parents=True, exist_ok=True)
    banks = [Repo(code / name, revision) for name, revision in PINS.items()]
    licenses = {repo: repo.licenses() for repo in banks}
    tokens = token_counter(day / "tokenizer.json")
    with (day / "rust.jsonl").open("rb") as stream:
        prior = {row["sha256"]: row["split"] for row in map(json.loads, stream)}
    with TemporaryDirectory(dir=output.parent) as tmp:
        out = Path(tmp)
        with ExitStack() as stack:
            corpus = Collector(out, stack, tokens, prior)
            for repo in banks:
                corpus.snapshots(repo, licenses[repo])
                print("snapshot", repo.family, flush=True)
            for repo in banks:
                corpus.history(repo, licenses[repo])
                print("history", repo.family, corpus.inventory[repo.family]["history"], flush=True)
            corpus.review(out)
        manifest = dict(version=1, split_sha256=digest(ROUTER_SPLIT),
                        tokenizer_sha256=digest(day / "tokenizer.json"),
                        prior_sha256=digest(day / "rust.jsonl"), inventory=corpus.inventory,
                        accepted=corpus.counts, rejected=corpus.rejects,
                        files={p.name: digest(p) for p in sorted(out.glob("*.jsonl"))})
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        out.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, default=Path.home() / "code")
    parser.add_argument("--day", type=Path, default=Path.home() / "code/tnsr/data/rust-day")
    parser.add_argument("--output", type=Path, default=Path("data/source"))
    args = parser.parse_args()
    collect(args.code, args.day, args.output)
