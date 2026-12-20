"""Collect new Rust files only, with pinned public archive and lock provenance.

python -m integrations.rust_agent.apollo.deps_inventory data/deps [--download]
python -m integrations.rust_agent.apollo.deps data/deps --bank ../tnsr/data/rust-day/rust.jsonl \
    --prior ../tnsr/data/scaling-v1/corpus/provenance.jsonl --admit-apollo-rs
"""
import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
import tomllib

from ..contracts import digest, require
from ..corpus.collect import EXCLUDED, GENERATED, SECRET, Collector
from ..corpus.sources import MAX_FILE, crate_families, crate_family, sha
from .deps_inventory import caches, filename, inventory, locate, priority

APOLLO_RS = "github.com/apollographql/apollo-rs"
APOLLO = "github.com/apollographql/"
LICENSES = {"MIT", "Apache-2.0", "MIT OR Apache-2.0", "Apache-2.0 OR MIT",
            "MIT/Apache-2.0", "Apache-2.0/MIT", "BSD-2-Clause", "BSD-3-Clause",
            "ISC", "Unlicense OR MIT", "0BSD OR MIT OR Apache-2.0", "CC0-1.0",
            "Apache-2.0 OR ISC OR MIT", "Zlib OR Apache-2.0 OR MIT"}
OMIT = EXCLUDED | {"third-party", "fixtures", "fixture", "snapshots", "bindings",
                   "tables", "testdata", "test_data", "benches", "ui", "fuzz", "codegen"}
PRIVATE = re.compile(rb"(?i)(?:/Users/|/home/|C:\\Users\\)[a-z0-9._-]+[/\\]|"
                     rb"\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}|"
                     rb"(?:postgres(?:ql)?|mongodb|redis)://[^\s/]+@|"
                     rb"\b(?:xox[baprs]-|AIza)[a-zA-Z0-9_-]{18,}|"
                     rb"private key|bearer +[a-z0-9_-]{6,}|[a-z0-9+_-]{100,}|"
                     rb"\b[a-z0-9._+-]+@[a-z0-9._-]+\.[a-z]{2,}\b")
TABLE = re.compile(rb"(?:\b0x[\da-fA-F]+|\b\d+)[,;]\s*")
AUTO = re.compile(rb"(?i)automatically generated|machine[- ]generated|@generated|"
                  rb"generated (?:by|using) (?:bindgen|prost|tonic|xtask|codegen)")


def reject(path, raw):
    if len(raw) > 192 * 1024:
        return "oversized"
    if OMIT.intersection(PurePosixPath(path.lower()).parts) or re.search(
            r"(?:^|[/_.-])(?:bindings?|tables?|generated|unicode_data|gen)\.rs$", path.lower()):
        return "generated_or_vendored"
    if GENERATED.search(raw[:2048]) or AUTO.search(raw):
        return "generated_or_vendored"
    if len(raw.strip()) < 160 or b"\0" in raw:
        return "short_or_binary"
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return "non_utf8"
    if SECRET.search(raw) or PRIVATE.search(raw):
        return "possible_secret_or_private_value"
    if max(map(len, raw.splitlines())) > 1500 or sum(
            len(m[0]) for m in TABLE.finditer(raw)) > len(raw) // 5:
        return "literal_heavy"
    return None


class Novelty:
    """Compare whitespace-neutral files and informative lines with the entire prior bank."""
    def __init__(self):
        self.files = set()
        self.lines = set()

    def check(self, raw, seed=False):
        key = sha(b" ".join(raw.split()))
        if key in self.files:
            return "duplicate"
        features = {line.strip() for line in raw.splitlines() if len(line.strip()) >= 16}
        if not seed and features and 3 * len(features - self.lines) < len(features):
            return "near_duplicate"
        self.files.add(key)
        self.lines.update(features)
        return None


def license_allowed(license_id, family):
    return license_id in LICENSES or (license_id == "Elastic-2.0" and family.startswith(APOLLO))


def allowed(meta, family, held, held_names, admit):
    name, license_id = meta["name"], meta.get("license")
    if family.endswith("/router") or crate_family(meta).endswith("/router"):
        return "router_mirror"
    if not re.fullmatch(r"github\.com/[a-z0-9_.-]+/[a-z0-9_.-]+", family):
        return "unverified_family"
    if not license_allowed(license_id, family):
        return "license_review"
    if admit and family == APOLLO_RS and crate_family(meta) == APOLLO_RS:
        return None
    if (family in held or crate_family(meta) in held or name in held_names
            or Collector(0, 20, 42).split(family) == "validation"):
        return "validation_family"
    return None


def archives(packages, cache, excluded):
    verified = []
    for p in sorted(packages, key=priority):
        if p["skip"]:
            excluded[p["skip"]] += 1
            continue
        path = locate(p, cache)
        if not path:
            excluded["uncached"] += 1
            continue
        with tarfile.open(path, "r:gz") as archive:
            manifest = archive.getmember(filename(p)[:-6] + "/Cargo.toml")
            require(manifest.isfile() and manifest.size <= MAX_FILE, "invalid manifest")
            meta = tomllib.loads(archive.extractfile(manifest).read().decode())["package"]
            require((meta["name"], meta["version"]) == (p["name"], p["revision"]),
                    "unexpected crate identity")
            verified.append((p, path, meta))
    return zip(verified, crate_families([m for _, _, m in verified]), strict=True)


def bucket(name, family):
    if family == APOLLO_RS and name in ("apollo-compiler", "apollo-parser"):
        return name.removeprefix("apollo-")
    return "other_apollo" if family.startswith(APOLLO) else "deps"


def collect(root, packages, bank, prior, admit):
    novelty = Novelty()
    held, held_names = set(), set()
    for source in (bank, *prior):
        with source.open() as f:
            for row in map(json.loads, f):
                if row["split"] != "train":
                    held.add(row["family"])
                    if "crate" in row:
                        held_names.add(row["crate"])
                if source == bank:
                    novelty.check(row["text"].encode(), seed=True)

    counts, sizes, files, rejected, quarantined = (Counter() for _ in range(5))
    sample = {}
    docs = []
    for (p, path, meta), family in archives(packages, caches(root), quarantined):
        reason = allowed(meta, family, held, held_names, admit)
        if reason:
            quarantined[reason] += 1
            continue
        group = bucket(p["name"], family)
        cap = 2_400_000 if group != "deps" else 1_200_000
        prefix = filename(p)[:-6] + "/"
        with tarfile.open(path, "r:gz") as archive:
            for member in sorted(archive, key=lambda m: ("/src/" not in m.name, m.name)):
                if not member.isfile() or not member.name.endswith(".rs"):
                    continue
                require(member.name.startswith(prefix) and ".." not in PurePosixPath(member.name).parts
                        and str(PurePosixPath(member.name)) == member.name, "invalid crate path")
                reason = None
                if member.size > 192 * 1024:
                    reason = "oversized"
                elif sizes[family] + member.size > cap:
                    reason = "family_cap"
                else:
                    raw = archive.extractfile(member).read()
                    reason = reject(member.name, raw) or novelty.check(raw)
                if reason:
                    rejected[reason] += 1
                    sample.setdefault(reason, member.name)
                    continue
                files[family] += 1
                sizes[family] += len(raw)
                counts[group] += 1
                docs.append(dict(version=1, kind="crate", bucket=group, family=family,
                                 path=member.name, revision=p["revision"], license=meta["license"],
                                 sha256=sha(raw), text=raw.decode(), byte_span=[0, len(raw)],
                                 crate=p["name"], archive_sha256=p["checksum"],
                                 lock_repo=p["lock_repo"], lock_revision=p["lock_revision"],
                                 lock_sha256=p["lock_sha256"], scopes=p["scopes"],
                                 dependency_depth=p["depth"], verified="lock-checksum",
                                 permitted_use="local-training"))
    with (root / "train.jsonl").open("x", encoding="utf-8") as stream:
        for doc in docs:
            print(json.dumps(doc, ensure_ascii=False), file=stream)
    report = dict(bank_sha256=digest(bank), admitted_retired_apollo_rs=admit,
                  accepted_files=counts, accepted_bytes=sum(sizes.values()), rejected_files=rejected,
                  packages_not_scanned=quarantined, rejected_sample=sample, family_bytes=sizes,
                  family_files=files, candidates_sha256=digest(root / "train.jsonl"))
    (root / "report.json").write_text(json.dumps(report, sort_keys=True, indent=2))
    print(counts, sum(sizes.values()), rejected, quarantined)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--prior", type=Path, action="append", default=[])
    parser.add_argument("--admit-apollo-rs", action="store_true")
    parser.add_argument("--code", type=Path, default=Path.home() / "code")
    args = parser.parse_args()
    current = inventory(args.code)
    require(current == json.loads((args.root / "inventory.json").read_text()), "changed inventory")
    collect(args.root, current["packages"], args.bank, args.prior, args.admit_apollo_rs)
