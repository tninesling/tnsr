"""Read regular source members only, never check out or build downloaded code."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
import tomllib

from ..apollo.deps import license_allowed, reject
from ..apollo.source import PRIVATE
from ..contracts import digest, require
from ..corpus.collect import Collector
from ..corpus.sources import crate_family, sha

PINS = Path(__file__).with_name("pins.json")
EXCLUDED = {
    "golden", "goldens", "out", "expected", "bindgen", "generated_code", "output", "outputs",
    "thirdparty", "test-output", "compile-fail", "compile_fail", "compile-errors", "corpus",
    "fuzz_targets", "fail", "trybuild", "fixtures.rs", "schemas", "parser_tests", "test_data",
    "testdata", "test_cases", "tests-fail", "tests-fmt", "xtask", "test-fixtures",
    "wasm-bindgen", "codegen", "generated.rs", "snapshots", "autogen", "bindings.rs",
}
AUTO = re.compile(rb"(?i)generated from|machine generated|this file is generated|"
                  rb"do not modify|do not manually edit|automatically derived|generated code follows")
LICENSE = re.compile(r"(?i)(license|licence|copying|unlicense|notice)(?:[._-].*)?")


def source_filter(path, raw):
    if path.startswith(("tests/source/", "tests/warning/", "tests/parse-fail/", "tests/compile-fail/")):
        return "negative_or_format_fixture"
    if EXCLUDED.intersection(path.lower().split("/")) or re.search(
            r"(?:^|/)(?:bad_|invalid_|generated_|autogen_|generated\.).*\.rs$", path.lower()):
        return "fixture_or_generated"
    if AUTO.search(raw[:2048]) or raw.count(b"#[doc = ") > 5 or raw.count(b":: serde ::") > 3:
        return "generated_pattern"
    if re.search(rb"(?i)\b(?:[AL]?GPL|CDDL|GNU (?:General|Lesser))\b", raw[:2048]):
        return "header_review"
    return reject(path, raw) or ("private_or_opaque" if PRIVATE.search(raw) else None)


def identify(raw):
    text = b" ".join(raw.lower().split())
    if b"llvm exception" in text or b"llvm-exception" in text:
        return None
    if text.startswith(b"apache license version 2.0"):
        return "Apache-2.0"
    if text.startswith(b"mozilla public license version 2.0"):
        return "MPL-2.0"
    if text.startswith(b"bsd 2-clause license"):
        return "BSD-2-Clause"
    if b"permission is hereby granted, free of charge" in text and b"the software is provided" in text:
        return "MIT"
    return None


def select_license(declared, licenses, local):
    """Choose only a license supported by both package and repository notices."""
    if not isinstance(declared, str):
        return None
    declared = declared.replace("Unlicense/MIT", "Unlicense OR MIT")
    if declared == "MPL-2.0":
        return declared if local and declared in licenses else None
    if not license_allowed(declared, ""):
        return None
    options = set(declared.replace("/", " OR ").split(" OR "))
    return next((k for k in ("MIT", "Apache-2.0", "BSD-2-Clause")
                 if k in licenses and k in options), None)


def file_license(license_id, raw):
    if license_id is None:
        return False
    markers = re.findall(rb"(?i)SPDX-License-Identifier:[^\n]*", raw[:2048])
    return all(mark.split(b":", 1)[1].strip() == license_id.encode() for mark in markers)


def resolve(path, manifests):
    for parent in path.parents:
        if parent not in manifests:
            continue
        doc = manifests[parent]
        pkg = doc.get("package", {})
        workspace = next((manifests[p]["workspace"].get("package", {})
                          for p in path.parents if "workspace" in manifests.get(p, {})), {})
        return {k: workspace.get(k) if v == {"workspace": True} else v for k, v in pkg.items()}
    return {}


def scan(args):
    root, repo, pin = args
    name = repo.split("/")[1]
    family = "github.com/" + repo.lower()
    require(Collector(0, 20, 42).split(family) == "train", "reserved family")
    archive = root/"archives"/(name+".tar.gz")
    require(digest(archive) == pin["sha256"], "archive mismatch: "+repo)
    files, licenses, manifests = {}, {}, {}
    skipped = Counter()
    notices = root/"scan"/"notices"/name
    with tarfile.open(archive, "r|gz") as tar:
        require(tar.pax_headers.get("comment") == pin["revision"], "revision mismatch: "+repo)
        for member in tar:
            if not member.isfile():
                continue
            prefix, _, rel = member.name.partition("/")
            path = PurePosixPath(rel)
            require(prefix == name+"-HEAD" and not path.is_absolute() and
                    ".." not in path.parts and str(path) == rel, "invalid archive path")
            if LICENSE.fullmatch(path.name):
                require(member.size < 2_000_000, "oversized notice")
                raw = tar.extractfile(member).read()
                target = notices/rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as f:
                    f.write(raw)
                licenses[path] = dict(license=identify(raw), sha256=sha(raw))
            elif path.name == "Cargo.toml":
                try:
                    manifests[path.parent] = tomllib.loads(tar.extractfile(member).read(1_000_000).decode())
                except ValueError:
                    manifests[path.parent] = {}
            elif path.suffix == ".rs":
                if member.size > 192 * 1024:
                    skipped["oversized"] += 1
                    continue
                raw = tar.extractfile(member).read()
                problem = source_filter(rel, raw)
                if problem:
                    skipped[problem] += 1
                    continue
                require(path not in files, "duplicate member")
                files[path] = raw

    root_licenses = {v["license"] for p, v in licenses.items() if len(p.parts) == 1}
    nested = {}
    for path, desc in licenses.items():
        if len(path.parts) > 1 and not path.name.lower().startswith("notice"):
            nested.setdefault(path.parent, set()).add(desc["license"])
    count = 0
    with (root/"scan"/(name+".jsonl")).open("x") as docs:
        for path, raw in sorted(files.items()):
            pkg = resolve(path, manifests)
            lic = select_license(pkg.get("license"), root_licenses, local=True)
            if not file_license(lic, raw) or pkg.get("license-file") or any(
                    parent in nested and lic not in nested[parent] for parent in path.parents):
                skipped["license_review"] += 1
                continue
            if not isinstance(pkg.get("name"), str):
                skipped["unverified_package"] += 1
                continue
            declared = crate_family(pkg)
            rec = dict(version=1, family=family, revision=pin["revision"], archive_sha256=pin["sha256"],
                       crate=pkg["name"], declared_family=declared, license=lic,
                       declared_license=pkg["license"], path=str(path), split="train", kind="snapshot",
                       bucket="deps", origin="wave", prior_file=False, permitted_use="local-training",
                       verification="public_archive", bytes=len(raw), byte_start=0, byte_end=len(raw),
                       sha256=sha(raw), text=raw.decode())
            print(json.dumps(rec, separators=(",", ":"), ensure_ascii=False), file=docs)
            count += 1
    return dict(family=family, pin=pin, scanned=count+sum(skipped.values()), accepted=count,
                exclusions=skipped, notices={str(k):v for k,v in licenses.items()},
                candidates_sha256=digest(root/"scan"/(name+".jsonl")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    pins = json.loads(PINS.read_text())
    (args.root/"scan").mkdir()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(args.root, repo, pin) for repo, pin in pins.items()]
        report = {}
        for repo, info in zip(pins, pool.map(scan, jobs), strict=True):
            report[repo] = info
            print(repo, info["accepted"], "/", info["scanned"], flush=True)
    (args.root/"scan"/"report.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
