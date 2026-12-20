"""Collect complete Rust source files from pinned local dependency archives."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
from tempfile import TemporaryDirectory

from ...apollo.deps import allowed, archives, reject
from ...apollo.deps_inventory import BINDING, PLATFORM, caches
from ...contracts import ROUTER_SPLIT, Tokenizer, digest, require
from ...corpus.collect import Collector
from ...corpus.sources import crate_family, sha

LENGTHS = (2048, 4096, 8192)
OMIT = re.compile(r"(^|[/_.-])(benchmarks?|tests?|examples?|mocks?|fixtures?|snapshots?|"
                  r"fuzz|testdata|test_utils|generated|golden|bindings|vendor|vendored)([/_.-]|$)", re.I)


def rows(path):
    with path.open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def clean_path(path, prefix):
    parts = PurePosixPath(path)
    require(str(parts) == path and path.startswith(prefix + "/") and ".." not in parts.parts,
            "unexpected archive path")
    return path.startswith(prefix + "/src/") and path.endswith(".rs") and not OMIT.search(path)


def signature(raw):
    return b"".join(raw.split())


def read_inputs(root):
    day = root / "runs/rust-day"
    deps = root / "apollo-deps/deps"
    split = root / "rust-data/split-v2/policy.json"
    dev = root / "rust-data/eval/dev.jsonl"
    prior = root / "runs/scaling-v1/corpus/provenance.jsonl"
    inventory = deps / "inventory.json"
    policy = json.loads(split.read_bytes())
    require(policy["version"] == 2 and policy["held"] and policy["retired"]
            and policy["router_split"] == digest(ROUTER_SPLIT), "invalid frozen split")
    for name in ["tokenizer.json", "rust.jsonl", "bank/rust.jsonl"]:
        require(digest(day / name) == policy["inputs"][name], "stale foundation " + name)
    meta = json.loads(dev.with_name("manifest.json").read_bytes())
    require(meta["dev_sha256"] == digest(dev)
            and meta["tokenizer_sha256"] == policy["inputs"]["tokenizer.json"], "stale dev set")
    held = set(policy["held"] + policy["retired"])
    names, forbidden, answers = set(), set(), set()
    for task in rows(dev):
        require(task["split"] == "dev" and task["answer"].strip(), "invalid development exclusion")
        held.add(task["family"])
        forbidden.add(task["sha256"])
        answers.add(signature(task["answer"].encode()))
    require(answers, "missing dev tasks")
    candidates = {}
    previous = defaultdict(set)
    for source, path in [("scaling", prior), ("foundation", day / "bank/rust.jsonl")]:
        for r in rows(path):
            if r["split"] != "train":
                held.add(r["family"])
                forbidden.add(r["sha256"])
                if "crate" in r:
                    names.add(r["crate"])
            else:
                previous[r["sha256"]].add(source)
            if source == "foundation" and "crate" in r:
                key = r["crate"], r["crate_version"]
                entry = dict(name=key[0], revision=key[1], checksum=r["archive_sha256"],
                             depth=999, skip=None, origin="foundation")
                require(entry == candidates.setdefault(key, entry), "inconsistent archive pin")
    for p in json.loads(inventory.read_bytes())["packages"]:
        key = p["name"], p["revision"]
        require(key not in candidates, "duplicate dependency pin")
        candidates[key] = dict(p, origin="apollo")
    for p in candidates.values():
        require(re.fullmatch(r"[\w-]+", p["name"]) and re.fullmatch(r"[\w.+-]+", p["revision"])
                and re.fullmatch("[0-9a-f]{64}", p["checksum"]), "bad archive identity")
        if PLATFORM.match(p["name"]) or BINDING.search(p["name"]):
            p["skip"] = "platform_or_binding"
    # Record exposure to the focused and extension banks, even for files that
    # supplied only a short excerpt. Never label an old file as a new example.
    inputs = [split, dev, prior, inventory, day / "tokenizer.json", day / "bank/rust.jsonl"]
    for name, subdir in [("focused", "rust-data/apollo-full"),
                         ("extension", "oxide-v2/screened/apollo-oxide")]:
        path = root / subdir / "spans.jsonl"
        require(digest(path) == json.loads(path.with_name("bank.json").read_bytes())["spans"],
                "stale prior spans")
        inputs.append(path)
        for r in rows(path):
            previous[r["sha256"]].add(name)
    hashes = {str(p.relative_to(root)): digest(p) for p in inputs}
    return candidates.values(), held, names, forbidden, answers, previous, hashes


def candidates(root, exclusions, stats):
    packages, held, names, forbidden, answers, previous, _ = exclusions
    index = Collector(0, 0, 42)
    day = root / "runs/rust-day"
    for r in rows(day / "rust.jsonl"):
        if r["split"] != "train" or r["family"] in held:
            index.duplicate(r["text"].encode())
    cache = [day / "crates", *reversed(caches(root / "apollo-deps/deps"))]
    denied = stats["excluded_packages"]
    dropped = stats["excluded_files"]
    # Group aliases across all verified crate versions before assigning splits.
    entries = list(archives(packages, cache, denied))
    blocked = {family for (p, path, meta), family in entries
               if family in held or crate_family(meta) in held or p["name"] in names}
    for (p, path, meta), family in entries:
        reason = allowed(meta, family, held | blocked, names, admit=False)
        if reason or family in blocked:
            denied[reason or "reserved_alias"] += 1
            continue
        prefix = path.name.removesuffix(".crate")
        stats["scanned_archives"][p["origin"]] += 1
        with tarfile.open(path, "r:gz") as archive:
            for member in sorted(archive, key=lambda x: x.name):
                if not member.isfile() or not member.name.endswith(".rs"):
                    continue
                if not clean_path(member.name, prefix):
                    dropped["outside_production_src"] += 1
                    continue
                if not 5800 <= member.size <= 192 * 1024:
                    dropped["size"] += 1
                    continue
                raw = archive.extractfile(member).read()
                key = sha(raw)
                reason = reject(member.name, raw)
                if not reason:
                    compact = signature(raw)
                    if key in forbidden or any(answer in compact for answer in answers):
                        reason = "held_or_dev_overlap"
                    elif index.duplicate(raw):
                        reason = "duplicate"
                if reason:
                    dropped[reason] += 1
                    continue
                item = dict(version=1, source="crates", kind="crate", bucket="deps", split="train",
                            permitted_use="local-training", family=family, path=member.name,
                            crate=p["name"], revision=p["revision"], license=meta["license"],
                            sha256=key, archive_sha256=p["checksum"], bytes=len(raw),
                            byte_start=0, byte_end=len(raw), origin=p["origin"],
                            prior_banks=sorted(previous.get(key, ())), text=raw.decode())
                if p["origin"] == "apollo":
                    item.update(lock_repo=p["lock_repo"], lock_revision=p["lock_revision"],
                                lock_sha256=p["lock_sha256"])
                yield item, raw


def collect(root, out, family_cap):
    from ...day.codec import encoded, encoder

    require(not out.exists() and family_cap > 0, "need a fresh output directory and positive cap")
    exclusions = read_inputs(root)
    print("Verified inputs", flush=True)
    stats = {k: Counter() for k in ("scanned_archives", "excluded_packages", "excluded_files",
                                    "licenses", "family_tokens", "origin_tokens")}
    by_exposure = defaultdict(Counter)
    native = encoder(Tokenizer.load(root / "runs/rust-day/tokenizer.json"))
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        temp = Path(folder)
        with (temp / "train.jsonl").open("x", encoding="utf-8") as f:
            for item, ids in encoded(native, candidates(root, exclusions, stats), batch_size=16):
                n = len(ids)
                family = item["family"]
                if n < min(LENGTHS) or n + stats["family_tokens"][family] > family_cap:
                    stats["excluded_files"]["short" if n < min(LENGTHS) else "family_cap"] += 1
                    continue
                item["target_tokens"] = n
                stats["family_tokens"][family] += n
                stats["origin_tokens"][item["origin"]] += n
                stats["licenses"][item["license"]] += 1
                for group in ("total", "prior" if item["prior_banks"] else "unmatched"):
                    by_exposure[group].update(files=1, tokens=n)
                    for length in LENGTHS:
                        by_exposure[group][f"full_spans_{length}"] += n // length
                print(json.dumps(item, ensure_ascii=False, separators=(",", ":")), file=f)
        require(by_exposure["total"]["files"] > 0, "no eligible files")
        report = dict(version=1, inputs=exclusions[-1], family_token_cap=family_cap,
                      reserved_families=sorted(exclusions[1]), family_count=len(stats["family_tokens"]),
                      exposure=by_exposure, sha256=digest(temp / "train.jsonl"), **stats)
        (temp / "report.json").write_text(json.dumps(report, sort_keys=True, indent=2)+"\n")
        temp.rename(out)
    print(json.dumps(by_exposure))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--family-cap", type=int, default=400_000)
    args = parser.parse_args()
    collect(args.root, args.out, args.family_cap)
