"""Fuse source candidates and the workday bank with validation-first filtering."""
import argparse
from array import array
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from ..contracts import Tokenizer, digest, require
from ..corpus.collect import Collector, GENERATED, SECRET
from ..corpus.sources import sha
from ..day.bank import CHUNK
from ..day.codec import encoder, encoded
from .deps import license_allowed, reject
from .deps_inventory import BINDING, PLATFORM
from .freeze import APOLLO, BUCKETS, RETIRED, metadata, policy, retained

MIN_SPAN = 96


def workday(day):
    for info in metadata(day/"rust.jsonl"):
        if info["family"] in {"github.com/microsoft/windows-rs", "github.com/retep998/winapi-rs"}:
            continue
        if info["path"].startswith("web-sys-"):
            continue
        yield info


def old_train(day):
    for t in workday(day):
        if retained(t):
            continue
        crate = t.get("crate", "")
        if t["source"] == "router":
            # Use only the source collector's reviewed Git snapshots for the workspace.
            continue
        else:
            bucket = {"apollo-compiler": "compiler", "apollo-parser": "parser"}.get(crate)
            t.update(kind="crate", revision=t["crate_version"],
                     bucket=bucket or ("other_apollo" if t["family"].startswith(APOLLO) else "deps"))
        yield t


def normalized(raw):
    return b"".join(raw.split())


def reason(t, held, targets):
    if t["family"] in held:
        return "reserved_family"
    if not t.get("license") or not t.get("revision") or not t.get("path"):
        return "provenance"
    raw = t["text"].encode()
    require(sha(raw) == t["sha256"], "source digest mismatch")
    require(t["bucket"] in BUCKETS, "unknown training bucket")
    if not raw.strip() or b"\0" in raw or GENERATED.search(raw[:1024]) or SECRET.search(raw):
        return "content"
    # Both the whole targeted file and the answer itself are excluded.
    if t["kind"] == "crate":
        if not license_allowed(t["license"], t["family"]):
            return "license_review"
        if BINDING.search(t["crate"]) or PLATFORM.match(t["crate"]):
            return "platform_or_binding"
        problem = reject(t["path"], raw)
        if problem:
            return problem
    normalized_raw = normalized(raw)
    if t["sha256"] in targets[0] or any(x in normalized_raw for x in targets[1]):
        return "dev_overlap"
    return None


def candidates(day, source, deps, dev, held, excluded):
    files = set()
    answers = set()
    for task in metadata(dev):
        require(task["split"] == "dev" and task["answer"].strip(), "invalid dev task")
        files.add(task["sha256"])
        answers.add(normalized(task["answer"].encode()))
    require(answers, "no development exclusions")
    targets = (files, sorted(answers))
    index = Collector(0, 0, 42)
    for t in workday(day):
        if retained(t):
            index.duplicate(t["text"].encode())
    prior = {t["sha256"] for t in metadata(day/"bank/rust.jsonl") if t["split"] == "train"}
    # Prefer the audited Git sources. Crate and old bank copies get lower priority.
    for origin, rows in [("source", metadata(source)), ("deps", metadata(deps)),
                         ("prior", old_train(day))]:
        for t in rows:
            skip = reason(t, held, targets)
            if skip:
                excluded[f"{origin}/{skip}"] += 1
                continue
            raw = t.pop("text").encode()
            if index.duplicate(raw):
                excluded[f"{origin}/duplicate"] += 1
                continue
            t.update(origin=origin, split="train", prior_file=t["sha256"] in prior)
            yield t, raw
        print("Filtered", origin, excluded, flush=True)


def chunks(ids):
    for pos in range(0, len(ids), CHUNK):
        span = ids[pos:pos+CHUNK]
        if len(span) >= MIN_SPAN:
            yield pos, span, pos + len(span) == len(ids)


def build(day, split, source, deps, dev, out):
    require(not out.exists() and sys.byteorder == "little" and array("H").itemsize == 2,
            "need a new bank directory and little-endian u16")
    held = set(policy(day, split)["held"])
    require(RETIRED not in held, "old apollo-rs split still active")
    source_meta = json.loads(source.with_name("manifest.json").read_bytes())
    dep_meta = json.loads(deps.with_name("report.json").read_bytes())
    eval_meta = json.loads(dev.with_name("manifest.json").read_bytes())
    require(digest(source) == source_meta["files"]["train.jsonl"] and
            digest(deps) == dep_meta["candidates_sha256"] and
            digest(dev) == eval_meta["dev_sha256"] and
            eval_meta["tokenizer_sha256"] == source_meta["tokenizer_sha256"] == digest(day/"tokenizer.json")
            and dep_meta["bank_sha256"] == source_meta["prior_sha256"] == digest(day/"rust.jsonl"),
            "incompatible candidate manifests")
    paths = {"policy": split/"policy.json", "source": source, "deps": deps, "dev": dev}
    inputs = {k: digest(v) for k, v in paths.items()}
    codec = Tokenizer.load(day/"tokenizer.json")
    native = encoder(codec)
    skipped, counts, tokens, fresh = Counter(), Counter(), Counter(), Counter()
    seen = set()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        tmp = Path(folder)
        stream = candidates(day, source, deps, dev, held, skipped)
        with (tmp/"rust.bin").open("wb") as bank, (tmp/"spans.jsonl").open("x") as meta:
            for t, ids in encoded(native, stream):
                bucket = t["bucket"]
                if not counts[bucket]:
                    require(codec.encode(codec.decode(ids)) == ids, "native codec mismatch")
                if len(ids) < MIN_SPAN:
                    skipped["short"] += 1
                for pos, span, end in chunks(ids):
                    key = sha(normalized(codec.decode(span)))
                    if key in seen:
                        skipped["repeated_span"] += 1
                        continue
                    seen.add(key)
                    bank.write(array("H", [len(span), int(end)] + span + [0]*(CHUNK-len(span))))
                    print(json.dumps(dict(t, offset=pos, length=len(span), span_key=key),
                                     separators=(",", ":")), file=meta)
                    counts[bucket] += 1
                    tokens[bucket] += len(span)
                    if not t["prior_file"]:
                        fresh[bucket] += len(span)
        require(all(counts[k] for k in BUCKETS), "missing training bucket")
        require(inputs == {k: digest(v) for k, v in paths.items()}, "source changed while packing")
        info = dict(inputs=inputs, rows=counts, tokens=tokens, tokens_in_nonmatching_files=fresh,
                    exclusions=skipped, bank=digest(tmp/"rust.bin"), spans=digest(tmp/"spans.jsonl"))
        (tmp/"bank.json").write_text(json.dumps(info, indent=2)+"\n")
        tmp.rename(out)
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("day", "split", "source", "deps", "dev", "out"):
        p.add_argument(name, type=Path)
    build(**vars(p.parse_args()))
