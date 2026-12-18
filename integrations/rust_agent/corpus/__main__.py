"""Build an offline dataset directory for the Rust agent."""

import argparse
import json
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

from ..contracts import (MAX_VOCAB, MERGE_BASE, ROUTER_SPLIT, VERSION, Tokenizer, digest,
                         require, validate_row)
from . import sources
from .bpe import fit
from .collect import Collector
from .examples import balanced_batches, mix, pack, sample, segments


def line(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n"


def collect(args, collector):
    lock = sources.snapshot(args.router, collector)
    sources.crates(lock, args.cache, collector)
    if args.text_manifest:
        sources.local_text(args.text_manifest, args.router.resolve(), collector)


def build(args, out):
    weights = dict(router=1, crates=1, english=1, cs=1)
    for item in args.weight:
        name, value = item.split("=")
        require(name in weights and int(value) > 0, "invalid source or weight")
        weights[name] = int(value)
    require(args.sequence >= 2 and (args.sequence >= 7 or not args.fim_percent)
            and MERGE_BASE <= args.vocab_size <= MAX_VOCAB and args.max_bytes > 0
            and args.fit_bytes > 0 and 0 <= args.fim_percent <= 100
            and 0 <= args.validation_percent < 100, "invalid corpus dimensions or percentages")
    frozen = args.freeze_from
    validation_bytes = None
    if frozen:
        original = json.loads((frozen / "dataset.json").read_bytes())
        base = original["recipe"]
        require(original["version"] == VERSION and original["split_sha256"] == digest(ROUTER_SPLIT)
                and original["sequence"] == args.sequence
                and original["tokenizer_sha256"] == digest(frozen / "tokenizer.json")
                and all(base[k] == getattr(args, k) for k in ("seed", "validation_percent", "fim_percent")),
                "incompatible frozen dataset")
        validation_bytes = base.get("validation_bytes", base["max_bytes"])
        codec = Tokenizer.load(frozen / "tokenizer.json")
        require(codec.vocab_size == original["vocab_size"], "incompatible vocabulary")
    collector = Collector(args.max_bytes, args.validation_percent, args.seed)
    if frozen:
        pilot = Collector(validation_bytes, args.validation_percent, args.seed)
        collect(args, pilot)
        collector.reserve_validation(pilot)
        del pilot
    collect(args, collector)
    if not frozen:
        codec = fit(sample(collector.docs, weights, args.fit_bytes), args.vocab_size)
    codec.save(out / "tokenizer.json")

    shards = []
    for split in ("train", "validation"):
        streams = {source: segments(docs, codec, args.sequence, args.fim_percent, args.seed)
                   for (part, source), docs in collector.docs.items() if part == split}
        if not streams:
            continue
        shard = out / f"{split}.jsonl"
        rows = valid = 0
        samples = pack(mix(streams, weights), split, args.sequence)
        if split == "train" and args.balance_rows is not None:
            samples = balanced_batches(samples, args.balance_rows, args.seed)
        with shard.open("w", encoding="utf8") as f:
            for row in samples:
                valid += validate_row(row, args.sequence, codec.vocab_size)
                f.write(line(row))
                rows += 1
        shards.append(dict(file=shard.name, split=split, sha256=digest(shard),
                           rows=rows, valid_tokens=valid))

    provenance = out / "provenance.jsonl"
    summary = {}
    with provenance.open("w", encoding="utf8") as f:
        for (split, source), docs in sorted(collector.docs.items()):
            total = sum(info["tokens"] for info, _ in docs)
            size = collector.sizes[source, split]
            summary[f"{split}/{source}"] = dict(documents=len(docs), bytes=size, tokens=total,
                                                tokens_per_byte=total / size)
            for info, _ in docs:
                f.write(line(info))
    recipe = dict(weights=weights, seed=args.seed, max_bytes=args.max_bytes,
                  fit_bytes=args.fit_bytes, validation_percent=args.validation_percent,
                  vocab_size=args.vocab_size, fim_percent=args.fim_percent)
    if frozen:
        expected = [s for s in original["shards"] if s["split"] == "validation"]
        require(expected and expected == [s for s in shards if s["split"] == "validation"]
                and digest(out / "tokenizer.json") == original["tokenizer_sha256"],
                "frozen validation or tokenizer changed")
        recipe.pop("fit_bytes")
        recipe.update(validation_bytes=validation_bytes, vocab_size=codec.vocab_size,
                      frozen_from_sha256=digest(frozen / "dataset.json"))
    if args.balance_rows is not None:
        recipe["balance_rows"] = args.balance_rows
    dataset = dict(version=VERSION, sequence=args.sequence, vocab_size=codec.vocab_size,
                   tokenizer_sha256=digest(out / "tokenizer.json"), split_sha256=digest(ROUTER_SPLIT),
                   provenance_sha256=digest(provenance), shards=shards, recipe=recipe,
                   inventory=collector.inventory, excluded=collector.excluded, sources=summary)
    (out / "dataset.json").write_text(line(dataset), encoding="utf8")
    return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router", type=Path, required=True, help="local Apollo Router clone")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    cargo = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    parser.add_argument("--cache", type=Path,
                        default=cargo / "registry/cache/index.crates.io-1949cf8c6b5b557f",
                        help="directory of cached .crate archives")
    parser.add_argument("--text-manifest", type=Path, help="opt-in JSON file list")
    parser.add_argument("--weight", action="append", default=[], help="repeatable SOURCE=INTEGER")
    parser.add_argument("--max-bytes", type=int, default=2**20, help="per source per split")
    parser.add_argument("--freeze-from", type=Path,
                        help="reuse this tokenizer and require byte-identical validation")
    parser.add_argument("--fit-bytes", type=int, default=512 * 1024, help="BPE fit sample cap")
    parser.add_argument("--vocab-size", type=int, default=MAX_VOCAB)
    parser.add_argument("--sequence", type=int, default=1024)
    parser.add_argument("--fim-percent", type=int, default=30)
    parser.add_argument("--validation-percent", type=int, default=10)
    parser.add_argument("--balance-rows", type=int,
                        help="balance target counts in memory for this many rows per update")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = args.output
    try:
        require(not output.exists(), "output directory already exists")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            dataset = build(args, Path(tmp))
            Path(tmp).rename(output)
        print(json.dumps(dataset, indent=2, sort_keys=True))
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError, tarfile.TarError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
