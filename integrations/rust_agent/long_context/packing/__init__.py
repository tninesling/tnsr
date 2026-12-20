"""Build non-overlapping long Rust sequences from pre-screened JSONL sources."""

from array import array
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from ...contracts import ROUTER_SPLIT, SPECIAL, Tokenizer, digest, require, validate_row

LENGTHS = (2048, 4096, 8192)
SPLITS = ("validation", "train")


def dump(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True) + "\n"


def read_sources(inputs, policy=None):
    retired = "github.com/apollographql/apollo-rs"
    held = set()
    if policy is not None:
        require(policy["version"] == 2 and policy["retired"] == [retired]
                and policy["router_split"] == digest(ROUTER_SPLIT),
                "expected frozen Apollo v2 policy")
        held = set(policy["held"])
        require(held and retired not in held, "invalid holdout families")
    families = {}
    documents = {s: [] for s in SPLITS}
    router = json.loads(ROUTER_SPLIT.read_bytes())
    for index, path in enumerate(inputs):
        with path.open("rb") as f:
            for line, raw in enumerate(f, 1):
                doc = json.loads(raw)
                location = f"{path}:{line}"
                for key in ("family", "path", "text", "sha256", "split"):
                    require(isinstance(doc.get(key), str) and doc[key].strip(),
                            f"{location}: missing {key}")
                split = doc["split"]
                require(split in SPLITS, f"{location}: invalid split")
                require(doc.get("sequence") in (*LENGTHS, None), f"{location}: invalid sequence")
                family = doc["family"].strip().lower().removesuffix("/").removesuffix(".git")
                retired_example = (policy is not None and split == "train" and family == retired
                                   and doc.get("retired_holdout") is True
                                   and doc.get("day_exact_split") == "validation")
                require(retired_example or doc.get("day_exact_split") in (split, None),
                        f"{location}: conflicts with earlier split")
                require(split != "train" or family not in held, f"{location}: held family in train")
                require(families.setdefault(family, split) == split,
                        f"{location}: family {family} spans splits")
                if family.endswith(router["repository"]):
                    require(split == "train" and doc.get("revision") == router["train_revision"],
                            f"{location}: expected pinned Router training revision")
                require(sha256(doc["text"].encode()).hexdigest() == doc["sha256"],
                        f"{location}: text SHA-256 mismatch")
                documents[split].append((index, line, doc))
    return documents


def fingerprints(text):
    """Whitespace-normalized document plus substantial consecutive source lines."""
    lines = [b" ".join(line.split()) for line in text.encode().splitlines() if line.strip()]
    yield sha256(b" ".join(lines)).digest()
    for start in range(len(lines) - 7):
        block = b" ".join(lines[start:start + 8])
        if len(block) >= 256:
            yield sha256(block).digest()


def encode_fn(codec):
    try:
        from ...day.codec import encoder, glyphs
    except ModuleNotFoundError as exc:
        if exc.name != "tokenizers":
            raise
        return codec.encode
    native = encoder(codec)
    return lambda raw: native.encode(glyphs(raw)).ids


def collect(inputs, codec, lengths, policy, progressive=False):
    docs = read_sources(inputs, policy)
    encode = encode_fn(codec)
    rows = {n: {s: [] for s in SPLITS} for n in lengths}
    seen = {n: set() for n in lengths}
    counts = {n: Counter() for n in lengths}
    overlap = set()
    # Validation can use the same held documents across context lengths.
    # For a progressive run, reserve the linked files for their paired row
    # before considering standalone windows from those files.
    reserved = set()
    if progressive:
        for _, _, doc in docs["train"]:
            if doc.get("sequence") not in lengths or not doc.get("sources"):
                continue
            components = [source["sha256"] for source in doc["sources"]]
            require(len(components) == len(set(components)) and not reserved.intersection(components),
                    "linked examples reuse a file")
            reserved.update(components)
    for split in SPLITS:
        exact = set()
        for index, line, doc in docs[split]:
            sizes = [n for n in lengths if doc.get("sequence") in (None, n)]
            # Reserve validation excerpts even when they would be too short to pack.
            if split == "train" and doc["sha256"] in reserved:
                for n in sizes:
                    counts[n]["reserved_for_pair"] += 1
                continue
            marks = fingerprints(doc["text"])
            whole = next(marks)
            reason = None
            if split == "validation":
                overlap.add(whole)
                overlap.update(marks)
            elif whole in overlap or any(mark in overlap for mark in marks):
                reason = "validation_overlap"
            if whole in exact:
                reason = f"{split}_duplicate"
            if reason:
                for n in sizes:
                    counts[n][reason + "_documents"] += 1
                continue
            exact.add(whole)
            if not sizes:
                continue
            raw = doc["text"].encode()
            if len(raw) < min(sizes) - 1 and not doc.get("sequence"):
                for n in sizes:
                    counts[n][split + "_short_documents"] += 1
                continue
            tokens = encode(raw)
            require(codec.decode(tokens) == raw, "BPE round trip failed")
            if progressive and split == "train" and not doc.get("sequence"):
                longest = max((n for n in sizes if n - 1 <= len(tokens)), default=None)
                if longest:
                    for n in sizes:
                        if n != longest:
                            counts[n]["assigned_to_other_stage"] += 1
                    sizes = [longest]
            for n in sizes:
                width = n - 1
                if doc.get("sequence"):
                    require(n * 3 // 4 <= len(tokens) <= width,
                            f"input {index}:{line}: curated example outside length range")
                    stops = [len(tokens)]
                else:
                    stops = range(width, len(tokens) + 1, width)
                    counts[n][split + "_tail_tokens"] += len(tokens) % width
                    if not stops:
                        counts[n][split + "_short_documents"] += 1
                for end in stops:
                    start = max(0, end - width)
                    ids = tokens[start:end]
                    key = sha256(codec.decode(ids)).hexdigest()
                    if key in seen[n]:
                        counts[n][split + "_duplicate_windows"] += 1
                        continue
                    seen[n].add(key)
                    lineage = dict(input=index, line=line, family=doc["family"], path=doc["path"],
                                   source_sha256=doc["sha256"], token_start=start, token_end=end,
                                   complete=end == len(tokens), split=split, id=key)
                    for field in ("bucket", "revision", "license", "kind", "retired_holdout", "sources", "relation", "retired_validation"):
                        if field in doc:
                            lineage[field] = doc[field]
                    rows[n][split].append((lineage, array("H", ids)))
    return rows, counts


def framed(info, ids, n):
    pad = n - 1 - len(ids)
    return dict(version=1, id=info["id"], starts=[0],
                tokens=[SPECIAL["bos"], *ids, SPECIAL["eos"]] + [SPECIAL["pad"]] * pad,
                loss_mask=[1] * len(ids) + [int(info["complete"])] + [0] * pad)


def write_dataset(root, n, rows, counts, tokenizer, vocab, seed, sources, policy_hash):
    root.mkdir()
    copyfile(tokenizer, root / "tokenizer.json")
    batch = 8192 // n
    shards = []
    provenance = root / "provenance.jsonl"
    with provenance.open("x") as lineage:
        for split in SPLITS:
            ordered = sorted(rows[split], key=lambda pair:
                             sha256(f'{seed}:{pair[0]["id"]}'.encode()).digest())
            if split == "train":
                remainder = len(ordered) % batch
                counts["train_alignment_dropped_rows"] = remainder
                ordered = ordered[:len(ordered) - remainder]
            require(ordered, f"{n}: insufficient {split} examples for a complete batch")
            path = root / (split + ".jsonl")
            total = 0
            with path.open("x") as stream:
                for info, ids in ordered:
                    row = framed(info, ids, n)
                    total += validate_row(row, n, vocab)
                    stream.write(dump(row))
                    lineage.write(dump(info))
            shards.append(dict(file=path.name, rows=len(ordered), valid_tokens=total,
                               split=split, sha256=digest(path)))
    manifest = dict(version=1, sequence=n, vocab_size=vocab, rows_per_update=batch,
                    seed=seed, shards=shards, inputs=sources, exclusions=counts,
                    policy_sha256=policy_hash,
                    split_sha256=digest(ROUTER_SPLIT), tokenizer_sha256=digest(root / "tokenizer.json"),
                    provenance_sha256=digest(provenance))
    (root / "dataset.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def pack(inputs, tokenizer, output, lengths=LENGTHS, seed=4080, policy=None, progressive=False):
    require(inputs and lengths and set(lengths) <= set(LENGTHS) and len(set(lengths)) == len(lengths),
            "expected inputs and distinct supported sequence lengths")
    require(not output.exists(), f"output already exists: {output}")
    sources = [dict(file=p.name, sha256=digest(p)) for p in inputs]
    frozen = digest(tokenizer)
    codec = Tokenizer.load(tokenizer)
    raw_policy = policy.read_bytes() if policy else None
    policy_hash = sha256(raw_policy).hexdigest() if raw_policy is not None else None
    rows, counts = collect(inputs, codec, lengths, json.loads(raw_policy) if raw_policy is not None else None, progressive)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        root = Path(work) / "datasets"
        root.mkdir()
        reports = [write_dataset(root / str(n), n, rows[n], counts[n], tokenizer,
                                 codec.vocab_size, seed, sources, policy_hash) for n in lengths]
        require(all(r["tokenizer_sha256"] == frozen for r in reports), "tokenizer changed")
        require(all(digest(p) == s["sha256"] for p, s in zip(inputs, sources, strict=True)),
                "source changed")
        summary = dict(progressive=progressive, seed=seed, inputs=sources, policy_sha256=policy_hash,
                       datasets={str(n): digest(root / str(n) / "dataset.json") for n in lengths})
        (root / "index.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        root.rename(output)
    return reports
