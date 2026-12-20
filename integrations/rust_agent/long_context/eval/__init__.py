"""Matched Rust FIM probes for the CPU score-next interface."""

from hashlib import sha256
import json
from pathlib import Path
import random
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory

from ...contracts import SPECIAL, Tokenizer, digest, require

LENGTHS = (2048, 4096, 8192)
# Each option is one token in the frozen Rust vocabulary.
CHOICES = {"field": ("size", "code", "count", "tag"), "value": ("3", "5", "7", "9")}
BANDS = ("near", "far")


def line(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n"


def declaration(kind, name, choice):
    if kind == "field":
        return f"struct Entry{name} {{ {choice}: usize }}\n"
    return f"const CAP_{name}: usize = {choice};\n"


def question(kind, name):
    if kind == "field":
        return f"fn read(item: &Entry{name}) -> usize {{ item.", " }\n"
    return f"const BUFFER: [u8; CAP_{name}] = [0; ", "];\n"


def generate(codec, sequence, kind, index):
    """Keep the local text fixed while independently varying declaration and position."""
    require(sequence in LENGTHS and index in range(4), "unsupported cell")
    choices = CHOICES[kind]
    rng = random.Random(f"tnsr-context-v1-{kind}-{index}")
    options = [codec.encode(word.encode()) for word in choices]
    require(all(len(ids) == 1 for ids in options), "single-token vocabulary mismatch")
    # Never let the identifier's spelling or the distractors depend on the label.
    name = rng.randint(10000, 99999)
    before, after = question(kind, name)
    suffix = [SPECIAL["fim_suffix"], *codec.encode(after.encode()), SPECIAL["fim_middle"]]
    header = [SPECIAL["bos"], SPECIAL["fim_prefix"]]
    encode = lambda s: codec.encode(s.encode())
    # One token remains for the completion.
    changed = [choices[index], choices[(index + 1) % 4]]
    facts = [declaration(kind, name, word) for word in changed]
    budget = sequence - 1 - len(header) - len(suffix) - len(encode(facts[0] + before))
    lines = []
    # Every complete block contains each answer once. The padding comment absorbs
    # the final sub-block gap without truncating any declaration.
    while True:
        cycle = list(choices)
        rng.shuffle(cycle)
        block = [declaration(kind, 100000 + len(lines) + j, word) for j, word in enumerate(cycle)]
        size = sum(len(encode(s)) for s in block)
        if budget - size < 4:
            break
        lines.extend(block)
        budget -= size
    filler = "// " + "0" * (budget - 3) + "\n"
    lead, body, tail = "".join(lines[:4]), "".join(lines[4:-4]) + filler, "".join(lines[-4:])
    for band in BANDS:
        pair = f"{kind}-{index}-{sequence}-{band}"
        prompts = []
        for fact in facts:
            prefix = lead + (body + fact if band == "near" else fact + body) + tail + before
            prompts.append(header + encode(prefix) + suffix)
        require(all(len(p) == sequence - 1 for p in prompts), "BPE length drift")
        offsets = [i for i, (a, b) in enumerate(zip(*prompts, strict=True)) if a != b]
        require(len(offsets) == 1, "counterfactual must change exactly one prompt token")
        offset = offsets[0]
        distance = sequence - 1 - offset
        require(distance < 128 if band == "near" else distance > sequence - 128,
                "declaration outside intended band")
        for variant, prompt in enumerate(prompts):
            # IDs never encode the correct candidate index.
            uid = sha256(f"{pair}-{variant}".encode()).hexdigest()[:24]
            request = dict(version=1, id=uid, prompt_ids=prompt, candidate_ids=[s[0] for s in options])
            label = dict(id=uid, sequence=sequence, kind=kind, band=band, item=index,
                         variant=variant, target=choices.index(changed[variant]),
                         declaration_offset=offset, answer_offset=sequence - 1, distance=distance)
            yield request, label


def rust_case(request, label, codec):
    ids = request["prompt_ids"]
    boundary = ids.index(SPECIAL["fim_suffix"])
    answer = request["candidate_ids"][label["target"]]
    return codec.decode(ids[2:boundary] + [answer] + ids[boundary + 1:-1]).decode()


def build(tokenizer, output):
    require(not output.exists(), "panel destination already exists")
    codec = Tokenizer.load(tokenizer)
    rows = [row for n in LENGTHS for kind in CHOICES for i in range(4)
            for row in generate(codec, n, kind, i)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        directory = work / "panel"
        directory.mkdir()
        # Only locally constructed references enter the compiler. Never compile model output.
        source = "".join(f"mod probe_{i} {{\n{rust_case(req, label, codec)}\n}}\n"
                         for i, (req, label) in enumerate(rows))
        (work / "reference.rs").write_text(source)
        subprocess.run(["rustc", "--edition=2024", "--crate-type=lib", "--emit=metadata",
                        "-A", "dead_code", "reference.rs"], cwd=work, check=True, timeout=120)
        copyfile(tokenizer, directory / "tokenizer.json")
        for name, records in (("requests", [r for r, _ in rows]), ("labels", [l for _, l in rows])):
            (directory / f"{name}.jsonl").write_text("".join(map(line, records)))
        distances = {}
        for n in LENGTHS:
            for band in BANDS:
                d = [l["distance"] for _, l in rows if l["sequence"] == n and l["band"] == band]
                distances[f"{n}/{band}"] = [min(d), max(d)]
        manifest = dict(version=1, cases=len(rows), sequences=LENGTHS, distances=distances,
                        reference_source_sha256=digest(work / "reference.rs"),
                        compiler=subprocess.check_output(["rustc", "--version"], text=True).strip(),
                        files={p.name: digest(p) for p in sorted(directory.iterdir())})
        (directory / "panel.json").write_text(json.dumps(manifest, indent=2) + "\n")
        directory.rename(output)
    return manifest
