"""Screen pinned Rust learning resources offline. No example is executed."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from ..apollo.bank import normalized
from ..apollo.freeze import metadata
from ..apollo.lessons import check_code
from ..apollo.source import PRIVATE
from ..contracts import SPECIAL, Tokenizer, digest, require
from ..corpus.collect import Collector, SECRET
from ..corpus.sources import sha
from ..day.codec import encoder, glyphs
from ..evaluation.runner import compiler_command
from .bank import windows

# (prose, examples). Text and code have separate grants in several projects.
SOURCES = {
    "google/comprehensive-rust": ("CC-BY-4.0", "Apache-2.0"),
    "rust-lang/rustlings": (None, "MIT"),
    "rust-unofficial/patterns": ("MPL-2.0", "MPL-2.0"),
    "rust-lang/api-guidelines": ("MIT", "MIT"),
    "rust-embedded/book": ("CC-BY-SA-4.0", "MIT"),
    "rust-embedded/discovery": ("CC-BY-4.0", "MIT"),
    "rust-cli/book": ("MIT", "MIT"),
    "rustwasm/book": ("MIT", "MIT"),
    "tokio-rs/website": ("MIT", "MIT"),
    "TheAlgorithms/Rust": (None, "MIT"),
}
CATEGORIES = {"graph", "data_structures", "dynamic_programming", "searching", "sorting",
              "bit_manipulation", "backtracking", "string", "greedy", "geometry", "conversions"}
PII = re.compile(rb"[\w.+-]+@[\w.-]+\.\w+|/(?:home|Users)/[A-Za-z]|[A-Z]:\\Users\\|\x00")
SKIP = re.compile(r"(?i)\bunsafe\b|\b(?:todo|unimplemented|panic|unreachable|include(?:_str|_bytes)?|"
                  r"env|option_env)!|\bTODO\b|\b(?:compile_fail|should_panic|ignore|no_mangle|"
                  r"link_section|proc_macro|global_asm)\b|\bextern (?:crate|\x22)|\.\.\.$", re.M)


def allowed(name, repo):
    if name.endswith(".rs"):
        if repo == "rust-lang/rustlings":
            return name.startswith("solutions/")
        if repo == "TheAlgorithms/Rust":
            return (name.startswith("src/") and name.split("/")[1] in CATEGORIES
                    and not name.endswith("/mod.rs"))
        return repo == "google/comprehensive-rust" and name.startswith("src/") and "/solution" in name
    if not name.endswith(".md") or name.endswith(("README.md", "SUMMARY.md")):
        return False
    return (SOURCES[repo][0] and name.startswith(("src/", "content/tokio/", "microbit/src/",
                                                "f3discovery/src/"))
            and not re.search(r"(?i)(exercise|quiz|unsafe|anti_patterns|appendix|glossary)", name))


def extract(name, text):
    if name.endswith(".rs"):
        yield "rust", 0, text
        return
    # Remove inline markup and fenced blocks from the prose stream.
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)
    if "~~~" in text:
        return
    parts = re.split(r"(?m)^\s*```", text)
    if not len(parts) % 2:
        return
    for ix, part in enumerate(parts):
        if ix % 2:
            flags, _, code = part.partition("\n")
            if flags.strip() in ("", "rust", "rs", "rust,edition2021") and re.search(
                    r"\b(?:fn|impl|pub|enum|struct|trait)\s", code):
                yield "rust", ix, code.strip()
        else:
            for j, paragraph in enumerate(part.split("\n\n")):
                p = " ".join(paragraph.split())
                if (len(p) < 130 or p.startswith(("#", "[", "|", "!", ">", "<"))
                        or re.search(r"https?://|[{}]|\bTODO\b|\bfn\s|<[/a-zA-Z]", p)):
                    continue
                p = re.sub(r"\[([^\]]+)\](?:\([^)]+\)|\[[^\]]*\])", r"\1", p)
                yield "prose", f"{ix}-{j}", p


def screen(store, root, output):
    old = store/"rust-data/reading/lessons"
    tokenizer = store/"runs/rust-day/tokenizer.json"
    dev = store/"rust-data/eval/dev.jsonl"
    policy = store/"rust-data/split-v2/policy.json"
    held = set(json.loads(policy.read_text())["held"])
    manifest = json.loads((old/"manifest.json").read_text())
    require(manifest["tokenizer"] == digest(tokenizer) and manifest["dev"] == digest(dev),
            "old tokenizer or dev suite mismatch")
    require(not output.exists(), "use a fresh directory")
    codec = Tokenizer.load(tokenizer)
    native = encoder(codec)
    compiler = compiler_command(True)
    require(check_code("fn main() {}", set(), compiler) == "checked", "compiler unavailable")
    dev_rows = list(metadata(dev))
    answers = {normalized(r["answer"].encode()) for r in dev_rows}
    require(len(dev_rows) == 100 and b"" not in answers, "unexpected development set")
    protected = {r["sha256"] for r in dev_rows}
    held_windows = set()
    for r in metadata(store/"rust-data/split-v2/validation.jsonl"):
        held_windows.update(windows([i for i in r["tokens"] if i != SPECIAL["pad"]]))
    prior = []
    for r in metadata(old/"lessons.jsonl"):
        raw = codec.decode(i for i in r["record"]["tokens"] if i not in SPECIAL.values())
        prior.append(normalized(raw))
    prior.extend(normalized(r["text"].encode()) for r in metadata(store/"curriculum-v1/passages.jsonl"))
    seen = set()
    for name in ["night-2026-12-18/bank", "scale-sources-1220/bank"]:
        path = store/name/"spans.jsonl"
        require(digest(path) == json.loads((path.parent/"bank.json").read_text())["spans"], "bad bank")
        for r in metadata(path):
            seen.add(r["span_key"])
            if "duplicate_group" in r:
                seen.add(r["duplicate_group"])
            protected.add(r["sha256"])
    existing = b"\x00".join(prior)
    pins = json.loads(Path(__file__).with_name("lesson_pins.json").read_text())
    report = dict(compiler=subprocess.check_output(["rustc", "--version"], text=True).strip(),
                  tokenizer=digest(tokenizer), dev=digest(dev), policy=digest(policy), sources={})
    with TemporaryDirectory(dir=output.parent) as temp:
        target = Path(temp)
        with (target/"rust.jsonl").open("x") as code, (target/"prose.jsonl").open("x") as prose:
            for repo, (text_license, code_license) in SOURCES.items():
                family = "github.com/"+repo.lower()
                require(Collector(0, 20, 42).split(family) == "train" and family not in held, "held family")
                slug = repo.replace("/", "--")
                archive = root/"archives"/(slug+".tar.gz")
                pin = pins[repo]
                require(digest(archive) == pin["sha256"], "archive mismatch")
                counts = Counter()
                licenses = {}
                with tarfile.open(archive) as tar:
                    require(tar.pax_headers["comment"] == pin["revision"], "revision mismatch")
                    for member in tar:
                        if not member.isfile():
                            continue
                        prefix, _, name = member.name.partition("/")
                        require(prefix == repo.split("/")[1]+"-HEAD", "invalid prefix")
                        if re.fullmatch(r"(?:LICENSE|NOTICE)(?:-[\w.-]+)?|README.md", name):
                            notice = target/"notices"/slug/name
                            notice.parent.mkdir(parents=True, exist_ok=True)
                            with notice.open("xb") as f:
                                f.write(tar.extractfile(member).read())
                            licenses[name] = digest(notice)
                            continue
                        if not allowed(name, repo) or member.size > 96*1024:
                            continue
                        raw = tar.extractfile(member).read()
                        if sha(raw) in protected:
                            counts["known_file"] += 1
                            continue
                        for kind, ix, text in extract(name, raw.decode()):
                            buf = text.encode()
                            if (PRIVATE.search(buf) or SECRET.search(buf) or PII.search(buf)
                                    or kind == "rust" and SKIP.search(text)):
                                counts["filtered"] += 1
                                continue
                            ids = native.encode(glyphs(buf)).ids
                            require(codec.decode(ids) == buf, "token mismatch")
                            if not 32 <= len(ids) <= 4096:
                                counts["length"] += 1
                                continue
                            norm = normalized(buf)
                            key = sha(norm)
                            if key in seen or norm in existing:
                                counts["duplicate"] += 1
                                continue
                            if any(a in norm for a in answers) or not held_windows.isdisjoint(windows(ids)):
                                counts["overlap"] += 1
                                continue
                            if kind == "rust" and check_code(text, set(), compiler) != "checked":
                                counts["compiler_reject"] += 1
                                continue
                            seen.add(key)
                            record = dict(family=family, path=name, revision=pin["revision"],
                                          source_sha256=sha(raw), excerpt=ix, kind=kind, text=text,
                                          sha256=sha(buf), tokens=len(ids), split="train",
                                          license=code_license if kind=="rust" else text_license)
                            print(json.dumps(record), file=code if kind=="rust" else prose)
                            counts[kind] += 1
                            counts[kind+"_tokens"] += len(ids)
                require(any(k.startswith("LICENSE") for k in licenses), "missing license")
                report["sources"][repo] = dict(**pin, counts=counts, notices=licenses)
                print(repo, counts, flush=True)
        report["digests"] = {p.name:digest(p) for p in target.glob("*.jsonl")}
        (target/"report.json").write_text(json.dumps(report, indent=2)+"\n")
        target.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("store", "root", "output"):
        parser.add_argument(name, type=Path)
    screen(**vars(parser.parse_args()))
