"""Local mdBook passages. Check isolated Rust examples without executing code."""
import argparse
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
from random import Random
import re
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory

from ..contracts import Tokenizer, digest, require, validate_row
from ..corpus.collect import SECRET
from ..corpus.sources import sha
from ..day.codec import encoder, glyphs
from ..day.dataset import row, SEQUENCE
from ..evaluation.runner import bounded, compiler_command
from .bank import normalized
from .freeze import metadata

LISTS = "1b0b264d9a64d436aaed361a360cb738be88c4c6"
BOOKS = ("book", "rust-by-example", "nomicon", "lists")
SKIP = {"compile_fail", "compilefail", "does_not_compile", "ignore", "should_panic",
        "panics", "not_desired_behavior", "test_harness"}


class Pages(HTMLParser):
    """Only mdBook main text and Rust fences, including doctest setup lines."""
    def __init__(self):
        super().__init__()
        self.main = False
        self.tag = None
        self.parts = []
        self.blocks = []
        self.chapter = None
        self.flags = set()
        self.pre = 0

    def handle_starttag(self, tag, attrs):
        if tag == "main":
            self.main = True
        if not self.main:
            return
        if tag == "pre":
            self.pre += 1
        if self.tag is not None:
            return
        attrs = dict(attrs)
        if tag == "h1":
            self.chapter = attrs.get("id")
        if tag in ("h1", "h2", "h3", "p") or (tag == "code" and self.pre):
            self.tag = tag
            self.flags = set(attrs.get("class", "").split())
            self.parts = []

    def handle_data(self, data):
        if self.tag:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == "main":
            self.main = False
        if self.main and tag == "pre":
            self.pre -= 1
        if self.tag != tag:
            return
        text = "".join(self.parts).strip()
        if tag != "code":
            text = " ".join(text.split())
        if text and self.chapter and (tag != "code" or "language-rust" in self.flags):
            self.blocks.append((self.chapter, tag, self.flags, text))
        self.tag = None


def git(repo, name):
    return subprocess.check_output(["git", "--no-lazy-fetch", "--no-replace-objects",
                                    "-C", str(repo), "show", f"{LISTS}:{name}"])


def markdown(path, text):
    """The first four lists develop safe stacks and deques."""
    for index, part in enumerate(re.split(r"(?m)^```", text)):
        if index % 2:
            spec, _, body = part.partition("\n")
            flags = set(re.split("[ ,]+", spec.strip()))
            if "rust" in flags:
                yield path, "code", flags | {"edition2015"}, body.strip()
            continue
        for block in part.strip().split("\n\n"):
            block = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", block)
            text = " ".join(block.split())
            if text and not text.startswith(("<!--", "[http", "{{#")):
                yield path, "h1" if text.startswith("# ") else "p", set(), text.lstrip("# ")


def sources(docs, lists, folder):
    for book in BOOKS[:-1]:
        path = docs/book/"print.html"
        parser = Pages()
        parser.feed(path.read_text())
        parser.close()
        require(parser.blocks and not parser.main, "invalid mdBook HTML")
        skip = {"the-rust-programming-language", "foreword", "introduction", "appendix"}
        blocks = [b for b in parser.blocks if book != "book" or b[0] not in skip]
        yield book, {book+"/print.html": digest(path)}, blocks
    (folder/"lists-MIT.txt").write_bytes(git(lists, "license-MIT"))
    files = re.findall(r"\(((?:first|second|third|fourth)[\w-]*\.md)\)",
                       git(lists, "src/SUMMARY.md").decode())
    require(len(files) >= 25 and len(set(files)) == len(files), "unexpected list chapters")
    blocks, hashes = [], {}
    for name in files:
        raw = git(lists, "src/"+name)
        hashes[name] = sha(raw)
        blocks.extend(markdown(name, raw.decode()))
    yield "lists", hashes, blocks


def check_code(text, flags, command):
    if flags & SKIP or re.search(r"\b(unsafe|unimplemented!|todo!)\b|\b(?:todo|unimplemented)!|^# ", text, re.M):
        return "excluded_code"
    edition = next((f[7:] for f in flags if f.startswith("edition")), "2021")
    require(edition in {"2015","2018","2021","2024"}, "unknown edition")
    cmd = [f"--edition={edition}" if x == "--edition=2021" else x for x in command]
    code, _, error = bounded(cmd, text.encode(), 8, compiler=True)
    require(code == 0 or (code == 1 and b"error" in error), "compiler infrastructure failure")
    return "checked" if code == 0 else "rejected_by_rustc"


def passages(book, blocks, command, seen, counts):
    chapter = None
    for key, tag, flags, text in blocks:
        if key != chapter:
            chapter = key
            section = key.replace("-", " ")
        if tag.startswith("h"):
            section = text
            continue
        raw = text.encode()
        if SECRET.search(raw) or "\x00" in text:
            counts["filtered"] += 1
            continue
        if tag == "code":
            if book == "nomicon":
                counts["prose_only"] += 1
                continue
            status = check_code(text, flags, command)
            counts[status] += 1
            if status != "checked":
                continue
            text = "```rust\n"+text+"\n```"
        fp = sha(normalized(raw))
        if fp in seen:
            counts["duplicate"] += 1
            continue
        seen.add(fp)
        yield chapter, section, text


def chunks(codec, passages):
    """Do not cut a code block or join unrelated chapters in a training row."""
    native = encoder(codec)
    def length(text):
        return len(native.encode(glyphs(text.encode())).ids)
    current = []
    chapter = section = None
    for key, title, paragraph in passages:
        if chapter != key or title != section:
            paragraph = "## "+title+"\n\n"+paragraph
        if current and (chapter != key or length("\n\n".join(current+[paragraph])) > 1022):
            yield chapter, "\n\n".join(current)
            current = []
        if length(paragraph) <= 1022:
            current.append(paragraph)
        chapter, section = key, title
    if current:
        yield chapter, "\n\n".join(current)


def prepare(day, lists, dev, out):
    require(not out.exists(), "choose a fresh lesson directory")
    docs = Path(subprocess.check_output(["rustup", "doc", "--path"], text=True).strip()).parent
    codec = Tokenizer.load(day/"tokenizer.json")
    command = compiler_command(True)
    require(check_code("fn main() {}", set(), command) == "checked", "compiler unavailable")
    targets = [normalized(r["answer"].encode()) for r in metadata(dev)]
    require(len(targets) == 100, "expected frozen Apollo dev suite")
    info = dict(tokenizer=digest(day/"tokenizer.json"), dev=digest(dev), lists_commit=LISTS,
                rustc=subprocess.check_output(["rustc","--version"], text=True).strip(),
                sources={}, stats={})
    seen = set()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)
        copyfile(docs.parent/"COPYRIGHT.html", folder/"rust-COPYRIGHT.html")
        for license_file in ("MIT.txt", "Apache-2.0.txt"):
            copyfile(docs.parent/"licenses"/license_file, folder/license_file)
        with (folder/"lessons.jsonl").open("x") as f:
            for book, hashes, blocks in sources(docs, lists, folder):
                counts = Counter()
                info["sources"][book] = hashes
                parts = passages(book, blocks, command, seen, counts)
                for chapter, text in chunks(codec, parts):
                    ids = codec.encode(text.encode())
                    if len(ids) < 64:
                        counts["short"] += 1
                        continue
                    clean = normalized(text.encode())
                    if any(target in clean for target in targets):
                        counts["dev_overlap"] += 1
                        continue
                    key = f"lesson-{book}-{counts['rows']}"
                    record = row(key, ids, True, False, Random(1))
                    counts["targets"] += validate_row(record, SEQUENCE, codec.vocab_size)
                    counts["rows"] += 1
                    counts["code_blocks"] += text.count("```rust\n")
                    print(json.dumps(dict(book=book, chapter=chapter, sha256=sha(text.encode()),
                                          record=record), separators=(",",":")), file=f)
                require(counts["rows"], f"empty {book}")
                info["stats"][book] = counts
                print(book, counts, flush=True)
        info["lessons"] = digest(folder/"lessons.jsonl")
        (folder/"manifest.json").write_text(json.dumps(info, indent=2)+"\n")
        folder.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("day", "lists", "dev", "out"):
        p.add_argument(name, type=Path)
    prepare(**vars(p.parse_args()))
