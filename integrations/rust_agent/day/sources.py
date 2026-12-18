"""Read local pinned shards. Paper input is text only, never invoke TeX."""
from hashlib import sha256
import json
import re
from urllib.parse import urlsplit

import pyarrow.parquet as pq

from ..contracts import require
from ..corpus.collect import SECRET

AUDIENCE = {
    "young_children": "early", "children": "early",
    "middle_school_students": "middle", "high_school_studnets": "high",
    "high_school_students": "high",
}
OTHER_CODE = re.compile(
    r"(?im)^\s*(?:def \w+\(|from \w+ import |import (?:sys|os|numpy|torch|pandas)\b|"
    r"#include\s*[<\"]|public static void |function \w+\(|\x60{3}(?!rust\b))"
)
LICENSE = re.compile(r"https?://creativecommons.org/(?:licenses/by/[34]\.0|publicdomain/zero/1\.0)/?")
# Use the body and drop common typesetting boilerplate, diagrams, citations and code.
ENV = re.compile(r"\\begin\{(figure\*?|table\*?|tikzpicture|lstlisting|minted|verbatim|algorithm\*?)\}"
                 r".*?\\end\{\1\}", re.S)
CITATION = re.compile(r"\\(?:cite[a-z]*|ref|label|includegraphics)\*?(?:\[[^\]]*\])?\{[^}]*\}")
SOURCE_NAMES = ("english", "school", "papers", "rust")


def split(key):
    return "validation" if int(sha256(key.encode()).hexdigest(), 16) % 100 == 0 else "train"


def body(tex):
    text = tex.partition(r"\begin{document}")[2] or tex
    text = re.split(r"\\(?:bibliography\{|begin\{thebibliography\}|end\{document\}|appendix\b)", text)[0]
    text = re.sub(r"(?m)(?<!\\)%.*$", "", text)
    text = CITATION.sub("", ENV.sub("", text))
    text = re.sub(r"\\(?:sub)*section\*?\{([^{}]+)\}", r"\n\n\1\n", text)
    return re.sub(r"\n\s*\n", "\n\n", text).strip()


def parquet(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(256, columns=columns, use_threads=False):
        yield from batch.to_pylist()


def prose(root, source):
    path = root / (source+".parquet")
    if source == "english":
        for row in parquet(path, ["text", "metadata", "id"]):
            info = row["metadata"]
            if info["language"] != "en" or info["language_score"] < .85 or info["int_score"] < 3:
                continue
            try:
                host = (urlsplit(info["url"]).hostname or "").removeprefix("www.")
            except ValueError:
                continue
            if host:
                yield dict(id=row["id"], host=host, split=split(host)), row["text"]
    elif source == "school":
        for row in parquet(path, ["text", "audience", "format", "prompt"]):
            grade = AUDIENCE.get(row["audience"])
            if grade and (row["format"].startswith("textbook") or
                          (grade == "early" and row["format"] == "story_children")):
                key = sha256(row["prompt"].strip().encode()).hexdigest()
                yield dict(id=key, grade=grade, format=row["format"], split=split(key)), row["text"]
    else:
        require(source == "papers", "unknown source")
        for row in parquet(path, ["text", "paper_id", "primary_category", "license"]):
            cat = row["primary_category"]
            if not (cat or "").startswith("cs.") or not LICENSE.fullmatch(row["license"] or ""):
                continue
            if not row["text"] or len(row["text"]) > 500_000:
                continue
            key = row["paper_id"]
            yield dict(id=key, category=cat, license=row["license"], split=split(key)), body(row["text"])


def documents(root, source):
    if source == "rust":
        with (root/"rust.jsonl").open() as stream:
            for info in map(json.loads, stream):
                # Generated API surfaces otherwise dominate the Rust stream.
                if info["family"] in {"github.com/microsoft/windows-rs", "github.com/retep998/winapi-rs"}:
                    continue
                if info["path"].startswith("web-sys-"):
                    continue
                raw = info.pop("text").encode()
                yield info, raw
        return
    seen = set()
    for info, text in prose(root, source):
        if not text or len(text) < 600 or len(text) > 300_000 or OTHER_CODE.search(text):
            continue
        raw = text.strip().encode()
        if SECRET.search(raw):
            continue
        key = sha256(b" ".join(raw.split())).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        info["sha256"] = key
        yield info, raw
