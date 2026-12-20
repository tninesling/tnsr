"""Offline extraction from pinned public guides and installed reference manuals."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import tarfile
import tempfile


PINS = {
    "tldr-pages/tldr": ("6d8e250444d8416bdc0886507c3ef195dbc4995c",
                        "0d33e9c546c5ee4767cb2831385f48a8b29384d16243819d234e3d67fc133667",
                        "CC-BY-4.0", "tldr-pages team and contributors"),
    "denysdovhan/bash-handbook": ("662be2812b342f1f96581e444a3ab5b9df286963",
                                   "0492a6859144790d0cb13ce29a250600ede8cd9f58957a800a534f9492280475",
                                   "CC-BY-4.0", "Denys Dovhan"),
    "dylanaraps/pure-bash-bible": ("8c19d0b482b04d8d50fb72b4c5148b41ce605c6d",
                                  "11d2c8c5fcd07ec74414a5fcb36f5dca7441a28a36436438dba0bf416539c3fd",
                                  "MIT", "Dylan Araps"),
}
COMMANDS = frozenset("""
bash basename cat cd column comm cut date diff diff3 dirname dirs du echo expand false
fd file find fmt fold grep head help join jq less ls man mapfile nl paste popd printf
pushd pwd read readarray readlink realpath rev rg sed seq shuf sort stat strings tail
test tr tree true type uniq wc which xargs awk cmp expr pathchk
tac unexpand git-status git-ls-files git-grep git-log git-diff
git-show git-rev-parse git-shortlog git-blame cargo-tree cargo-metadata cargo-locate-project
cargo-help cargo-version shellcheck shopt set shift
return case for if while until select getopts declare local readonly break continue
command builtin compgen let getconf numfmt factor nproc tsort
""".split())
PURE = {"STRINGS", "ARRAYS", "LOOPS", "FILE HANDLING", "FILE PATHS",
        "PARAMETER EXPANSION", "BRACE EXPANSION", "CONDITIONAL EXPRESSIONS",
        "ARITHMETIC", "ARITHMETIC OPERATORS", "CONVERSION"}
HANDBOOK = {"Comments", "Variables", "Shell expansions", "Arrays", "Streams, pipes and lists",
            "Conditional statements", "Loops", "Functions", "Reading User Input", "Shells and modes"}
BLOCKED = re.compile(
    r"(?i)(?:\b(?:rm|sudo|python[0-9]*|pip|npm|curl|wget|chmod|chown|passwd|ssh|eval|"
    r"kill|killall|shutdown|nc|dd|mkfs|rmdir|truncate|reboot|xclip|exec|unlink|mv|cp|"
    r"password|token|secret|api_key|ssh_key|credentials?)\b|\.py\b|-delete\b|\.bashrc|"
    r"\.profile|/etc/|/proc/|/sys/|/dev/(?!null)|/home/|/root/|~(?:/|\{)|"
    r"\|\s*(?:ba)?sh\b|xargs sh\b|--max-procs|--show-email|--email|\bwhile :|>\s*\{\{|"
    r"terminal[- ]?bench|\x00|\x1b|--output|--in-place|--pre\b|\b(?:sed|awk) -i\b)"
)


def digest(data):
    return sha256(data).hexdigest()


def read_member(tar, relative):
    item = tar.getmember(f"{tar.getmembers()[0].name}/{relative}")
    if not item.isfile() or item.size > 200000:
        raise ValueError(relative)
    with tar.extractfile(item) as stream:
        return stream.read().decode()


def sections(markdown, allowed):
    """Only split headings outside code fences so shell comments stay with their code."""
    active, fenced, part = False, False, []
    for line in markdown.splitlines():
        if not fenced and re.match(r"^#{1,2} ", line):
            if active and len(part) > 1:
                yield "\n".join(part).strip()
            if line.startswith("# "):
                active = line[2:] in allowed
            part = []
        if line.startswith(chr(96) * 3):
            fenced = not fenced
        part.append(line)
    if active and not fenced and len(part) > 1:
        yield "\n".join(part).strip()


def tldr(markdown):
    prefix, *examples = markdown.split("\n- ")
    # Retain placeholder notation as documentation. Do not generate shell targets from it.
    title = prefix.splitlines()[0]
    examples = [item.strip() for item in examples if not BLOCKED.search(item)]
    if examples:
        yield (title + "\nDouble braces mark placeholders in these command examples.\n\n- "
               + "\n\n- ".join(examples))


def collect(root, originals):
    seen, records, sources, excluded = set(), [], {}, Counter()
    for repo, (rev, expected, license_id, author) in PINS.items():
        name = repo.split("/")[1]
        src = originals / f"{name}.tgz"
        if digest(src.read_bytes()) != expected:
            raise ValueError(f"archive changed: {src}")
        with tarfile.open(src, "r:gz") as tar:
            if tar.pax_headers.get("comment") != rev:
                raise ValueError("unexpected git revision")
            if name == "bash-handbook":
                notice = "# License\n" + read_member(tar, "README.md").split("\n# License\n")[1]
            else:
                notice = read_member(tar, "LICENSE.md")
            marker = "creativecommons.org/licenses/by/4.0/" if license_id == "CC-BY-4.0" else "MIT License"
            if marker not in notice:
                raise ValueError("unexpected license")
            path = root / "notices" / f"{name}.md"
            path.write_text(notice)
            sources[repo] = dict(commit=rev, archive_sha256=expected, author=author, license=license_id,
                                 notice=str(path.relative_to(root)), notice_sha256=digest(path.read_bytes()),
                                 edits="Section and example selection, added placeholder legend for tldr")
            files = ["README.md"]
            if name == "tldr":
                files = sorted(m.name.split("/", 1)[1] for m in tar.getmembers() if m.isfile()
                               and "/pages/common/" in m.name and Path(m.name).stem in COMMANDS
                               and m.name.endswith(".md"))
            for item in files:
                doc = read_member(tar, item)
                chunks = tldr(doc) if name == "tldr" else sections(doc, PURE if license_id == "MIT" else HANDBOOK)
                for chunk in chunks:
                    key = digest(" ".join(chunk.split()).encode())
                    if chunk.splitlines()[0] in {"# Variables", "# Arrays", "## Create an empty file"}:
                        excluded["quality"] += 1
                        continue
                    if not 80 <= len(chunk) <= 3600 or BLOCKED.search(chunk):
                        excluded["length_or_filter"] += 1
                        continue
                    if key in seen:
                        excluded["duplicate"] += 1
                        continue
                    seen.add(key)
                    records.append(dict(id="bash-material-" + key, text=chunk, source=repo,
                                        url=f"https://github.com/{repo}/blob/{rev}/{item}",
                                        license=license_id, author=author, kind="reference_prose",
                                        split="train", permitted_use="local-training"))
    if {r["source"] for r in records} != set(PINS):
        raise ValueError("missing source")
    return records, sources, dict(excluded)


def references(root):
    # Keep these documents in their original file formats outside train.jsonl.
    refs = root / "reference"
    refs.mkdir()
    for name in ("coreutils", "grep", "sed", "find", "diffutils"):
        path = Path("/usr/share/info") / f"{name}.info.gz"
        if b"GNU Free Documentation License" not in gzip.decompress(path.read_bytes())[:1400]:
            raise ValueError("missing manual notice")
        shutil.copyfile(path, refs / path.name)
    for name in ("man/man1/bash.1.gz", "common-licenses/GPL-3", "common-licenses/GFDL-1.3",
                 "doc/bash/copyright"):
        shutil.copyfile(Path("/usr/share") / name, refs / Path(name).name)
    return {"permitted_use": "reference-only", "origin": "/usr/share",
            "documents": {f.name: digest(f.read_bytes()) for f in sorted(refs.iterdir())}}


def build(originals, dest):
    if dest.exists():
        raise ValueError("choose a new destination")
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        root = Path(temp)
        (root / "notices").mkdir()
        rows, sources, excluded = collect(root, originals)
        data = root / "train.jsonl"
        with data.open("x") as stream:
            for row in rows:
                print(json.dumps(row, sort_keys=True, ensure_ascii=False), file=stream)
        manifest = dict(version=1, sources=sources, excluded=excluded, reference=references(root),
                        permitted_use="local-training", rows=len(rows),
                        by_source=Counter(r["source"] for r in rows),
                        text_bytes=sum(len(r["text"].encode()) for r in rows),
                        files={"train.jsonl": digest(data.read_bytes())})
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        root.rename(dest)
    print(manifest["by_source"], manifest["files"], manifest["text_bytes"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("originals", type=Path)
    cli.add_argument("dest", type=Path)
    build(**vars(cli.parse_args()))
