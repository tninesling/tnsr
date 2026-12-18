"""Mine small historical replacement tasks. Only read immutable Git objects."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from ..contracts import ROUTER_SPLIT, VERSION, digest, require

TEST = re.compile(r"#\s*\[[^\]]*\btests?\b|\bmod\s+\w*tests?\b|include!\s*\(", re.I)
SECRET = re.compile(r"PRIVATE KEY|password|secret|api[_-]?key|bearer\s+|gh[pousr]_|"
                    r"AKIA[A-Z0-9]{16}|[A-Za-z0-9+/]{48}", re.I)
SOURCE = re.compile(r"[\w./-]+/src/[\w./-]+\.rs", re.ASCII)


def git(repo, *args):
    return subprocess.check_output(
        ["git", "--no-replace-objects", "-C", str(repo), *args], timeout=10,
        env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0",
                 GIT_TERMINAL_PROMPT="0", GIT_ALLOW_PROTOCOL=""),
    )


def history(repo, split):
    pins = json.loads(ROUTER_SPLIT.read_bytes())
    require(pins["version"] == VERSION and split in ("dev", "test"), "invalid split")
    start, end = (("train_revision", "dev_end") if split == "dev"
                  else ("dev_end", "test_end"))
    chain = git(repo, "rev-list", "--first-parent", "--max-count=101",
                pins[end]).decode().splitlines()[::-1]
    require(len(chain) == 101 and chain[0] == pins[start] and chain[-1] == pins[end],
            "Router first-parent history disagrees with pinned split")
    return zip(chain, chain[1:])


def extract(path, before, after):
    """Require one small replacement surrounded by unchanged source on both sides."""
    if not SOURCE.fullmatch(path) or re.search(r"test|fixture|generated|vendor", path, re.I):
        return None
    old, new = before.splitlines(keepends=True), after.splitlines(keepends=True)
    left = 0
    while left < min(len(old), len(new)) and old[left] == new[left]:
        left += 1
    right = 0
    while right < min(len(old), len(new)) - left and old[-1-right] == new[-1-right]:
        right += 1
    if (not left or not right or not 1 <= len(old) - left - right <= 4
            or not 1 <= len(new) - left - right <= 4):
        return None
    # Keep parent source before the first possible inline test boundary only.
    stop = next((i for i, line in enumerate(old) if TEST.search(line)), len(old))
    if len(old) - right >= stop:
        return None
    prefix = "".join(old[max(0, left-12):left])
    suffix = "".join(old[len(old)-right:min(stop, len(old)-right+12)])
    answer = "".join(new[left:-right])
    if (not answer.strip() or answer.strip().startswith(("//", "#"))
            or answer.strip() in before or TEST.search(answer)
            or SECRET.search(prefix + suffix + answer) or "\0" in prefix + suffix + answer
            or len((prefix + suffix).encode()) > 4096 or len(answer.encode()) > 256):
        return None
    return dict(prompt=f"Complete the missing Rust lines in {path}.\n", prefix=prefix,
                suffix=suffix, answer=answer, line=left+1, removed=len(old)-left-right)


def candidates(repo, split):
    for parent, revision in history(repo, split):
        changes = git(repo, "diff-tree", "--no-commit-id", "-r", "--no-renames", "--raw",
                      "--no-abbrev", "-z", "--diff-filter=M", parent, revision, "--", "*.rs")
        parts = iter(changes.rstrip(b"\0").split(b"\0"))
        for header, raw in zip(parts, parts):
            mode, new_mode, old, new, _ = header.decode().split()
            path = raw.decode(errors="replace")
            if mode != ":100644" or new_mode != "100644" or not SOURCE.fullmatch(path):
                continue
            blobs = [old, new]
            if any(int(git(repo, "cat-file", "-s", oid)) > 512_000 for oid in blobs):
                continue
            try:
                task = extract(path, *(git(repo, "cat-file", "blob", oid).decode()
                                       for oid in blobs))
            except UnicodeDecodeError:
                continue
            if task:
                yield dict(task, version=VERSION, id=f"{revision[:12]}-{old[:12]}",
                           split=split, kind="repository", parent=parent, revision=revision,
                           repository="apollographql/router",
                           path=path, parent_blob=old, max_new_tokens=256,
                           split_sha256=digest(ROUTER_SPLIT))


def mine(repo, split, limit):
    # Scan dev before reserving test candidates. Never inspect test when mining dev.
    seen = set()
    selected = []
    for part in ("dev", "test") if split == "test" else ("dev",):
        for task in candidates(repo, part):
            keys = [hashlib.sha256("".join(text.split()).encode()).digest()
                    for text in (task["answer"], task["prefix"] + task["suffix"])]
            if any(key in seen for key in keys):
                continue
            seen.update(keys)
            if part == split:
                selected.append(task)
                if len(selected) == limit:
                    return selected
    return selected


def private_path(path):
    path = Path(path).resolve()
    root = Path(__file__).resolve().parents[3] / "data"
    require(path.is_relative_to(root), "private tasks must stay under ignored data/")
    return path


def save(path, tasks):
    require(tasks, "no eligible Router tasks")
    path = private_path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600)) as f:
        for task in tasks:
            print(json.dumps(task, sort_keys=True), file=f)


def load(path, split):
    result = []
    split_hash = digest(ROUTER_SPLIT)
    for line in private_path(path).read_bytes().splitlines():
        task = json.loads(line)
        require(isinstance(task, dict) and type(task.get("version")) is int
                and task["version"] == VERSION and task.get("kind") == "repository"
                and task.get("split") == split and task.get("split_sha256") == split_hash
                and all(isinstance(task.get(k), str) and task[k]
                        for k in ("id", "answer", "prefix", "suffix", "prompt"))
                and type(task.get("max_new_tokens")) is int
                and 0 < task["max_new_tokens"] <= 256, "invalid private Router task")
        result.append(task)
    return result
