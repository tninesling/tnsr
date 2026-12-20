"""Read pinned Git objects, first-parent license changes and changed Rust functions."""

from bisect import bisect_left
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess

from ..contracts import require


@dataclass(frozen=True)
class Repo:
    path: Path
    revision: str

    @property
    def family(self):
        return "github.com/apollographql/" + self.path.name

    def command(self, *args):
        return ["git", "--no-lazy-fetch", "--no-replace-objects", "-C", self.path, *args]

    def git(self, *args):
        return subprocess.check_output(self.command(*args))

    def tree(self, revision, *paths):
        tree = self.git("ls-tree", "-rz", revision, "--", *paths)
        for record in tree.rstrip(b"\0").split(b"\0"):
            if not record:
                continue
            header, path = record.decode().split("\t", 1)
            mode, kind, oid = header.split()
            if kind == "blob" and mode.startswith("100"):
                yield path, oid

    @contextmanager
    def blobs(self):
        """Use a single read-only cat-file process even when mining thousands of revisions."""
        with subprocess.Popen(self.command("cat-file", "--batch"), stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as proc:
            def read(oid):
                proc.stdin.write(oid.encode() + b"\n")
                proc.stdin.flush()
                key, kind, size = proc.stdout.readline().split()
                require(key.decode() == oid and kind == b"blob", f"invalid blob {oid}")
                raw = proc.stdout.read(int(size))
                require(len(raw) == int(size) and proc.stdout.read(1) == b"\n", "short blob")
                return raw

            yield read

    def licenses(self):
        """Follow root license changes including merges, even on non-Rust commits."""
        paths = ["LICENSE", "LICENSE-APACHE", "LICENSE-MIT"]
        events = self.git("log", "--first-parent", "--format=%H", self.revision,
                          "--", *paths).decode().splitlines()
        require(events, "missing license history")
        versions = {}
        for rev in events:
            files = dict(self.tree(rev, *paths))
            names = []
            for oid in files.values():
                data = self.git("cat-file", "blob", oid)[:500].strip()
                if data.startswith(b"MIT License") or b"Permission is hereby granted" in data:
                    names.append("MIT")
                elif data.startswith(b"Apache License"):
                    names.append("Apache-2.0")
                elif b"Elastic License 2.0" in data:
                    names.append("Elastic-2.0")
                else:
                    raise ValueError(f"review license {rev} {oid}")
            require(names, f"license gap at {rev}")
            versions[rev] = dict(license=" OR ".join(sorted(names, reverse=True)),
                                 license_blobs=files)
        timeline = {}
        current = None
        for rev in self.git("rev-list", "--reverse", "--first-parent",
                            self.revision).decode().splitlines():
            current = versions.get(rev, current)
            require(current, "unlicensed revision")
            timeline[rev] = current
        return timeline

    def changes(self):
        patch = self.git("log", "--first-parent", "--no-merges", "--format=REV %H %P",
                         "--patch", "--full-index", "--no-color", "--unified=0",
                         "--no-ext-diff", "--no-textconv", "--ignore-all-space",
                         "--find-renames", "--diff-filter=AM", self.revision, "--", "*.rs")
        yield from parse_changes(patch)


@dataclass(frozen=True)
class Change:
    revision: str
    parent: str
    path: str
    before: str
    after: str
    additions: list


def parse_changes(patch):
    """Read only regular-file diffs. Hunk coordinates are one-based and end exclusive."""
    for commit in re.split(rb"^REV ", patch, flags=re.M)[1:]:
        header, _, rest = commit.partition(b"\n")
        ids = header.decode().split()
        if len(ids) != 2:
            continue
        for diff in re.split(rb"^diff --git ", rest, flags=re.M)[1:]:
            index = re.search(rb"^index (\w{40})\.\.(\w{40})(?: 100[0-7]{3})?$", diff, re.M)
            path = re.search(rb"^\+\+\+ b/([^\t\n]+\.rs)\t?$", diff, re.M)
            if not index or not path or b"new file mode 120000" in diff[:300]:
                continue
            before, after = (x.decode() for x in index.groups())
            additions = []
            for first, size in re.findall(rb"^@@ -[\d,]+ \+(\d+)(?:,(\d+))? @@", diff, re.M):
                start, count = int(first), int(size or 1)
                if count:
                    additions.append((start, start + count))
            yield Change(*ids, path[1].decode(), before, after, additions)


SIGNATURE = re.compile(
    rb"^( {0,16})(?:pub(?:\([^)\n]+\))? )?(?:(?:async|unsafe|const) )*fn (\w+)\s*[<(]", re.M
)


@dataclass(frozen=True)
class Function:
    name: str
    start: int
    end: int
    added: int


def functions(raw, additions=None):
    """Conservative rustfmt-style boundaries. Include immediately preceding docs and attributes."""
    starts = [0] + [m.end() for m in re.finditer(b"\n", raw)]
    for match in SIGNATURE.finditer(raw):
        indent, name = match.groups()
        limit = min(len(raw), match.start() + 8192)
        opening = raw.find(b"{", match.end(), min(limit, match.end() + 1024))
        if opening < 0 or b";" in raw[match.end():opening]:
            continue
        close = raw.find(b"\n" + indent + b"}\n", opening, limit)
        if close < 0 and raw.endswith(b"\n" + indent + b"}") and limit == len(raw):
            close = len(raw) - len(indent) - 2
        if close < opening or SIGNATURE.search(raw, match.end(), close):
            continue
        end = close + len(indent) + 2
        line = bisect_left(starts, match.start())
        last = bisect_left(starts, end)
        added = 0
        if additions is not None:
            added = sum(max(0, min(stop, last + 1) - max(first, line + 1))
                        for first, stop in additions)
            if added < 4:
                continue
        while line > 0 and match.start() - starts[line - 1] <= 768:
            prev = raw[starts[line - 1]:starts[line]].strip()
            if not prev.startswith((b"///", b"#[")):
                break
            line -= 1
        yield Function(name.decode(), starts[line], end, added)
