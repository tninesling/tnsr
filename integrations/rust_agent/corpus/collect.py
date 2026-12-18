"""Assign families, reject unsafe data and deduplicate across all sources."""

import re
from collections import Counter, defaultdict
from pathlib import PurePosixPath

from ..contracts import VERSION
from .sources import MAX_FILE, ROUTER, sha

SECRET = re.compile(
    rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|(?:AKIA|ASIA)[A-Z0-9]{16}"
    rb"|gh[pousr]_[a-z0-9]{20,}|github_pat_[a-z0-9_]{20,}|sk-[a-z0-9_-]{20,}"
    rb"""|(?:api[_-]?key|secret|token|password)\s*['"]?\s*[:=]\s*['"]?[a-z0-9_./+=-]{8,}"""
    rb"|bearer\s+[a-z0-9_./+=-]{12,}"
    rb"|://[^\s/:]+:[^\s/@]+@", re.I
)
GENERATED = re.compile(rb"@generated|auto[- ]?generated|generated (?:by|file)|do not edit", re.I)
EXCLUDED = {"vendor", "vendored", "generated", "third_party", "target", "node_modules"}


class Collector:
    def __init__(self, max_bytes, validation_percent, seed):
        self.max_bytes = max_bytes
        self.validation_frozen = False
        self.validation_percent = validation_percent
        self.seed = seed
        self.docs = defaultdict(list)
        self.sizes = Counter()
        self.excluded = Counter()
        self.inventory = {}
        self.fingerprints = set()
        self.line_index = defaultdict(list)
        self.line_counts = []

    def reserve_validation(self, original):
        # Insert validation fingerprints before any expanded training source.
        for (split, source), docs in original.docs.items():
            if split == "validation":
                for info, raw in docs:
                    if self.duplicate(raw):
                        raise ValueError("duplicate frozen document")
                    self.docs[split, source].append((info, raw))
                    self.sizes[source, split] += len(raw)
        self.validation_frozen = True

    def split(self, family):
        if family == ROUTER:
            return "train"
        bucket = int(sha(f"{self.seed}/{family}".encode()), 16) % 100
        return "validation" if bucket < self.validation_percent else "train"

    def reject(self, source, reason):
        self.excluded[f"{source}/{reason}"] += 1

    def full(self, source, split):
        if self.validation_frozen and split == "validation":
            return True
        return self.max_bytes - self.sizes[source, split] < min(256, self.max_bytes)

    def fits(self, source, split, size):
        if self.validation_frozen and split == "validation":
            return False
        if size > MAX_FILE:
            self.reject(source, "oversized")
        elif self.sizes[source, split] + size > self.max_bytes:
            self.reject(source, "budget")
        else:
            return True
        return False

    def duplicate(self, raw):
        key = sha(b" ".join(raw.split()))
        if key in self.fingerprints:
            return True
        # Compare sets of informative lines using an inverted index.
        lines = {line.strip() for line in raw.splitlines() if len(line.strip()) >= 16}
        if len(lines) >= 8:
            matches = Counter(i for line in lines for i in self.line_index.get(line, ()))
            if any(overlap >= 0.9 * max(len(lines), self.line_counts[i])
                   for i, overlap in matches.items()):
                return True
            for line in lines:
                self.line_index[line].append(len(self.line_counts))
            self.line_counts.append(len(lines))
        self.fingerprints.add(key)
        return False

    def add(self, source, family, path, raw, **metadata):
        split = self.split(family)
        if EXCLUDED.intersection(PurePosixPath(path.lower()).parts) or GENERATED.search(raw[:1024]):
            self.reject(source, "generated_or_vendored")
        elif not raw.strip() or b"\0" in raw:
            self.reject(source, "blank_or_binary")
        elif SECRET.search(raw):
            self.reject(source, "possible_secret")
        elif self.duplicate(raw):
            self.reject(source, "duplicate")
        else:
            self.sizes[source, split] += len(raw)
            info = dict(version=VERSION, source=source, family=family, path=path, split=split,
                        sha256=sha(raw), bytes=len(raw), permitted_use="local-training", **metadata)
            self.docs[split, source].append((info, raw))
