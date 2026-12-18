"""Version 1 interchange for the Rust coding agent. Python 3.11+, standard library."""
import hashlib
import heapq
import json
from pathlib import Path

VERSION = 1
MAX_VOCAB = 16_384
SPECIAL = {name: i for i, name in enumerate((
    "pad", "bos", "eos", "repo", "file", "fim_prefix", "fim_suffix",
    "fim_middle", "user", "assistant", "tool_call", "tool_result",
), 256)}
MERGE_BASE = 256 + len(SPECIAL)
ROUTER_SPLIT = Path(__file__).with_name("router-split.json")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Tokenizer:
    """Merge the lowest-ranked adjacent pair, breaking ties left to right."""

    def __init__(self, merges):
        require(isinstance(merges, list) and len(merges) <= MAX_VOCAB - MERGE_BASE,
                "invalid merge count")
        self.merges = []
        self.rank = {}
        self.pieces = {i: bytes([i]) for i in range(256)}
        for token, pair in enumerate(merges, MERGE_BASE):
            require(isinstance(pair, (tuple, list)) and len(pair) == 2 and
                    all(type(i) is int and i in self.pieces for i in pair) and
                    tuple(pair) not in self.rank, f"invalid merge for ID {token}")
            left, right = pair
            piece = self.pieces[left] + self.pieces[right]
            require(len(piece) <= 4096, "oversized BPE token")
            self.rank[left, right] = token
            self.pieces[token] = piece
            self.merges.append(list(pair))
        self.vocab_size = MERGE_BASE + len(merges)

    def save(self, path):
        obj = dict(version=VERSION, special=SPECIAL, merges=self.merges,
                   vocab_size=self.vocab_size)
        Path(path).write_text(json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n",
                              encoding="utf-8")

    @classmethod
    def load(cls, path):
        obj = json.loads(Path(path).read_bytes())
        require(obj.get("version") == VERSION and obj.get("special") == SPECIAL,
                "incompatible tokenizer")
        result = cls(obj["merges"])
        require(result.vocab_size == obj.get("vocab_size"), "incorrect vocabulary size")
        return result

    def encode(self, data: bytes) -> list[int]:
        require(isinstance(data, bytes), "encode expects bytes")
        if not self.merges or len(data) < 2:
            return list(data)
        ids = list(data)
        n = len(ids)
        prev = list(range(-1, n-1))
        nxt = list(range(1, n+1))
        queue = []

        def offer(i):
            if i >= 0 and nxt[i] < n:
                rank = self.rank.get((ids[i], ids[nxt[i]]))
                if rank is not None:
                    heapq.heappush(queue, (rank, i, nxt[i]))

        for i in range(n-1):
            offer(i)
        while queue:
            rank, i, j = heapq.heappop(queue)
            if nxt[i] != j or self.rank.get((ids[i], ids[j])) != rank:
                continue
            ids[i], ids[j] = rank, -1
            nxt[i], nxt[j] = nxt[j], n
            if nxt[i] < n:
                prev[nxt[i]] = i
            offer(prev[i])
            offer(i)
        return [t for t in ids if t != -1]

    def decode(self, ids) -> bytes:
        parts = []
        for token in ids:
            require(type(token) is int and token in self.pieces, "invalid or control token")
            parts.append(self.pieces[token])
        return b"".join(parts)


def validate_row(row, sequence, vocab_size):
    """Return the supervised token count. A boundary masks prediction of BOS."""
    require(type(sequence) is int and sequence >= 2 and MERGE_BASE <= vocab_size <= MAX_VOCAB,
            "invalid dimensions")
    ids, mask, starts = row["tokens"], row["loss_mask"], row["starts"]
    require(row.get("version") == VERSION and isinstance(row.get("id"), str) and row["id"],
            "invalid record identity")
    require(isinstance(ids, list) and len(ids) == sequence+1 and
            all(type(i) is int and 0 <= i < vocab_size for i in ids), "invalid tokens")
    require(isinstance(mask, list) and len(mask) == sequence and
            all(type(x) is int and x in (0, 1) for x in mask) and sum(mask), "invalid loss mask")
    require(isinstance(starts, list) and all(type(i) is int for i in starts)
            and starts == [i for i, x in enumerate(ids) if x == SPECIAL["bos"]]
            and starts and starts[0] == 0, "invalid starts")
    end = ids.index(SPECIAL["pad"]) if SPECIAL["pad"] in ids else len(ids)
    require(all(x == SPECIAL["pad"] for x in ids[end:]), "padding must be trailing")
    require([i+1 for i, x in enumerate(ids) if x == SPECIAL["eos"]] == starts[1:] + [end],
            "invalid document endings")
    for start, stop in zip(starts, starts[1:] + [end]):
        require(any(mask[start:stop-1]), "empty supervised segment")
    for target, weight in zip(ids[1:], mask):
        require(not weight or target not in (SPECIAL["pad"], SPECIAL["bos"]),
                "supervision crosses a boundary")
    return sum(mask)
