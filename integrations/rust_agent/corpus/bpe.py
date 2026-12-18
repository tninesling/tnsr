"""Exact byte BPE with a linked sequence and incremental pair counts."""

import heapq
from collections import defaultdict
from itertools import pairwise

from ..contracts import MAX_VOCAB, MERGE_BASE, Tokenizer, require


def fit(samples, vocab_size):
    require(MERGE_BASE <= vocab_size <= MAX_VOCAB, "invalid BPE vocabulary size")
    ids, prev, nxt = [], [], []
    positions = defaultdict(set)
    for sample in samples:
        if not sample:
            continue
        start = len(ids)
        ids.extend(sample)
        end = len(ids)
        prev.extend(range(start - 1, end - 1))
        nxt.extend(range(start + 1, end + 1))
        prev[start] = nxt[-1] = -1
        for i, pair in enumerate(pairwise(sample), start):
            positions[pair].add(i)
    require(ids, "empty tokenizer sample")

    lengths = {i: 1 for i in range(256)}
    queue = [(-len(pos), pair) for pair, pos in positions.items()]
    heapq.heapify(queue)
    merges = []

    def update(i, add):
        if i == -1 or nxt[i] == -1:
            return
        pair = ids[i], ids[nxt[i]]
        touched.add(pair)
        if add:
            positions[pair].add(i)
        else:
            positions[pair].remove(i)

    while queue and len(merges) < vocab_size - MERGE_BASE:
        neg_count, pair = heapq.heappop(queue)
        if -neg_count < 2:
            break
        if -neg_count != len(positions.get(pair, ())):
            continue  # Superseded heap entry.
        size = lengths[pair[0]] + lengths[pair[1]]
        if size > 4096:
            continue
        token = MERGE_BASE + len(merges)
        lengths[token] = size
        merges.append(pair)
        touched = set()
        for i in sorted(positions[pair]):
            if i not in positions[pair]:
                continue  # Overlapping occurrences like aa in aaa.
            j = nxt[i]
            update(prev[i], False)
            update(i, False)
            update(j, False)
            ids[i] = token
            nxt[i] = nxt[j]
            if nxt[i] != -1:
                prev[nxt[i]] = i
            update(prev[i], True)
            update(i, True)
        for key in touched:
            count = len(positions[key])
            if not count:
                del positions[key]
            elif count >= 2:
                heapq.heappush(queue, (-count, key))
    return Tokenizer(merges)
