"""Deterministic source interleaving, completion objectives and packing."""

from collections import Counter
from fractions import Fraction
from random import Random

from ..contracts import SPECIAL, VERSION, require


def mix(streams, weights):
    """Weighted fair scheduling, without replacement. Streams yield (cost, item)."""
    consumed = Counter()
    active = dict(streams)
    while active:
        source = min(active, key=lambda s: (Fraction(consumed[s], weights[s]), s))
        try:
            cost, item = next(active[source])
        except StopIteration:
            del active[source]
            continue
        consumed[source] += cost
        yield item


def sample(docs, weights, budget):
    streams = {source: ((len(raw), (info, raw)) for info, raw in values)
               for (split, source), values in docs.items() if split == "train"}
    for info, raw in mix(streams, weights):
        part = raw[:budget]
        info["fit_bytes"] = len(part)
        yield part
        budget -= len(part)
        if not budget:
            break


def segments(docs, codec, sequence, fim_percent, seed):
    for info, raw in docs:
        ids = codec.encode(raw)
        require(codec.decode(ids) == raw, "tokenizer round trip failed")
        info["tokens"] = len(ids)
        rng = Random(f"{seed}/{info['sha256']}")
        i = 0
        while i < len(ids):
            fim = (info["source"] in ("router", "crates") and sequence >= 7
                   and len(ids) - i >= 3 and rng.randrange(100) < fim_percent)
            chunk = ids[i:i + sequence - (4 if fim else 1)]
            if fim:
                a, b = sorted(rng.sample(range(1, len(chunk)), 2))
                prompt = [SPECIAL["fim_prefix"], *chunk[:a], SPECIAL["fim_suffix"],
                          *chunk[b:], SPECIAL["fim_middle"]]
                answer = chunk[a:b]
            else:
                prompt, answer = [], chunk
            tokens = [SPECIAL["bos"], *prompt, *answer, SPECIAL["eos"]]
            mask = [0] * len(prompt) + [1] * (len(answer) + 1)
            yield len(chunk), (tokens, mask, info["sha256"], i)
            i += len(chunk)


def pack(stream, split, sequence):
    tokens, mask, starts, spans = [], [], [], []
    number = 0

    def row():
        pad = sequence + 1 - len(tokens)
        return dict(version=VERSION, id=f"{split}-{number}", starts=starts, spans=spans,
                    tokens=tokens + [SPECIAL["pad"]] * pad, loss_mask=mask + [0] * pad)

    for ids, loss, doc, offset in stream:
        if len(tokens) + len(ids) > sequence + 1:
            yield row()
            number += 1
            tokens, mask, starts, spans = [], [], [], []
        if tokens:
            mask.append(0)
        starts.append(len(tokens))
        spans.append(dict(sha256=doc, token_offset=offset))
        tokens.extend(ids)
        mask.extend(loss)
    if tokens:
        yield row()


def balanced_batches(rows, size, seed):
    """Reorder a pilot in memory, leaving any incomplete batch at the end."""
    require(size >= 2, "balanced batches require at least two rows")
    rng = Random(seed)
    indexed = list(rows)
    rng.shuffle(indexed)
    complete = len(indexed) // size * size
    ordered = sorted(indexed[:complete], key=lambda row: sum(row["loss_mask"]))
    # Each batch receives one row from each quantile in alternating directions.
    count = complete // size
    if count:
        bands = [ordered[i:i+count] for i in range(0, complete, count)]
        for band in bands[1::2]:
            band.reverse()
        batches = list(zip(*bands))
        rng.shuffle(batches)
        for batch in batches:
            yield from batch
    yield from indexed[complete:]
