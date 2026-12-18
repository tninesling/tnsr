"""Fit a byte BPE on training documents only. Keep the v1 wire format."""
from itertools import islice
import json
import re

from tokenizers import Tokenizer as Native, models, trainers

from ..contracts import MAX_VOCAB, MERGE_BASE, SPECIAL, Tokenizer, require

# One private character per byte so the native encoder handles arbitrary bytes.
GLYPHS = [chr(0xE000 + i) for i in range(MERGE_BASE)]
MAP = {i: c for i, c in enumerate(GLYPHS[:256])}
WORD = re.compile(rb" ?[a-zA-Z]+|[0-9]| ?[^a-zA-Z0-9\s]+|\s+")


def glyphs(raw):
    return raw.decode("latin1").translate(MAP)


def words(documents):
    for raw in documents:
        yield [glyphs(chunk) for chunk in WORD.findall(raw)]


def fit(documents):
    native = Native(models.BPE(cache_capacity=0))
    opts = trainers.BpeTrainer(
        vocab_size=MAX_VOCAB-len(SPECIAL), initial_alphabet=GLYPHS[:256],
        show_progress=False, max_token_length=48,
    )
    native.train_from_iterator(words(documents), opts)
    ranks = {ch: i for i, ch in enumerate(GLYPHS)}
    pairs = []
    for left, right in json.loads(native.to_str())["model"]["merges"]:
        require(left+right not in ranks, "ambiguous BPE symbol")
        pairs.append([ranks[left], ranks[right]])
        ranks[left+right] = len(ranks)
    codec = Tokenizer(pairs)
    require(codec.vocab_size == MAX_VOCAB, "insufficient BPE sample")
    return codec


def encoder(codec):
    pieces = GLYPHS.copy()
    pairs = []
    for left, right in codec.merges:
        pairs.append((pieces[left], pieces[right]))
        pieces.append(pieces[left] + pieces[right])
    vocab = {piece:i for i, piece in enumerate(pieces)}
    return Native(models.BPE(vocab=vocab, merges=pairs, cache_capacity=0))


def encoded(native, documents, batch_size=64):
    it = iter(documents)
    while batch := list(islice(it, batch_size)):
        tokens = native.encode_batch([glyphs(raw) for _, raw in batch], add_special_tokens=False)
        for (info, _), result in zip(batch, tokens, strict=True):
            yield info, result.ids
