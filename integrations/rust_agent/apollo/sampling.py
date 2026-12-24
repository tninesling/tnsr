"""Reproducible full-coverage and weighted continuation schedules."""
from collections import Counter, defaultdict
import heapq
from random import Random

from ..contracts import require
from ..day.dataset import BATCH

SEED = 18732
FOCUS = ("compiler", "parser")
SPECIALISTS = ("github.com/rust-lang/rust", "github.com/servo/servo")
PROFILES = ("broad", "focus")
FOCUS_ROWS = 36_000


def multiplier(bucket, family):
    if bucket != "deps" or family in SPECIALISTS:
        return 4
    if family.startswith("github.com/oxidecomputer/"):
        return 2
    return 1


def weighted(spans, indices, budget, seed, epoch):
    """Apportion fixed quotas, then rotate through stable, shuffled family decks."""
    require(0 <= budget <= len(indices), "impossible sampling budget")
    if not budget:
        return []
    if budget == len(indices):
        return list(indices)
    groups = defaultdict(list)
    for i in indices:
        t = spans[i]
        groups[t["bucket"], t["family"]].append(i)
    rng = Random(seed)
    # Give each family a slot when possible. Allocate the rest by the next
    # normalized position, retiring a queue only when its source is exhausted.
    floor = int(budget >= len(groups))
    counts, queue = {}, []
    for key, deck in sorted(groups.items()):
        rng.shuffle(deck)
        counts[key] = floor
        if len(deck) > floor:
            weight = multiplier(*key) * len(deck)**0.75
            heapq.heappush(queue, ((floor + rng.random()) / weight, key, weight))
    for _ in range(budget - floor * len(groups)):
        score, key, weight = heapq.heappop(queue)
        counts[key] += 1
        if counts[key] < len(groups[key]):
            heapq.heappush(queue, (score + 1 / weight, key, weight))
    return [groups[key][j % len(groups[key])] for key, count in counts.items()
            for j in range(epoch * count, (epoch + 1) * count)]


def plan(spans, seed=SEED, *, profile="broad", epoch=0, focus_rows=FOCUS_ROWS):
    """Every span appears once causally in broad. Focus replays a weighted subset."""
    require(profile in PROFILES and type(epoch) is int and epoch >= 0, "invalid sampling profile or epoch")
    require(type(focus_rows) is int and focus_rows >= 120, "invalid focus budget")
    priority, rest = [], []
    for i, t in enumerate(spans):
        (priority if t["bucket"] in FOCUS else rest).append(i)
    require(priority and rest and len(spans) >= 120, "insufficient Rust spans")
    if profile == "focus":
        # The focus budget must accommodate the protected sources and every
        # family, so a fixed quota of zero cannot strand a deck across epochs.
        require(focus_rows >= len(priority) + len({(spans[i]["bucket"], spans[i]["family"]) for i in rest}),
                "increase focus rows to include every family")
        rest = weighted(spans, rest, min(len(rest), focus_rows-len(priority)), seed, epoch)
    selected = priority + rest
    # Round total rows to a full update, never truncate a causal source.
    total = round(len(selected) * 5 / (3 * BATCH)) * BATCH
    gaps = total // 4
    rng = Random(f"{seed}:{profile}:{epoch}")
    extra = []
    for _ in range(5):
        rng.shuffle(priority)
        extra.extend(priority[:gaps-len(extra)])
        if len(extra) == gaps:
            break
    # Use independent randomness for gap allocation and causal selection.
    extra.extend(weighted(spans, rest, gaps-len(extra), seed+1, epoch))
    rows = [("causal", i, 0, 0) for i in selected]
    for i, n in Counter(extra).items():
        rows.extend(("infill", i, j, n) for j in range(n))
    english, school = round(total * .08), round(total * .05)
    papers = total - len(rows) - english - school
    for domain, n in (("english", english), ("school", school), ("papers", papers)):
        rows.extend((domain, i, 0, 0) for i in range(n))
    require(len(rows) == total, "incomplete plan")
    rng.shuffle(rows)
    return rows
