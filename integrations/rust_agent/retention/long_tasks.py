"""Verified Rust body completions for a 512-token second-stage curriculum.

Run python3 -m integrations.rust_agent.retention.long_tasks --prior data/rust-day
--out data/long-tasks from a Linux checkout with Bubblewrap and Rust. The prior
directory supplies the tokenizer and earlier task banks for overlap checks.
Generated JSONL works with night.build.read_tasks and night.build.source.
Train on train.jsonl only. Dev reserves parameter pairs across all families.
Test reserves four entire algorithms as well as their parameter pairs. Never
mix checks, names of splits or oracles into prompts.

Each task completes a const function. Answers include an invariant or edge-case
comment. Controls cover slices, byte streams, optional elements and fixed arrays.
These synthetic variants share templates. Counts measure parameter combinations,
not independent real projects. Finite cases exercise boundaries but cannot
prove correctness or predict performance on owned collections or library APIs.
"""

import argparse
from dataclasses import dataclass
from itertools import accumulate, groupby, product
import json
from pathlib import Path
from random import Random
import re
from string import Template
from textwrap import dedent, indent
from typing import Callable

from ..contracts import Tokenizer, VERSION, digest, require
from ..evaluation.harness import render
from ..night.build import verify

SEQUENCE = 512
BUDGET = 320
PRIOR = ("train", "dev", "test", "extra", "wide", "transfer", "challenge",
         "fresh", "siblings", "tree_dev")
SLICE = "&[i32]"
OPTIONS = "&[Option<i32>]"
BYTES = "&[u8]"
ARRAY = "[i32; 8]"


@dataclass(frozen=True)
class Algorithm:
    name: str
    arg: str
    result: str
    instructions: tuple[str, str]
    body: str
    oracle: Callable


def lengths(bits):
    return [sum(1 for _ in group) for matched, group in groupby(bits) if matched]


def balanced(seq, start, end):
    depths = list(accumulate((v == start) - (v == end) for v in seq))
    return not depths or (min(depths) >= 0 and depths[-1] == 0)


def last_reading(seq, fallback, age):
    return next((v for v in reversed(seq[-age-1:]) if v is not None), fallback)


def cooldown(seq, threshold, skip):
    events = [i for i, value in enumerate(seq) if value >= threshold]
    accepted = 0
    while events:
        accepted += 1
        events = [i for i in events if i > events[0] + skip]
    return accepted


def marker_text(seq, start, end):
    return "".join("L" if v == start else "R" if v == end else "." for v in seq)


def algorithms(a, b):
    """Use host reference algorithms independent of the Rust answer strings."""
    h = a + b
    yield Algorithm("longest_band", SLICE, "usize", (
        "Return the longest contiguous run of values in [$lo, $hi]. Count both endpoints.",
        "How many consecutive readings stay between $lo and $hi inclusive at best?"),
        """
        // A reading outside the band breaks only the current streak.
        let mut best = 0;
        let mut streak = 0;
        let mut i = 0;
        while i < $xs.len() {
            if $xs[i] >= $lo && $xs[i] <= $hi {
                streak += 1;
                if streak > best {
                    best = streak;
                }
            } else {
                streak = 0;
            }
            i += 1;
        }
        best
        """, lambda s: max(lengths(a <= x <= h for x in s), default=0))

    yield Algorithm("count_alarms", SLICE, "usize", (
        "Count alarm activations. Start armed, trigger at or above $hi and rearm at or below $lo.",
        "A sensor starts ready. Count readings >= $hi that fire it. After firing, wait for a value <= $lo before firing again."),
        """
        let mut armed = true;
        let mut count = 0;
        let mut i = 0;
        while i < $xs.len() {
            // Readings between thresholds preserve the previous state.
            if $xs[i] <= $lo {
                armed = true;
            } else if armed && $xs[i] >= $hi {
                count += 1;
                armed = false;
            }
            i += 1;
        }
        count
        """, lambda s: len(lengths(x >= h for x in s if x <= a or x >= h)))

    yield Algorithm("first_window", SLICE, "usize", (
        "Find the first zero-based start of $size consecutive readings averaging at least $lo. Return the slice length if absent.",
        "Locate the earliest window of length $size with mean >= $lo. Give its start index or the input length if none qualifies."),
        """
        // Compare sums to avoid rounding the mean of a negative window.
        let mut total = 0_i64;
        let mut i = 0;
        while i < $xs.len() {
            total += $xs[i] as i64;
            if i >= $size {
                total -= $xs[i - $size] as i64;
            }
            i += 1;
            if i >= $size && total >= $lo * $size {
                return i - $size;
            }
        }
        $xs.len()
        """, lambda s: next((i for i in range(len(s)-b+1) if sum(s[i:i+b]) >= a*b), len(s)))

    yield Algorithm("closest_index", SLICE, "usize", (
        "Find the index closest in value to $lo within distance $size inclusive. Prefer the first tie and return the length on failure.",
        "Which element is nearest to $lo? Return its earliest index, or the slice length if every distance exceeds $size."),
        """
        // An unsigned difference handles both signed extremes.
        let mut distance = $size + 1;
        let mut index = $xs.len();
        let mut i = 0;
        while i < $xs.len() {
            let gap = $xs[i].abs_diff($lo);
            if gap < distance {
                distance = gap;
                index = i;
            }
            i += 1;
        }
        index
        """, lambda s: min(((abs(x-a), i) for i, x in enumerate(s) if abs(x-a) <= b),
                          default=(0, len(s)))[1])

    yield Algorithm("distinct_buckets", SLICE, "usize", (
        "For values >= $lo, count distinct Euclidean remainders modulo $size.",
        "Discard values below $lo. How many different nonnegative residues modulo $size remain?"),
        """
        let mut seen = [false; $size];
        let mut count = 0;
        let mut i = 0;
        while i < $xs.len() {
            if $xs[i] >= $lo {
                // Euclidean remainder keeps every bucket index nonnegative.
                let slot = $xs[i].rem_euclid($size) as usize;
                if !seen[slot] {
                    seen[slot] = true;
                    count += 1;
                }
            }
            i += 1;
        }
        count
        """, lambda s: len({x % b for x in s if x >= a}))

    yield Algorithm("exact_runs", SLICE, "usize", (
        "Count maximal contiguous runs of exactly $size elements strictly above $lo.",
        "Readings > $lo form streaks. How many streaks last exactly $size readings? Ignore longer streaks."),
        """
        let mut count = 0;
        let mut run = 0_usize;
        let mut i = 0;
        while i < $xs.len() {
            if $xs[i] > $lo {
                run += 1;
            } else {
                if run == $size {
                    count += 1;
                }
                run = 0;
            }
            i += 1;
        }
        // The last run may have no following separator.
        if run == $size { count + 1 } else { count }
        """, lambda s: lengths(x > a for x in s).count(b))

    yield Algorithm("latest_valid", OPTIONS, "i32", (
        "Return the latest present reading unless it is followed by more than $size missing entries. Use $lo if absent or stale.",
        "Look back through the last $look entries. Give the most recent Some value or $lo if none was recorded."),
        """
        // Stop once any older sample would already have expired.
        let mut end = $xs.len();
        while end > 0 && $xs.len() - end <= $size {
            end -= 1;
            if let Some(value) = $xs[end] {
                return value;
            }
        }
        $lo
        """, lambda s: last_reading(s, a, b))

    yield Algorithm("count_jumps", OPTIONS, "usize", (
        "Count adjacent present pairs where the first is >= $lo and the second exceeds it by at least $size. Missing entries break adjacency.",
        "How many steps rise by $size or more from a starting value of at least $lo? Skip any step touching None."),
        """
        let mut jumps = 0;
        let mut i = 1;
        while i < $xs.len() {
            if let (Some(left), Some(right)) = ($xs[i - 1], $xs[i]) {
                // Widen before subtracting so an extreme jump still fits.
                if left >= $lo && right as i64 - left as i64 >= $size {
                    jumps += 1;
                }
            }
            i += 1;
        }
        jumps
        """, lambda s: sum(x is not None and y is not None and x >= a and y >= x+b
                          for x, y in zip(s, s[1:])))

    yield Algorithm("first_valid_run", OPTIONS, "usize", (
        "Find the starting index of the first $size consecutive Some values at least $lo. Return the input length if there is no such run.",
        "When do $size uninterrupted valid readings first start? Valid means present and >= $lo. Use the length as the missing index."),
        """
        let mut streak = 0;
        let mut i = 0;
        while i < $xs.len() {
            // Missing samples interrupt the run just like low readings.
            match $xs[i] {
                Some(value) if value >= $lo => streak += 1,
                _ => streak = 0,
            }
            i += 1;
            if streak == $size {
                return i - $size;
            }
        }
        $xs.len()
        """, lambda s: next((i for i in range(len(s)-b+1)
                            if all(x is not None and x >= a for x in s[i:i+b])), len(s)))

    yield Algorithm("peak_value", OPTIONS, "i32", (
        "Find the greatest present value in the closed interval [$lo, $hi]. Return i32::MIN if none qualifies.",
        "Ignore missing values and values outside $lo through $hi inclusive. Give the maximum remaining value or i32::MIN."),
        """
        // The sentinel is below the entire accepted range.
        let mut peak = i32::MIN;
        let mut i = 0;
        while i < $xs.len() {
            if let Some(value) = $xs[i] {
                if value >= $lo && value <= $hi && value > peak {
                    peak = value;
                }
            }
            i += 1;
        }
        peak
        """, lambda s: max((x for x in s if x is not None and a <= x <= h), default=-2**31))

    yield Algorithm("balanced_bytes", BYTES, "bool", (
        "Treat byte $lo as an opening bracket and $hi as its closing bracket. Ignoring all other bytes, are the brackets balanced?",
        "Check nesting of $lo and $hi bytes. Every $hi must close a previous $lo and no $lo may remain open. Skip other values."),
        """
        let mut depth = 0_usize;
        let mut i = 0;
        while i < $xs.len() {
            match $xs[i] {
                $lo => depth += 1,
                // A later opening byte cannot repair a premature close.
                $hi if depth == 0 => return false,
                $hi => depth -= 1,
                _ => {}
            }
            i += 1;
        }
        depth == 0
        """, lambda s: balanced(s, a, h))

    yield Algorithm("payload_bytes", BYTES, "usize", (
        "Count ordinary bytes while inside a packet. Start outside. Byte $lo enters a packet and $hi leaves it. Never count markers, even repeated ones.",
        "How many non-marker bytes follow a $lo byte without an intervening $hi? Count through an unfinished final packet too."),
        """
        let mut active = false;
        let mut count = 0;
        let mut i = 0;
        while i < $xs.len() {
            // Repeated headers keep the packet open without nesting.
            match $xs[i] {
                $lo => active = true,
                $hi => active = false,
                _ if active => count += 1,
                _ => {}
            }
            i += 1;
        }
        count
        """, lambda s: sum(m.count(".") for m in re.findall("L[.]*", marker_text(s, a, h))))

    yield Algorithm("cooldown_count", BYTES, "usize", (
        "Count accepted bytes. Accept any byte >= $lo when ready, then ignore the next $size bytes. Start ready.",
        "Trigger on bytes at least $lo. After each trigger skip exactly $size subsequent positions, even if eligible. How many triggers occur?"),
        """
        let mut count = 0;
        let mut blocked = 0;
        let mut i = 0;
        while i < $xs.len() {
            // A skipped trigger must not extend the cooldown.
            if blocked > 0 {
                blocked -= 1;
            } else if $xs[i] >= $lo {
                count += 1;
                blocked = $size;
            }
            i += 1;
        }
        count
        """, lambda s: cooldown(s, a, b))

    yield Algorithm("weighted_total", ARRAY, "i64", (
        "Clamp each element to [$lo, $hi] inclusive. Return the sum of clamped values weighted by their one-based positions.",
        "Compute a weighted total with weights 1 through 8. First replace values below $lo by $lo and values above $hi by $hi."),
        """
        let mut total = 0_i64;
        let mut i = 0;
        while i < $xs.len() {
            let x = $xs[i];
            // Clip each contribution before applying its position weight.
            let clipped = if x < $lo {
                $lo
            } else if x > $hi {
                $hi
            } else {
                x
            };
            total += (i as i64 + 1) * clipped as i64;
            i += 1;
        }
        total
        """, lambda s: sum(i*min(h, max(a, x)) for i, x in enumerate(s, 1)))

    yield Algorithm("peak_count", ARRAY, "usize", (
        "Count circular peaks at least $lo that exceed each neighbor by at least $size. The first and last entries are neighbors.",
        "On this ring, how many entries are >= $lo and at least $size higher than both immediate neighbors?"),
        """
        let mut peaks = 0;
        let mut i = 0;
        while i < 8 {
            // Modular indices connect the ends of the ring.
            let left = $xs[(i + 7) % 8] as i64;
            let right = $xs[(i + 1) % 8] as i64;
            let x = $xs[i] as i64;
            if x >= $lo && x >= left + $size && x >= right + $size {
                peaks += 1;
            }
            i += 1;
        }
        peaks
        """, lambda s: sum(x >= max(a, max(s[i-1], s[(i+1) % 8])+b)
                          for i, x in enumerate(s)))

    yield Algorithm("pair_count", ARRAY, "usize", (
        "Count distinct index pairs i < j whose values sum to a number in [$lo, $hi] inclusive.",
        "How many unordered pairs of different positions have a sum of at least $lo and at most $hi? Count duplicate values by position."),
        """
        let mut pairs = 0;
        let mut i = 0;
        while i < $xs.len() {
            // Starting after i counts each index pair exactly once.
            let mut j = i + 1;
            while j < $xs.len() {
                let sum = $xs[i] as i64 + $xs[j] as i64;
                if sum >= $lo && sum <= $hi {
                    pairs += 1;
                }
                j += 1;
            }
            i += 1;
        }
        pairs
        """, lambda s: sum(a <= x+y <= h for i, x in enumerate(s) for y in s[:i]))


def held_out(a, b):
    """Reserve these algorithms and their task wording entirely for test."""
    h = a + b
    yield Algorithm("mirror_errors", SLICE, "usize", (
        "Compare mirrored pairs once. Count pairs differing by more than $size where both values are at least $lo.",
        "Pair the ends and work inward. How many pairs have a minimum >= $lo and an absolute gap > $size? Ignore any center element."),
        """
        let mut left = 0;
        let mut right = $xs.len();
        let mut errors = 0;
        // The right bound stays exclusive until we select its element.
        while right - left >= 2 {
            right -= 1;
            let x = $xs[left];
            let y = $xs[right];
            if x >= $lo && y >= $lo && x.abs_diff(y) > $size {
                errors += 1;
            }
            left += 1;
        }
        errors
        """, lambda s: sum(min(x, y) >= a and abs(x-y) > b
                          for x, y in zip(s[:len(s)//2], reversed(s))))

    yield Algorithm("escaped_delimiters", BYTES, "usize", (
        "Count unescaped $hi bytes. Each unescaped $lo escapes just the next byte, including another $lo.",
        "How many $hi delimiters survive when $lo and the byte immediately after it are skipped as a pair from left to right?"),
        """
        let mut i = 0;
        let mut count = 0;
        while i < $xs.len() {
            if $xs[i] == $lo {
                // Consume an escape and its literal byte together.
                i += 2;
            } else {
                if $xs[i] == $hi {
                    count += 1;
                }
                i += 1;
            }
        }
        count
        """, lambda s: re.sub("L.", "", marker_text(s, a, h)).count("R"))

    yield Algorithm("middle_band", OPTIONS, "i32", (
        "Find the midpoint of the smallest and largest present values within [$lo, $hi]. Round down. Return $lo if no values qualify.",
        "Ignore None and samples outside the inclusive range $lo to $hi. Return the floor of the average of the two extremes, defaulting to $lo."),
        """
        let mut low = $hi;
        let mut high = $lo;
        let mut i = 0;
        while i < $xs.len() {
            if let Some(x) = $xs[i] {
                if x >= $lo && x <= $hi {
                    if x < low { low = x; }
                    if x > high { high = x; }
                }
            }
            i += 1;
        }
        // Halve a nonnegative difference to round toward the lower value.
        if low > high { $lo } else { low + (high - low) / 2 }
        """, lambda s: midpoint([x for x in s if x is not None and a <= x <= h], a))

    yield Algorithm("pivot_index", ARRAY, "usize", (
        "Find the first index whose value lies in [$lo, $hi] and whose strict left and right sums are equal. Return 8 on failure.",
        "Which position balances the sum before it against the sum after it? Consider only values $lo through $hi inclusive. Give the first zero-based index or 8."),
        """
        let mut right = 0_i64;
        let mut i = 0;
        while i < 8 {
            right += $xs[i] as i64;
            i += 1;
        }
        let mut left = 0_i64;
        i = 0;
        while i < 8 {
            // Exclude the pivot from both side sums during the comparison.
            let x = $xs[i];
            right -= x as i64;
            if x >= $lo && x <= $hi && left == right {
                return i;
            }
            left += x as i64;
            i += 1;
        }
        8
        """, lambda s: next((i for i, x in enumerate(s)
                            if a <= x <= h and sum(s[:i]) == sum(s[i+1:])), 8))


def midpoint(values, fallback):
    return (min(values) + max(values)) // 2 if values else fallback


def cases(arg, a, b, rng):
    h = a + b
    low, high = (0, 255) if arg == BYTES else (-2**31, 2**31-1)
    edge = [low, a-1, a, a+1, h-1, h, h+1, high]
    if arg == ARRAY:
        yield from [edge, edge[::-1], [a]*8, [h]*8, [0]*8, [high, low]*4,
                    [a]+[0]*7, [0]*7+[h], [low, high, 1, a, 0, 0, 0, 0],
                    [h, a, a, a, a, h, a, a], [a, 0]*4]
        for _ in range(5):
            yield rng.choices(edge + [0], k=8)
        return
    yield from [[], [a], [h], edge, edge[::-1], [h, a, h, a], [a, a, h, h],
                [a, h, a+1, a, a+1, h, a], [a-1, a+1, a, high], [a-1, a+1],
                [h]*b, [h]*(b+1), [a-1]+[h]*b+[a, high], [high, low, a, h],
                [low, high]*3, [a, high, a, h, a, h, h, high, h, a]]
    if arg == OPTIONS:
        yield from [[None], [None, None], [a, None, h, high], [h]+[None]*b,
                    [h]+[None]*(b+1), [None]+[a]*b, [a]*b+[None]+[h]*b]
        edge += [None]
    for _ in range(3):
        yield rng.choices(edge, k=2*b+3)


def literal(arg, values):
    if arg == OPTIONS:
        values = ["None" if x is None else f"Some({x})" for x in values]
    return ("" if arg == ARRAY else "&") + "[" + ", ".join(map(str, values)) + "]"


def task(spec, split, a, b, rng):
    variables = dict(xs=rng.choice(("values", "data", "items", "input", "samples")),
                     lo=a, hi=a+b, size=b, look=b+1)
    body = Template(dedent(spec.body).strip()).substitute(variables)
    prompt = Template(rng.choice(spec.instructions)).substitute(variables)
    prompt += rng.choice((" Fill in the Rust function body.", " Return only the missing body.",
                          " Write the body with a short comment.", " Use a loop.", ""))
    checks = {literal(spec.arg, seq): str(spec.oracle(seq)).lower()
              for seq in cases(spec.arg, a, b, rng)}
    require(len(set(checks.values())) >= 2, f"weak checks for {spec.name} {a} {b}")
    prefix = f"pub const fn {spec.name}({variables['xs']}: {spec.arg}) -> {spec.result} {{\n"
    return dict(version=VERSION, id=f"long-{split}-{spec.name}-{a}-{b}", split=split,
                kind="long", family=spec.name, name=spec.name, pair=[a, b], prompt=prompt,
                prefix=prefix, suffix="\n}", answer=indent(body, "    "),
                max_new_tokens=BUDGET, checks=list(checks.items()))


def make_splits():
    rng = Random(71932)
    pairs = list(product(range(-9, 10), range(2, 11)))
    rng.shuffle(pairs)
    out = {}
    for split, factory, choices in [("train", algorithms, pairs[:128]),
                                    ("dev", algorithms, pairs[128:136]),
                                    ("test", held_out, pairs[136:168])]:
        rows = []
        for a, b in choices:
            # Place marker byte tasks in printable ASCII with room for both neighbors.
            for signed, unsigned in zip(factory(a, b), factory(a+65, b), strict=True):
                if signed.arg == BYTES:
                    rows.append(task(unsigned, split, a+65, b, rng))
                else:
                    rows.append(task(signed, split, a, b, rng))
        rng.shuffle(rows)
        out[split] = rows
    return out


def key(answer):
    """Ignore whitespace and explanatory line comments when checking for repeats."""
    return "".join(re.sub(r"//[^\n]*", "", answer).split())


def check_overlap(prior, splits):
    answers = {key(row["answer"]) for rows in splits.values() for row in rows}
    require(len(answers) == sum(map(len, splits.values())), "duplicate Rust answers")
    fingerprints = {}
    for name in PRIOR:
        path = prior / f"{name}.jsonl"
        with path.open("rb") as stream:
            for line in stream:
                require(key(json.loads(line)["answer"]) not in answers,
                        f"duplicate of earlier {name} task")
        fingerprints[name] = digest(path)
    return fingerprints


def lengths_report(codec, rows):
    prompts = [len(render(row, codec)["prompt_ids"]) for row in rows]
    answers = [len(codec.encode(row["answer"].encode())) for row in rows]
    require(max(prompts) + BUDGET <= SEQUENCE and max(answers) < BUDGET,
            f"task over budget with prompt {max(prompts)} or answer {max(answers)}")
    return dict(max_prompt=max(prompts), max_answer=max(answers), min_answer=min(answers),
                valid_tokens=sum(answers)+len(answers), checks=sum(len(t["checks"]) for t in rows))


def prepare(prior, out):
    write_bank(prior, out, make_splits())


def write_bank(prior, out, splits):
    tokenizer = prior / "tokenizer.json"
    codec = Tokenizer.load(tokenizer)
    manifest = dict(version=VERSION, sequence=SEQUENCE, tokenizer_sha256=digest(tokenizer),
                    prior_sha256=check_overlap(prior, splits))
    require(not out.exists(), "choose a new output directory")
    for split, rows in splits.items():
        report = lengths_report(codec, rows)
        print(f"Checking {len(rows)} {split} Rust bodies", report, flush=True)
        # Keep each metadata stream comfortably below the 1 MiB sandbox cap.
        for offset in range(0, len(rows), 32):
            verify(rows[offset:offset+32])
        manifest[split] = dict(tasks=len(rows), **report)
    out.mkdir(parents=True)
    for split, rows in splits.items():
        path = out / f"{split}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=stream)
        manifest[split]["sha256"] = digest(path)
    (out / "verified.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/long-tasks"))
    args = parser.parse_args()
    prepare(args.prior, args.out)
