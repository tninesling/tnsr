"""Rust training references paired with independently computed small-input results."""

from itertools import combinations, groupby
from random import Random

# The variables $p and $d range over 1..125 and 2..9 respectively.
# Inputs use 0..500 and at most 32 elements, so ordinary i32 arithmetic suffices.
SPECS = {
    "lower_bound": (
        "Use binary search in ascending a. Each value below $p costs $d. Return their total cost.",
        """let mut lo = 0usize;
let mut hi = a.len();
while lo < hi {
    let mid = lo + (hi - lo) / 2;
    if a[mid] < $p { lo = mid + 1; } else { hi = mid; }
}
lo as i32 * $d""",
        lambda a,p,d: d * sum(x < p for x in a)),
    "rolling_sum": (
        "How many overlapping windows of exactly $d samples have sum at least $p? Use one pass.",
        """let mut i = 0usize;
let mut sum = 0;
let mut count = 0;
while i < a.len() {
    sum += a[i];
    if i >= $d { sum -= a[i - $d]; }
    if i + 1 >= $d && sum >= $p { count += 1; }
    i += 1;
}
count""",
        lambda a,p,d: sum(sum(a[i:i+d]) >= p for i in range(len(a)-d+1))),
    "longest_run": (
        "Find the longest consecutive run inside [$p, $h], including both ends. Return zero if absent.",
        """let mut i = 0usize;
let mut run = 0;
let mut best = 0;
while i < a.len() {
    if a[i] >= $p && a[i] <= $h {
        run += 1;
        if run > best { best = run; }
    } else { run = 0; }
    i += 1;
}
best""",
        lambda a,p,d: max((len(list(run)) for inside,run in groupby(a, lambda x:p<=x<=p+d)
                            if inside), default=0)),
    "local_inversions": (
        "Count pairs i < j at most $d indices apart where a[i] exceeds a[j] by more than $p.",
        """let mut i = 0usize;
let mut n = 0;
while i < a.len() {
    let mut j = i + 1;
    while j < a.len() && j <= i + $d {
        if a[i] > a[j] + $p { n += 1; }
        j += 1;
    }
    i += 1;
}
n""",
        lambda a,p,d: sum(j-i<=d and a[i]-a[j]>p for i,j in combinations(range(len(a)),2))),
    "heap_edges": (
        "Treat a as a $d-ary min heap in level order. Count children whose parent exceeds them by more than $p.",
        """let mut i = 1usize;
let mut bad = 0;
while i < a.len() {
    let parent = (i - 1) / $d;
    if a[parent] > a[i] + $p { bad += 1; }
    i += 1;
}
bad""",
        lambda a,p,d: sum(x-y>p for i,x in enumerate(a) for y in a[d*i+1:d*i+d+1])),
    "independent_sum": (
        "Choose nonadjacent jobs for maximum total profit. A job with value v earns $d * v minus $p. Choosing none is allowed.",
        """let mut i = 0usize;
let mut prev = 0;
let mut best = 0;
while i < a.len() {
    let take = prev + $d * a[i] - $p;
    prev = best;
    if take > best { best = take; }
    i += 1;
}
best""",
        lambda a,p,d: non_adjacent([d*x-p for x in a])),
    "subset_budget": (
        "Return the largest spend up to $p. Choose each item at most once. Item v costs v plus $d.",
        """let mut ok = [false; $n];
ok[0] = true;
let mut i = 0usize;
let mut best = 0;
while i < a.len() {
    let cost = a[i] as usize + $d;
    let mut j = $p;
    while j >= cost {
        if ok[j - cost] {
            ok[j] = true;
            if j > best { best = j; }
        }
        j -= 1;
    }
    i += 1;
}
best as i32""",
        lambda a,p,d: subset(a,p+d,d)),
    "bracket_prefix": (
        "Read $p as an opening token and $h as a closing token. Ignore others. Return peak nesting depth, or -1 if unbalanced.",
        """let mut i = 0usize;
let mut depth = 0;
let mut peak = 0;
while i < a.len() {
    if a[i] == $p { depth += 1; }
    if a[i] == $h { depth -= 1; }
    if depth < 0 { return -1; }
    if depth > peak { peak = depth; }
    i += 1;
}
if depth == 0 { peak } else { -1 }""",
        lambda a,p,d: nesting(a,p,p+d)),
    "bucket_pairs": (
        "Discard values below $p. Group the rest by remainder modulo $d. Count unordered pairs of distinct indices in the same group.",
        """let mut counts = [0; $d];
let mut i = 0usize;
let mut pairs = 0;
while i < a.len() {
    if a[i] >= $p {
        let b = a[i] as usize % $d;
        pairs += counts[b];
        counts[b] += 1;
    }
    i += 1;
}
pairs""",
        lambda a,p,d: sum(min(x,y)>=p and (x-y)%d==0 for x,y in combinations(a,2))),
    "insert_rank": (
        "Use insertion sort to return the $d-th smallest element at least $p, including duplicates. Return -1 if missing.",
        """let mut buf = [0; 32];
let mut n = 0usize;
let mut i = 0usize;
while i < a.len() {
    if a[i] >= $p {
        let mut j = n;
        while j > 0 && buf[j - 1] > a[i] {
            buf[j] = buf[j - 1];
            j -= 1;
        }
        buf[j] = a[i];
        n += 1;
    }
    i += 1;
}
if n >= $d { buf[$d - 1] } else { -1 }""",
        lambda a,p,d: (sorted(x for x in a if x>=p)+[-1]*d)[d-1]),
    "pair_scan": (
        "In ascending a, test whether two distinct indices sum to $p. Use two pointers. Return $d for a match, zero otherwise.",
        """let mut lo = 0usize;
let mut hi = a.len();
while lo + 1 < hi {
    let sum = a[lo] + a[hi - 1];
    if sum == $p { return $d; }
    if sum < $p { lo += 1; } else { hi -= 1; }
}
0""",
        lambda a,p,d: d * int(any(x+y==p for x,y in combinations(a,2)))),
    "jump_cycle": (
        "Start at index zero. At index i, advance by a[i] plus $p modulo the length. Stop before revisiting. Return $d per visited index. Empty input earns zero.",
        """let mut seen = [false; 32];
let mut i = 0usize;
let mut score = 0;
while i < a.len() && !seen[i] {
    seen[i] = true;
    score += $d;
    i = (i + a[i] as usize + $p) % a.len();
}
score""",
        lambda a,p,d: cycle_length(a,p)*d),
    "kadane": (
        "Each sample v contributes $d * v minus $p. Return the maximum sum of a contiguous segment, allowing an empty segment.",
        """let mut i = 0usize;
let mut current = 0;
let mut best = 0;
while i < a.len() {
    current += a[i] * $d - $p;
    if current < 0 { current = 0; }
    if current > best { best = current; }
    i += 1;
}
best""",
        lambda a,p,d: max([0]+[sum(a[i:j])*d-p*(j-i) for i,j in combinations(range(len(a)+1),2)])),
    "merge_intervals": (
        "For each sorted start x >= $p, create [x, x + $d). Ignore smaller starts. Return the total length covered, counting overlaps once.",
        """let mut i = 0usize;
let mut end = 0;
let mut total = 0;
while i < a.len() {
    if a[i] >= $p {
        let left = if a[i] > end { a[i] } else { end };
        end = a[i] + $d;
        total += end - left;
    }
    i += 1;
}
total""",
        lambda a,p,d: len({k for x in a if x>=p for k in range(x,x+d)})),
    "best_exchange": (
        "Buy once then sell on a later day. Each trade uses $d units, with one flat fee of $p. Return maximum profit or zero for no trade.",
        """let mut i = 0usize;
let mut low = 501;
let mut best = 0;
while i < a.len() {
    if a[i] < low { low = a[i]; }
    let gain = (a[i] - low) * $d - $p;
    if gain > best { best = gain; }
    i += 1;
}
best""",
        lambda a,p,d: max([0]+[(y-x)*d-p for x,y in combinations(a,2)])),
}


def non_adjacent(values):
    if not values:
        return 0
    return max(non_adjacent(values[1:]), values[0] + non_adjacent(values[2:]))


def subset(a, cap, d):
    sums = {0}
    for value in a:
        sums |= {s+value+d for s in sums if s+value+d <= cap}
    return max(sums)


def nesting(a, op, close):
    shifts = [int(x == op)-int(x == close) for x in a]
    depths = [sum(shifts[:i]) for i in range(len(a)+1)]
    return -1 if min(depths)<0 or depths[-1] else max(depths)


def cycle_length(a, p):
    route = []
    index = 0
    while a and index not in route:
        route.append(index)
        index = (index + p + a[index]) % len(a)
    return len(route)


def task(family, p, d):
    spec, body, oracle = SPECS[family]
    rng = Random(500*p+d)
    def fill(text):
        cap = p + d if family == "subset_budget" else p
        return (text.replace("$p", str(cap)).replace("$d", str(d))
                .replace("$h", str(p+d)).replace("$n", str(cap+1)))

    examples = [[], [0], [p], [0, p, p+d, p-1], [p, p, p+d, p+d],
                [500, 0, p, p+d, 1, 500, 0], [p+d]*d,
                [rng.randrange(501) for _ in range(10)]]
    if family in {"lower_bound", "pair_scan", "merge_intervals"}:
        examples = [sorted(a) for a in examples]
    checks = [(a, oracle(a,p,d)) for a in examples]
    return fill(spec) + " Assume at most 32 values in 0..=500.", fill(body), checks
