"""Fixed, individually written paraphrases of 32 reserved test requests.

Each reuses the original signature, gold body and hidden cases. No variants
are packed. Score after checkpoint selection and report both versions together.
"""
from collections import Counter

from ..contracts import require

PROMPTS = {
    "scalar": (
        "Keep numbers starting at five as they are. For anything smaller give me three minus the input.",
        "Normalize the low end to 3. That means everything through 5, including 5 itself. Leave the rest alone.",
        "Past five I want the square plus three. Up to that point just echo the integer.",
        "For scores of five or better, give a three point bonus and then double the new score. Otherwise keep the score.",
        "Between minus five and five, including both ends, return the square less three. Everywhere else use the original number.",
        "Adjust by adding three unless the distance from zero is five or less. In that case do nothing.",
        "Dock three points for a score of one through five. No change to any other score.",
        "Triple small negative readings from -5 through -1. Don't touch the rest.",
    ),
    "optional": (
        "No reading means -1. Keep readings of 5 and up. For smaller readings return 3 minus the reading.",
        "Map a missing sample to -1, a sample no higher than 5 to 3, and anything bigger to itself.",
        "When we have a value greater than five use its square plus three. Keep smaller values and five unchanged. Use -1 for a gap.",
        "If present, leave values under 5 alone and return twice the sum of the value and 3 otherwise. Missing means -1.",
        "With no input give -1. For a value within five of zero, endpoints included, take three off its square. Keep other values.",
        "Default to -1. For present values add 3 only if the absolute value exceeds 5, leaving all others unchanged.",
        "The empty case should yield -1. Reduce a present value by three if it belongs to 1..=5 and use it unchanged otherwise.",
        "For Some, multiply by three in the range -5..=-1 and preserve other numbers. Fall back to -1.",
    ),
    "fallible": (
        "Errors become -1. If successful and below five, return three minus the result. Keep any larger success including five.",
        "Use the successful value unless it is 5 or less, in which case return 3. Discard the error code and use -1 on failure.",
        "Convert errors to -1. A successful value over 5 should be squared and increased by 3. Other successes stay unchanged.",
        "On success double the result after adding three if the original is at least five. Keep lower results. Failures get -1.",
        "Map failure to -1. A success in -5..=5 should become its square minus three. Pass through other successes.",
        "A failed read gives -1. Keep successful readings in the closed interval from -5 to 5 and add three to the rest.",
        "If it worked, take three off values in 1..=5 only and preserve the rest. Any failure should give -1.",
        "Return -1 on failure. Triple successes in -5..=-1. All other successful values pass through.",
    ),
    "slice": (
        "Where was the final reading smaller than five? Give a zero-based index, or -1 if that never happened.",
        "Skip leading numbers greater than five and return the next number. Return zero if you run out.",
        "Read from the end and give me the first number you see that beats five. Default to zero.",
        "What's the longest uninterrupted stretch without a dip below five? Give its length, zero if there isn't one.",
        "Count visits to the band [-5, 5]. A visit starts on entering the band or starting inside it and lasts until leaving it.",
        "We flag readings more than five units from zero in either direction. How many flags do we raise?",
        "Only scores one through five are valid. Add up all valid scores, repeats included.",
        "Find the first position occupied by a negative number no smaller than -5. Count from zero. Use -1 for no such position.",
    ),
}


def variants(tasks):
    out = []
    for row in tasks:
        domain = row["domain"]
        if domain not in PROMPTS or tuple(row["pair"]) != (5, 0 if domain == "slice" else 3):
            continue
        i = row["condition"]
        require(row["split"] == "test" and row["action"] == (i+3) % 8,
                "unexpected wording fixture")
        out.append(dict(row, prompt=PROMPTS[domain][i]))
    require(len(out) == len({t["family"] for t in out}) == 32, "incomplete wording panel")
    return out


def comparison(original, revised):
    baseline = {r["id"]: r["status"] == "pass" for r in original}
    counts = Counter()
    for row in revised:
        left, right = baseline[row["id"]], row["status"] == "pass"
        counts[("neither", "reworded_only", "original_only", "both")[2*left+right]] += 1
    return counts
