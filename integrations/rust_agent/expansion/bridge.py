"""Alternate wording and opposite behavior using only parameters reserved for rollouts."""
from itertools import islice

from ..rl.contrast import variations
from ..rl.curriculum import TRAIN_PAIRS
from ..rl.problems import tasks as pilot


def tasks():
    for t in islice(pilot("train"), TRAIN_PAIRS*12, None):
        if t["level"] > 2:
            continue
        a, b = t["pair"]
        wording = {
            "affine": (f"Multiply the input x by {a}. Add {b} to that result.",
                       f"Multiply the input x by {a}. Deduct {b} from that result."),
            "interval": (f"Accept x above or equal to {a} but strictly below {b}.",
                         f"Accept x strictly above {a} but below or equal to {b}."),
            "either": (f"Accept {a} and {b}. Reject all other inputs.",
                       f"Reject {a} and {b}. Accept all other inputs."),
            "clamp": (f"If x is under {a}, use {a}. Above {b}, use {b}. Otherwise use x.",
                      f"If x is under {a}, use zero. Above {b}, use zero. Otherwise use x."),
            "offset": (f"Add {b} to x unless x exceeds {a}, in which case subtract {b}.",
                       f"Subtract {b} from x unless x exceeds {a}, in which case add {b}."),
            "optional": (f"Add {a} to the wrapped integer. Default to {b} when empty.",
                         f"Subtract {a} from the wrapped integer. Default to {b} when empty."),
        }
        positive, _, negative = variations(t)
        for i, row in enumerate((positive, negative)):
            yield dict(row, id=f"bridge-{t['id']}-{i}", condition="train",
                       prompt=wording[t["family"]][i]+" Return only the missing Rust body.")
