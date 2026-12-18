"""Trusted, small expressions. The public and hidden oracles live outside the prompt."""

from ..contracts import VERSION


def fixture(name, kind, prompt, public, hidden, answer, *, definitions="", **extra):
    return dict(
        version=VERSION, id=name, split="dev", kind=kind,
        prompt=prompt, prefix="pub const fn solve(x: i32) -> i32 {\n    ", suffix="\n}\n",
        max_new_tokens=32, definitions=definitions, public=public, hidden=hidden,
        answer=answer, **extra,
    )


def fixtures(codec, distances):
    yield fixture("double", "infill", "Double x. Return just the missing expression.",
                  [(2, 4)], [(0, 0), (-7, -14)], "x * 2")
    yield fixture("increment", "repair",
                  "Fix x + n (undefined n). Increment x by one. Return an expression.",
                  [(2, 3)], [(-1, 0), (42, 43)], "x + 1")
    instruction = ("Add the default grant to x. Reference the named constant. "
                   "Return only the expression.\n")
    dependency = "pub const STARTING_CREDITS: i32 = 37; // default grant\n"
    for distance in distances:
        # Use complete declarations. Measure actual token distances in the report.
        lines = []
        tokens = 0
        while tokens < distance:
            line = f"pub const PLAN_{len(lines)}: i32 = {len(lines) + 1};\n"
            lines.append(line)
            tokens += len(codec.encode(line.encode()))
        tail = "".join(lines[-3:])
        full = dependency + "".join(lines)
        for variant, context in [("full", full), ("truncated", tail),
                                 ("retrieved", dependency + tail)]:
            task = fixture(
                f"grant-{distance}-{variant}", "infill", instruction + context,
                [(5, 42)], [(0, 37), (-13, 24)], "x + STARTING_CREDITS",
                definitions=full, pair=distance, variant=variant,
                alternate=(full.replace(" = 37; // default", " = 11; // default"), [(3, 14)]),
            )
            yield task


def scripted_edit(task_id, attempt):
    """No generator output can select a new source string in trusted smoke mode."""
    if task_id == "increment":
        return ("x + n", "x - 1", "x + 1")[attempt]
    if task_id == "double":
        return "x * 2"
    if task_id.endswith("-truncated"):
        return "x + 1"
    return "x + STARTING_CREDITS"
