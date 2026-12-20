"""Synthetic Rust body tasks. Both requirements consume the same input cases."""


def cases(a, b, other, wording):
    """Yield family, Rust input, output, instruction, body, oracle and probes."""
    samples = [-1, 0, a - 1, a, a + 1, b - 1, b, b + 1, -b, 2 * a]
    small = "x: i16"
    scalar = "x: i32"
    op, verb = ("-", "subtract") if other else ("+", "add")
    direction = "down" if other else "up"
    delta = -b if other else b
    prompt = (
        f"Scale x by {a}, then {verb} {b}.",
        f"Shift the product of {a} and x {direction} by {b}.",
        f"Evaluate {a} times x {op} {b} in 32-bit arithmetic.",
        f"Each unit of x contributes {a} points. Apply a final adjustment of {delta} points.",
    )[wording]
    yield ("scale_shift", small, "i32", prompt, f"{a} * (x as i32) {op} {b}",
           lambda x: a * x + delta, samples)

    left, right = ("(", "]") if other else ("[", ")")
    lo, hi = (">", "<=") if other else (">=", "<")
    included = "right" if other else "left"
    threshold = (f"above {a} but no higher than {b}" if other else
                 f"at least {a} but below {b}")
    prompt = (
        f"Does x belong to {left}{a}, {b}{right}?",
        f"Accept x between {a} and {b}. Only the {included} boundary counts.",
        f"Return true exactly when x is {threshold}.",
        f"Use a half-open range from {a} to {b}, closed on the {included}. Test x.",
    )[wording]
    window = range(a + int(other), b + int(other))
    yield ("half_open", scalar, "bool", prompt, f"x {lo} {a} && x {hi} {b}",
           lambda x: x in window, samples)

    relation, connective = ("!=", "&&") if other else ("==", "||")
    choose = "neither" if other else "either"
    rule = "blacklist" if other else "allowlist"
    yes = "false" if other else "true"
    prompt = (
        f"Does x equal {choose} {a} {'nor' if other else 'or'} {b}?",
        f"Return {yes} for the codes {a} and {b} and the opposite for all other codes.",
        f"The {rule} consists of {a} and {b}. Is x allowed?",
        f"Check that x {'is absent from' if other else 'appears in'} the set {{{a}, {b}}}.",
    )[wording]
    yield ("membership", scalar, "bool", prompt, f"x {relation} {a} {connective} x {relation} {b}",
           lambda x: (x in (a, b)) != other, samples)

    below, above = (0, 0) if other else (a, b)
    fallback = "zero" if other else "the nearest legal value"
    prompt = (
        f"Keep x from {a} through {b} inclusive. Return {fallback} outside that range.",
        f"If x lies outside [{a}, {b}], return {fallback}. Otherwise keep x.",
        f"Map x below {a} to {below} and x above {b} to {above}. Leave the rest unchanged.",
        f"Valid samples run from {a} to {b} inclusive. Replace an invalid x with {fallback}.",
    )[wording]
    yield ("saturate_or_reset", scalar, "i32", prompt,
           f"if x < {a} {{ {below} }} else if x > {b} {{ {above} }} else {{ x }}",
           lambda x: (0 if other and not a <= x <= b else max(a, min(b, x))), samples)

    alt = "+" if other else "-"
    inverse = "add" if other else "subtract"
    prompt = (
        f"At or below {a}, {verb} {b}. Above {a}, {inverse} {b}.",
        f"If x exceeds {a}, {inverse} {b}. For all smaller inputs and equality, {verb} {b}.",
        f"Return x {op} {b} when x <= {a}, and x {alt} {b} otherwise.",
        f"Adjust x by {delta} through {a} inclusive, then by {-delta} for larger inputs.",
    )[wording]
    yield ("threshold_shift", small, "i32", prompt,
           f"let x = x as i32;\nif x > {a} {{ x {alt} {b} }} else {{ x {op} {b} }}",
           lambda x: x + (delta if x <= a else -delta), samples)

    step = -a if other else a
    prompt = (
        f"Default to {b} if x is empty. Otherwise {verb} {a} from the value."
        if other else f"Default to {b} if x is empty. Otherwise add {a} to the value.",
        f"Map None to {b}. For Some(v) return v {op} {a}.",
        f"Return the contained integer adjusted by {step}, or {b} when x is None.",
        f"Move a present reading {direction} by {a}. A missing reading should give {b}.",
    )[wording]
    yield ("optional_shift", "x: Option<i16>", "i32", prompt,
           f"match x {{ Some(v) => v as i32 {op} {a}, None => {b} }}",
           lambda x: b if x is None else x + step, [None, *samples])

    suffix = "rounding up" if other else "rounding down"
    fees = "started" if other else "complete"
    adjust = f" + {a - 1}" if other else ""
    prompt = (
        f"Charge {b} per {fees} group of {a} items. Find the price for x items.",
        f"Divide x by {a}, {suffix} to a whole number. Multiply the result by {b}.",
        f"Seats come in groups of {a}. Count {fees} groups for x seats and pay {b} per group.",
        f"For x units return {b} times the number of {fees} blocks of size {a}.",
    )[wording]
    yield ("group_cost", "x: u16", "u32", prompt,
           f"((x as u32{adjust}) / {a}) * {b}",
           lambda x: b * (-(-x // a) if other else x // a),
           [0, a - 1, a, a + 1, 2 * a, 2 * a + 1, b, 65535])

    metric = "farther" if other else "closer"
    mode = "larger" if other else "smaller"
    prompt = (
        f"Which of {a} and {b} is {metric} to x in absolute distance? Return {a} on a tie."
        if not other else f"Which of {a} and {b} is farther from x? Break ties in favor of {a}.",
        f"Pick the {metric} of the two landmarks {a} and {b} relative to x. Favor {a} on ties.",
        f"Compare distances from x to {a} and {b}. Return the point at the {mode} distance, or {a} on a tie.",
        f"Choose the {metric} target among {a} and {b} for x. Ties go to {a}.",
    )[wording]
    yield ("landmark", small, "i32", prompt,
           f"let x = x as i32;\nif (x - {a}).abs() {'>=' if other else '<='} (x - {b}).abs() {{ {a} }} else {{ {b} }}",
           lambda x: (max if other else min)((a, b), key=lambda y: abs(y - x)),
           [*samples[:8], (a + b) // 2, (a + b) // 2 + 1])

    category = "odd" if other else "even"
    first, second = (b, a) if other else (a, b)
    prompt = (
        f"Return {a} for {category} x and {b} otherwise.",
        f"Map even integers to {first}, odd integers to {second}.",
        f"If x is divisible by two, emit {first}. If it isn't, emit {second}.",
        f"Even inputs cost {first}, odd inputs cost {second}. Find the cost for x.",
    )[wording]
    yield ("parity_dispatch", scalar, "i32", prompt,
           f"if x % 2 == 0 {{ {first} }} else {{ {second} }}",
           lambda x: (first, second)[x % 2], samples)

    size = "maximum" if other else "minimum"
    smaller = "larger" if other else "smaller"
    prompt = (
        f"Find the {size} of p[0] plus {a} and p[1] plus {b}.",
        f"Add {a} to the first entry of p and {b} to the second. Take the {smaller} result.",
        f"Compare two offers after adding bonuses of {a} and {b} respectively. Return the {smaller} total.",
        f"Calculate p[0] + {a} and p[1] + {b}. Return the {size}.",
    )[wording]
    yield ("compare_totals", "p: [i16; 2]", "i32", prompt,
           f"let first = p[0] as i32 + {a};\nlet second = p[1] as i32 + {b};\n"
           f"if first {'>' if other else '<'} second {{ first }} else {{ second }}",
           lambda p: (max if other else min)(p[0] + a, p[1] + b),
           [[0, 0], [b, a], [-a, -b], [b, -a], [0, -b], [1, 2], [-b, b], [32767, -32768]])
