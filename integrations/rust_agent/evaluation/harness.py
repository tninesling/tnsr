"""v1 JSONL generation, bounded repair loop and aggregate accounting."""

from collections import Counter, defaultdict
import hashlib
import json
import sys
from time import monotonic

from ..contracts import SPECIAL, VERSION, require
from .fixtures import scripted_edit
from .runner import bounded


def render(task, codec, feedback=""):
    ids = [SPECIAL["bos"]]
    prompt = task["prompt"] + feedback
    if prompt:
        ids.extend([SPECIAL["user"], *codec.encode(prompt.encode())])
    for field in ("prefix", "suffix"):
        ids.extend([SPECIAL["fim_" + field], *codec.encode(task[field].encode())])
    ids.append(SPECIAL["fim_middle"])
    return dict(version=VERSION, id=task["id"], prompt_ids=ids,
                max_new_tokens=task["max_new_tokens"], stop_ids=[SPECIAL["eos"]])


def decode(data, request, codec):
    require(data.count(b"\n") == 1 and data.endswith(b"\n"), "expected one JSON line")
    obj = json.loads(data.decode())
    require(isinstance(obj, dict) and set(obj) == {"id", "version", "generated_ids"}
            and type(obj["version"]) is int and obj["version"] == VERSION
            and obj["id"] == request["id"], "invalid generator response")
    ids = obj["generated_ids"]
    require(isinstance(ids, list) and len(ids) <= request["max_new_tokens"],
            "invalid generation length")
    edit = codec.decode(ids).decode()
    require("\0" not in edit, "invalid Rust text")
    return edit, len(ids)


def generate(command, request, codec, timeout, row):
    try:
        code, output, _ = bounded(command, (json.dumps(request) + "\n").encode(), timeout)
    except TimeoutError:
        row["status"] = "generator_timeout"
        return None
    if code:
        row["status"] = "generator_error"
        return None
    try:
        edit, row["generated_tokens"] = decode(output, request, codec)
    except (ValueError, RecursionError):
        row["status"] = "invalid_output"
        return None
    return edit


def evaluate(task, codec, args, checker):
    attempts = []
    feedback = ""
    record = {k: task[k] for k in ("id", "kind", "variant", "pair") if k in task}
    record["attempts"] = attempts
    for attempt in range(1 + args.retries):
        started = monotonic()
        request = render(task, codec, feedback)
        row = dict(prompt_tokens=len(request["prompt_ids"]), generated_tokens=0,
                   max_new_tokens=request["max_new_tokens"])
        attempts.append(row)
        if row["prompt_tokens"] + row["max_new_tokens"] > args.context:
            row["status"] = "over_context"
            row["seconds"] = monotonic() - started
            break
        command = args.generator
        if args.mode == "smoke":
            command = [sys.executable, "-m", "integrations.rust_agent.evaluation.mock",
                       str(args.tokenizer), str(attempt)]
        edit = generate(command, request, codec, args.timeout, row)
        diagnostic = ""
        if edit is not None:
            row["exact"] = edit == task["answer"]
            if checker is None:
                row["status"] = "exact" if row["exact"] else "mismatch"
            else:
                if args.mode == "smoke":
                    require(edit == scripted_edit(task["id"], attempt), "untrusted smoke edit")
                outcome, diagnostic = checker.check(task, edit)
                row.update(outcome)
        row["seconds"] = monotonic() - started
        if not diagnostic:
            break
        feedback = f"\nPrevious edit:\n{edit}\nPublic diagnostics:\n{diagnostic}\nRevise the edit."
    return record


def summary(records):
    count = len(records)
    executable = sum(r["kind"] != "repository" for r in records)
    attempts = [a for record in records for a in record["attempts"]]
    outcomes = Counter(row["status"] for row in attempts)
    result = dict(tasks=count, executable=executable, attempts=len(attempts), outcomes=outcomes,
                  timeouts=sum(n for k, n in outcomes.items() if k.endswith("_timeout")),
                  prompt_tokens=sum(row["prompt_tokens"] for row in attempts),
                  generated_tokens=sum(row["generated_tokens"] for row in attempts),
                  seconds=sum(row["seconds"] for row in attempts))
    for key, end in [("first", 1), ("after_repairs", 3)]:
        def successes(field):
            return sum(any(a.get(field, False) for a in r["attempts"][:end]) for r in records)
        result[key] = dict(exact=successes("exact"), applied=successes("applied"),
                           compiled=successes("compiled"), hidden_pass=successes("hidden_pass"))
    result["hidden_pass_at_1"] = (result["first"]["hidden_pass"] / executable
                                  if executable else None)
    result["hidden_pass_after_repairs"] = (result["after_repairs"]["hidden_pass"] / executable
                                           if executable else None)
    return result


def run(tasks, codec, args, checker):
    require(tasks and len({t["id"] for t in tasks}) == len(tasks), "empty or duplicate tasks")
    frozen = json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode()
    records = [evaluate(task, codec, args, checker) for task in tasks]
    groups = defaultdict(list)
    for row in records:
        groups[row.get("variant", row["kind"])].append(row)
    return dict(version=VERSION, mode=args.mode, split=tasks[0]["split"],
                suite_sha256=hashlib.sha256(frozen).hexdigest(),
                context=args.context, retries=args.retries, timeout=args.timeout,
                summary=summary(records), groups={k: summary(v) for k, v in groups.items()},
                tasks=records)
