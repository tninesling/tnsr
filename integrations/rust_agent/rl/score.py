"""Ordered, sandbox-only Rust group rewards with private constant assertions."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from ..contracts import require
from ..evaluation.runner import Checker
from ..night.build import source
from ..retention.long_score import valid_body

# Use hidden pass as the primary reward. A separate shaped signal permits
# diagnosing sparse rewards without ever counting compilation as correctness.
_SHAPING = {"invalid": 0., "timeout": 0., "compile": 0., "wrong": .05, "public": .15, "pass": 1.}


def _status(checker, task, edit):
    if not valid_body(edit):
        return "invalid"
    # Never forward compiler messages or individual case results to the model.
    for stage, cases in (("compile", []), ("wrong", task["public"]), ("public", task["hidden"])):
        outcome, _ = checker._compile(source(dict(task, checks=cases), edit))
        require(outcome in ("ok", "timeout", "error"), "Rust checker infrastructure failed")
        if outcome == "timeout":
            return "timeout"
        if outcome == "error":
            return stage
    return "pass"


def _score(checker, item):
    task, edit = item
    status = _status(checker, task, edit)
    return dict(status=status, compiled=status in ("wrong", "public", "pass"),
                public_pass=status in ("public", "pass"), hidden_pass=status == "pass",
                reward=float(status == "pass"), shaped_reward=_SHAPING[status])


def _init():
    global _checker
    _checker = Checker(True, 5)


def _worker(item):
    return _score(_checker, item)


def score_batch(items, workers=4):
    """Score (trusted task, untrusted body) pairs in order, including duplicate samples.

    Pass the server's generated task object, never a task supplied by the policy.
    Call from a guarded main function with workers>1 (uses process spawn).
    """
    require(type(workers) is int and 1 <= workers <= 16, "expected 1 to 16 workers")
    items = list(items)
    if not items:
        return []
    unique = {}
    order = []
    for task, edit in items:
        require(task["public"] and task["hidden"] and task["checks"] == task["public"]+task["hidden"],
                "missing or inconsistent checks")
        require(isinstance(edit, str), "expected Rust string")
        key = task["id"], edit
        require(unique.setdefault(key, (task, edit))[0] == task, "conflicting task identifiers")
        order.append(key)
    if workers == 1:
        checker = Checker(True, 5)
        results = {key: _score(checker, item) for key, item in unique.items()}
    else:
        # bounded() installs resource limits via preexec_fn, so use single-threaded
        # worker processes instead of threads even when invoked by a threaded sampler.
        with ProcessPoolExecutor(max_workers=min(len(unique), workers),
                                 mp_context=get_context("spawn"), initializer=_init) as pool:
            results = dict(zip(unique, pool.map(_worker, unique.values()), strict=True))
    return [results[key].copy() for key in order]
