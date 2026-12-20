"""Verify both optional lesson overlays, including incidental expression overlap."""
import argparse
import json
from pathlib import Path

from ..contracts import SPECIAL, Tokenizer, digest, require
from .bank import normalized
from .freeze import metadata
from .lesson_mix import validate_lessons


def overlap(texts, tasks):
    answers, prompts = [], []
    for task in tasks:
        needle = normalized(task["answer"].encode())
        prompt = normalized(task["prompt"].encode())
        prefix = normalized(task["prefix"].encode())
        if any(needle in text for text in texts):
            answers.append(task["id"])
        if any(prompt in text and prefix in text for text in texts):
            prompts.append(task["id"])
    return dict(answer_substrings=answers, prompt_and_prefix=prompts)


def check(day, root):
    folder = root/"reading"
    examples = folder/"lessons"
    info = json.loads((examples/"manifest.json").read_bytes())
    codec = Tokenizer.load(day/"tokenizer.json")
    dev = root/"eval/dev.jsonl"
    results = {}
    for name in ("focused", "control"):
        parent, variant = root/("tonight-"+name), folder/name
        cfg = json.loads((variant/"dataset.json").read_bytes())
        require(digest(parent/"dataset.json") == cfg["parent_sha256"]
                and digest(parent/"validation.jsonl") == digest(variant/"validation.jsonl")
                and digest(parent/"tokenizer.json") == digest(variant/"tokenizer.json") == digest(day/"tokenizer.json")
                and digest(parent/"provenance.jsonl") == digest(variant/"provenance.jsonl")
                and digest(variant/"lesson-index.jsonl") == cfg["lesson_index_sha256"]
                and digest(variant/"lessons.json") == cfg["lessons_sha256"] == digest(examples/"manifest.json"),
                "metadata or validation changed")
        lessons = validate_lessons(examples, info, cfg, codec, dev)
        indices = list(metadata(variant/"lesson-index.jsonl"))
        require(len(indices) == len(lessons), "missing index")
        pos = {entry["pos"]: (entry, lesson) for entry, lesson in zip(indices, lessons, strict=True)}
        changes = 0
        with (parent/"train.jsonl").open("rb") as before, (variant/"train.jsonl").open("rb") as after:
            for i, (old, new) in enumerate(zip(before, after, strict=True)):
                if i not in pos:
                    require(old == new, f"unexpected replacement at {i}")
                    continue
                entry, lesson = pos[i]
                require(json.loads(old)["id"] == entry["replaced"] and entry["replaced"].startswith(f"{i}-school-")
                        and json.loads(new) == lesson["record"] and entry["sha256"] == lesson["sha256"],
                        f"invalid replacement at {i}")
                changes += 1
        require(changes == len(lessons), "incomplete overlay")
        results[name] = dict(changed=changes, dataset=digest(variant/"dataset.json"))
    require(digest(folder/"control/lesson-index.jsonl") == digest(folder/"focused/lesson-index.jsonl"),
            "arms differ in their lesson positions")
    texts = []
    for item in lessons:
        tokens = item["record"]["tokens"]
        raw = codec.decode(tokens[1:tokens.index(SPECIAL["eos"])])
        require(raw.count(b"```") % 2 == 0, "truncated Rust code")
        texts.append(normalized(raw))
    for key, path in (("real_dev",dev), ("synthetic_dev",root/"grounded/dev.jsonl"),
                      ("synthetic_test",root/"grounded/test.jsonl"), ("old_challenge",day/"challenge.jsonl")):
        report = overlap(texts, metadata(path))
        require(not report["prompt_and_prefix"] and (key == "old_challenge" or not report["answer_substrings"]),
                f"overlap with {key}")
        results[key] = report
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=Path)
    parser.add_argument("root", type=Path)
    print(json.dumps(check(**vars(parser.parse_args())), indent=2))
