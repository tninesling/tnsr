"""Cross-check the two local Bash packs, evaluation boundaries and generation budget."""
from collections import Counter
import json
from pathlib import Path
import sys

from ..contracts import Tokenizer, digest, require
from .pack import command_row, partition
from .verify import SPLITS


def load(path):
    with path.open() as f:
        return list(map(json.loads, f))


def audit(base):
    tasks = base / "exercises"
    refs = base / "sources/bank/train.jsonl"
    text = "\n".join(" ".join(x["text"].split()) for x in load(refs))
    pack = base / "commands-512"
    codec = Tokenizer.load(pack / "tokenizer.json")
    report = base / "reports/verification.json"
    record = json.loads(report.read_bytes())
    commands = json.loads((pack / "dataset.json").read_bytes())
    require(commands["verification_sha256"] == digest(report), "changed report")
    require(commands["reward_ids_sha256"] == digest(pack / "reward-ids.json"), "changed IDs")
    require(all(digest(tasks / name) == value for name, value in record["inputs"].items()),
            "changed exercises")
    require(digest(pack / "tokenizer.json") == digest(base / "prose-512/tokenizer.json"),
            "different tokenizers")
    demos, reserved = partition(load(tasks / "train.jsonl"))
    require(reserved == json.loads((pack / "reward-ids.json").read_bytes()), "bad RL split")
    for sample, row in zip(demos, load(pack / "train.jsonl"), strict=True):
        require(command_row(sample, codec, 512) == row, "SFT mismatch")
    stats = dict(demos=len(demos), reward=len(reserved), splits={})
    seen = set()
    for split in SPLITS:
        rows = load(tasks / f"{split}.jsonl")
        prompts, answers = [], []
        for r in rows:
            require(r["id"] not in seen, "duplicate task ID")
            seen.add(r["id"])
            require(all(" ".join(r[k].split()) not in text for k in ["prompt", "answer"]),
                    "complete prompt or answer in materials")
            prompts.append(4 + len(codec.encode(r["prompt"].encode())))
            answers.append(1 + len(codec.encode(r["answer"].encode())))
        require(max(prompts) + 128 <= 512 and max(answers) <= 128, "context budget exceeded")
        stats["splits"][split] = dict(max_prompt=max(prompts), max_answer=max(answers),
                                      variants=Counter(r["variant"] for r in rows))
    return stats


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
