"""Repeat one training-only Router infill example and verify greedy reconstruction."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from .contracts import SPECIAL, VERSION, Tokenizer, digest, require, validate_row


def select(root, row_id):
    manifest = json.loads((root / "dataset.json").read_bytes())
    require(manifest["version"] == VERSION, "dataset version")
    for name, field in [("provenance.jsonl", "provenance_sha256"), ("tokenizer.json", "tokenizer_sha256")]:
        require(digest(root / name) == manifest[field], f"{name} checksum")
    with (root / "provenance.jsonl").open() as f:
        router = {doc["sha256"]: doc for doc in map(json.loads, f)
                  if doc["source"] == "router" and doc["split"] == "train"}
    for shard in manifest["shards"]:
        if shard["split"] != "train":
            continue
        name = shard["file"]
        require(Path(name).name == name and digest(root / name) == shard["sha256"], "shard mismatch")
        with (root / name).open() as f:
            for row in map(json.loads, f):
                if row["id"] != row_id:
                    continue
                validate_row(row, manifest["sequence"], manifest["vocab_size"])
                ids = row["tokens"]
                require(row["starts"] == [0] and ids[1] == SPECIAL["fim_prefix"],
                        "choose a single infill segment")
                middle = ids.index(SPECIAL["fim_middle"])
                end = ids.index(SPECIAL["eos"])
                require(middle + 1 < end and row["loss_mask"] ==
                        [0] * middle + [1] * (end-middle) + [0] * (len(ids)-end-1),
                        "expected answer-only supervision including EOS")
                doc = router.get(row["spans"][0]["sha256"])
                require(doc is not None, "expected a Router training example")
                return manifest, row, doc, ids[:middle+1], ids[middle+1:end]
    raise ValueError("row absent from training split")


def prepare(root, dest, row_id, steps):
    require(steps > 0, "need positive steps")
    manifest, row, doc, prompt, answer = select(root, row_id)
    dest.mkdir()
    shutil.copyfile(root / "tokenizer.json", dest / "tokenizer.json")
    provenance = dest / "provenance.jsonl"
    provenance.write_text(json.dumps(doc) + "\n")
    path = dest / "train.jsonl"
    with path.open("w") as f:
        for i in range(steps):
            print(json.dumps(dict(row, id=f"{row_id}-{i}")), file=f)
    obj = {k: manifest[k] for k in ("version", "sequence", "vocab_size", "tokenizer_sha256", "split_sha256")}
    obj.update(provenance_sha256=digest(provenance), parent_sha256=digest(root / "dataset.json"),
               repeated_row=row_id, shards=[dict(split="train", rows=steps, file=path.name,
                   sha256=digest(path), valid_tokens=steps * sum(row["loss_mask"]))])
    (dest / "dataset.json").write_text(json.dumps(obj, sort_keys=True) + "\n")
    return prompt, answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--row", required=True)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    subprocess.run([binary, "inspect", args.dataset], check=True)
    args.output.mkdir(parents=True)
    dataset = args.output / "dataset"
    prompt, answer = prepare(args.dataset, dataset, args.row, args.steps)
    with (args.output / "train.log").open("x") as out:
        subprocess.run([binary, "train", dataset, args.output, "--steps", str(args.steps)],
                       stdout=out, check=True)
    checkpoint = args.output / f"step-{args.steps}"
    # The final EOS may fall one token beyond the generation budget.
    request = dict(version=VERSION, id=args.row, prompt_ids=prompt,
                   max_new_tokens=len(answer), stop_ids=[SPECIAL["eos"]])
    p = subprocess.run([binary, "generate", checkpoint, dataset / "tokenizer.json"],
                       text=True, input=json.dumps(request)+"\n", stdout=subprocess.PIPE,
                       check=True, timeout=120)
    response = json.loads(p.stdout)
    require(response["id"] == args.row and response["version"] == VERSION, "bad response")
    codec = Tokenizer.load(dataset / "tokenizer.json")
    summary = dict(version=VERSION, row=args.row, steps=args.steps,
                   dataset_sha256=digest(args.dataset / "dataset.json"),
                   answer_tokens=len(answer), answer_bytes=len(codec.decode(answer)),
                   exact=response["generated_ids"] == answer)
    print(json.dumps(summary))
    (args.output / "result.json").write_text(json.dumps(summary, indent=2)+"\n")
    require(summary["exact"], "model did not reconstruct the complete training span")


if __name__ == "__main__":
    main()
