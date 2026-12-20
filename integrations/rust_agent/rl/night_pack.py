"""Append an audited local Rust bank and repack matched 32M continuation arms."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from ..contracts import digest, require
from ..apollo import pack, lesson_mix
from ..apollo.freeze import metadata, matrix, unpack, policy
from ..day.dataset import row

# Existing local CS curriculum scripts and inputs, pinned before running any code.
READING = {
    "curriculum.py": "f87c692b32543b6b8f65d763321a96aab318704b0de72341e0555724133eb7f7",
    "check_curriculum.py": "56ec4f0531d4b4c1e29d4747d7e2cf2cb0f6c59792bde86ea94ba3176e78f14b",
    "passages.jsonl": "62841ae496a2679746e770e5667ef1fc1c2216d5b698ca1e1cfb01c941fc56c5",
    "sources.json": "40c3d4d91fe75acb13e70820049f7795fb0e2e394b897db5e3e62d51825c75f4",
}


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


def join_banks(store, wave, output):
    initial = store/"oxide-v2/screened/apollo-oxide"
    split = store/"rust-data/split-v2"
    frozen = policy(store/"runs/rust-day", split)
    info = read(initial/"bank.json")
    new = read(wave/"bank.json")
    require(new["inputs"]["wave_parent"] == digest(initial/"bank.json")
            and new["report"] == digest(wave/"report.json")
            and new["inputs"]["policy"] == info["inputs"]["policy"] == digest(split/"policy.json")
            and new["inputs"]["tokenizer"] == frozen["inputs"]["tokenizer.json"]
            and new["inputs"]["dev"] == digest(store/"rust-data/eval/dev.jsonl")
            and new["permitted_use"] == "local-training", "incompatible collection")
    output.mkdir()
    seen = set()
    for folder, stats in ((initial, info), (wave, new)):
        for name, key in (("spans.jsonl", "spans"), ("rust.bin", "bank")):
            require(digest(folder/name) == stats[key], "changed bank artifact")
            with (folder/name).open("rb") as src, (output/name).open("ab") as dst:
                shutil.copyfileobj(src, dst)
        counts, lengths = Counter(), Counter()
        for item in metadata(folder/"spans.jsonl"):
            require(item["span_key"] not in seen and item["split"] == "train"
                    and item["family"] not in frozen["held"], "invalid bank overlap")
            seen.add(item["span_key"])
            if folder == wave:
                require(item["origin"] == "wave" and not item["prior_file"] and item["license"]
                        and item["permitted_use"] == "local-training" and item["bucket"] == "deps",
                        "bad additional provenance")
            counts[item["bucket"]] += 1
            lengths[item["bucket"]] += item["length"]
        require(counts == stats["rows"] and lengths == stats["tokens"]
                and sum(counts.values()) == len(matrix(folder/"rust.bin")), "bank counts")
    for key in ("rows", "tokens", "tokens_in_nonmatching_files"):
        info[key]["deps"] += new[key]["deps"]
    info["inputs"].update(collection=digest(wave/"bank.json"), before_collection=digest(initial/"bank.json"))
    info.update(bank=digest(output/"rust.bin"), spans=digest(output/"spans.jsonl"),
                permitted_use="local-training")
    save(output/"bank.json", info)


def audit(out):
    bank = out/"bank"
    spans = list(metadata(bank/"spans.jsonl"))
    data = matrix(bank/"rust.bin")
    arms = [out/k for k in ("focused", "control")]
    configs = [read(a/"dataset.json") for a in arms]
    for cfg, folder in zip(configs, arms, strict=True):
        require(cfg["steps"] == configs[0]["steps"] and cfg["permitted_use"] == "local-training"
                and cfg["bank_sha256"] == digest(bank/"bank.json"), "arm metadata")
        cfg["recipe"] = "rust-night-v3-"+folder.name
        save(folder/"dataset.json", cfg)
    for name in ("validation.jsonl", "tokenizer.json", "lesson-index.jsonl", "curriculum-index.jsonl"):
        require(digest(arms[0]/name) == digest(arms[1]/name), "unmatched replay assets")
    require(digest(arms[0]/"provenance.jsonl") == digest(bank/"spans.jsonl"), "bad focused provenance")
    counts = defaultdict(Counter)
    families = defaultdict(Counter)
    seen, gaps = set(), Counter()
    replay = 0
    with (arms[0]/"train.jsonl").open("rb") as left, (arms[1]/"train.jsonl").open("rb") as right:
        for pos, (line, ctl) in enumerate(zip(left, right, strict=True)):
            match = re.match(rb'^\{"id":"(\d+)-(deps|compiler|parser|other_apollo|router)-(\d+)(?:-(\d+)-(\d+))?"', line)
            if not match:
                require(line == ctl, "mismatched non-code replay")
                replay += 1
                continue
            require(ctl.startswith(('{"id":"%d-prior_rust-'%pos).encode()), "control contains fresh Rust")
            index = int(match[3])
            item = spans[index]
            require(int(match[1]) == pos and item["bucket"] == match[2].decode(), "span mismatch")
            tokens, end = unpack(data[index])
            sample = json.loads(line)
            gap = match[4] is not None
            if gap:
                expected = pack.infill(sample["id"], tokens, int(match[4]), int(match[5]))
                gaps[index] += 1
            else:
                require(index not in seen, "repeated causal span")
                expected = row(sample["id"], tokens, end, False, None)
                seen.add(index)
            require(expected == sample, "Rust record mismatch")
            group = item["origin"] if item["bucket"] == "deps" else item["bucket"]
            for counter in (counts[group], families[item["family"]]):
                counter.update(rows=1, selected_tokens=0 if gap else len(tokens), infills=int(gap),
                               targets=sum(sample["loss_mask"]))
    require(pos+1 == configs[0]["steps"]*8 and replay*100 == (pos+1)*15 and
            set(gaps).issubset(seen), "incorrect schedule")
    require(all(i in seen and gaps[i] == 5 for i, t in enumerate(spans)
                if t["bucket"] in pack.FOCUS), "Apollo emphasis lost")
    result = dict(steps=configs[0]["steps"], rows=pos+1, replay_rows=replay,
                  selected_tokens=sum(spans[i]["length"] for i in seen),
                  source_tokens_in_nonmatching_files=sum(spans[i]["length"] for i in seen
                                                        if not spans[i]["prior_file"]),
                  totals=counts, families=families)
    save(out/"exposure.json", result)
    print("Matched packs", result["steps"], "steps,", result["selected_tokens"], "Rust tokens")


def prepare(store, wave, out, trainer):
    require(not out.exists(), "use a fresh output folder")
    day = store/"runs/rust-day"
    src = store/"rust-data"
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        scratch = Path(folder)
        dest = scratch/"final"
        dest.mkdir()
        join_banks(store, wave, dest/"bank")
        for name, expected in READING.items():
            shutil.copyfile(store/"oxide-v2"/name, dest/name)
            require(digest(dest/name) == expected, "unrecognized reading asset")
        parents = scratch/"books"
        def arm(name):
            pack.prepare(day, src/"split-v2", dest/"bank", scratch/name, control=name=="control")
            lesson_mix.prepare(scratch/name, src/"reading/lessons", src/"eval/dev.jsonl", parents/name)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(arm, ["focused", "control"]))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path.cwd()), os.environ.get("PYTHONPATH", "")]))
        for name in ("curriculum.py", "check_curriculum.py"):
            subprocess.run([sys.executable, dest/name, store, parents], env=env, check=True)
        audit(dest)
        for name in ("focused", "control"):
            subprocess.run([trainer, "inspect", dest/name], check=True)
        dest.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("store", "wave", "out", "trainer"):
        parser.add_argument(field, type=Path)
    prepare(**vars(parser.parse_args()))
