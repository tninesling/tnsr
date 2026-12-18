"""Collect pinned Router sources and checksum-verified dependencies, never build them."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
import tomllib
import urllib.request

from ..contracts import ROUTER_SPLIT, digest, require
from ..corpus import sources
from ..corpus.collect import Collector


def fetch(repo, cache):
    rev = json.loads(ROUTER_SPLIT.read_bytes())["train_revision"]
    raw = subprocess.check_output(["git", "--no-lazy-fetch", "-C", repo, "show", rev+":Cargo.lock"])
    pkgs = [p for p in sources.reachable(tomllib.loads(raw.decode())) if p.get("source")==sources.REGISTRY]
    local = Path.home() / ".cargo/registry/cache/index.crates.io-1949cf8c6b5b557f"
    cache.mkdir(exist_ok=True)
    failures = 0
    for p in sorted(pkgs, key=lambda p: not (local / f"{p['name']}-{p['version']}.crate").exists()):
        crate = p["name"]
        filename = f"{crate}-{p['version']}.crate"
        require(re.fullmatch(r"[\w.+-]+",filename), "bad crate name")
        dest = cache / filename
        if not dest.exists():
            if (local / filename).exists():
                shutil.copyfile(local / filename, dest)
            else:
                url = f"https://static.crates.io/crates/{crate}/{filename}"
                time.sleep(.25)
                try:
                    with urllib.request.urlopen(url,timeout=15) as response:
                        data = response.read(32<<20)
                    require(sources.sha(data)==p["checksum"],f"bad checksum {filename}")
                    dest.write_bytes(data)
                except OSError as err:
                    print("Skipped",filename,err,flush=True)
                    failures += 1
                    if failures >= 12 or getattr(err,"code",0)==429:
                        break
                    continue
        require(digest(dest)==p["checksum"], "cache mismatch")
    print("Available",len(list(cache.glob("*.crate"))),"of",len(pkgs),flush=True)


def collect(root, repo, cache):
    collector = Collector(400_000_000,20,42)
    lock = sources.snapshot(repo,collector)
    sources.crates(lock,cache,collector)
    held = {m["family"] for m in map(json.loads,Path("data/scaling-v1/corpus/provenance.jsonl")
                                     .read_bytes().splitlines()) if m["split"]=="validation"}
    train = {m["family"] for m,_ in collector.docs["train","crates"]}
    require(not train & held, "prior validation family would leak")
    with (root/"rust.jsonl").open("x") as stream:
        for docs in collector.docs.values():
            for info, raw in docs:
                print(json.dumps(dict(info,text=raw.decode("utf8",errors="replace"))),file=stream)
    print(collector.inventory,collector.sizes,collector.excluded)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--repo",type=Path,default=Path.home()/"code/router")
    args=parser.parse_args()
    cache=args.root/"crates"
    fetch(args.repo,cache)
    collect(args.root,args.repo,cache)
