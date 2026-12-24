"""Read pinned registry archives as data only. No crate is installed or executed."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tomllib

from ..contracts import digest, require
from ..apollo.deps_inventory import BINDING, PLATFORM
from ..corpus.sources import REGISTRY, sha

# Pin to packages actually referenced in the screened workspaces' root locks.
EXTRAS = set("""
image gif png jpeg-decoder weezl tiff gif-dispose image-webp imageproc ravif
rustybuzz font-types ttf-parser fontdb read-fonts skrifa tiny-skia kurbo
cosmic-text xml-rs roxmltree quick-xml zip tar bigdecimal chrono-tz vte
num-traits num-complex num-bigint num-rational nalgebra-glm approx
arrow2 parquet2 parquet-format-safe object_store sqlparser asynchronous-codec
rustix rayon-core walkdir async-lock async-channel event-listener compact_str
bincode borsh borsh-derive ciborium postcard rmp-serde serde_yaml serde_path_to_error
libloading memmap2 portable-atomic smallvec zerocopy zerocopy-derive
heapless hash32 indexmap lru linked-hash-map utf8parse nom chumsky pest
pest_generator snailquote xmlparser cssparser markdown pulldown-cmark
comrak unicode-width icu_collections icu_provider litemap tinystr zerovec
yoke futures-lite concurrent-queue async-io async-executor polling flume
async-trait tokio-util pin-project-lite anyhow miette ariadne snafu
tracing-subscriber env_logger tracing-log backtrace addr2line object gimli
wasmparser wasm-encoder wast wat wit-parser wit-component regalloc2
cranelift-codegen cranelift-frontend cranelift-entity cranelift-isle
syntect tree-sitter-highlight clap_complete clap_builder clap_derive
proptest predicates assert_cmd tempfile notify-debouncer-mini insta snapbox
criterion divan criterion-plot smithay-client-toolkit calloop guillotiere
""".split())


def lock_records(wave):
    records = {}
    for repo, pin in json.loads((wave/"pins.json").read_bytes()).items():
        require(re.fullmatch(r'[a-zA-Z0-9_-][a-zA-Z0-9_.-]*/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*',repo),
                "invalid GitHub repository identity")
        src = wave/"archives"/(repo.split("/")[1]+".tar.gz")
        require(digest(src) == pin["sha256"], "modified source archive")
        paths = {repo.split("/")[1]+"-"+ref+"/Cargo.lock"
                 for ref in ("HEAD", pin.get("revision", "HEAD"))}
        with tarfile.open(src, "r|gz") as tf:
            for m in tf:
                if m.name not in paths:
                    continue
                require(m.isfile() and m.size < 4_000_000, "invalid lock")
                for pkg in tomllib.loads(tf.extractfile(m).read().decode())["package"]:
                    if pkg.get('source') != REGISTRY:
                        continue
                    name, v = pkg['name'], pkg['version']
                    if not re.fullmatch(r'[a-zA-Z0-9_-]+', name) or not re.fullmatch(r'\d+\.\d+\.\d+',v):
                        continue
                    key = f"{name}-{v}.crate"
                    require(re.fullmatch(r'[a-f0-9]{64}',pkg["checksum"]), "bad lock checksum")
                    row = records.setdefault(key,dict(name=name, version=v, sha256=pkg['checksum'], locks=[]))
                    require(row['sha256']==pkg['checksum'], "conflicting lock checksums")
                    row['locks'].append(repo)
                break
    return records


def inventory(wave, cache, *, more_waves=(), min_locks=None):
    """Rank by distinct workspaces across versions, pin the newest locked stable release."""
    records = {}
    users = {}
    for source in (wave, *more_waves):
        for key, pin in lock_records(source).items():
            row = records.setdefault(key, dict(pin, locks=[]))
            require(row["sha256"] == pin["sha256"], "conflicting lock checksums")
            row["locks"] = sorted(set(row["locks"]).union(pin["locks"]))
            users.setdefault(row["name"], set()).update(pin["locks"])
    newest = {}
    for key,r in records.items():
        if min_locks is None:
            if r["name"] not in EXTRAS and not (cache/key).is_file():
                continue
        else:
            if PLATFORM.match(r["name"]) or BINDING.search(r["name"]):
                continue
            if len(users[r["name"]]) < min_locks:
                continue
            r["workspaces"] = sorted(users[r["name"]])
        version = tuple(map(int,r['version'].split('.')))
        newest[r['name']] = max((version,key),newest.get(r['name'],((),'')))
    return {k: records[k] for _, k in sorted(newest.values())}


def acquire(wave, cache, out, download=False, more_waves=(), min_locks=None, exclude_pins=()):
    require(min_locks is None or min_locks > 0, "min_locks must be positive")
    pins = inventory(wave, cache, more_waves=more_waves, min_locks=min_locks)
    for prior in exclude_pins:
        for key in json.loads(prior.read_bytes()):
            pins.pop(key, None)
    out.mkdir(mode=0o700)
    archives = out/"archives"
    archives.mkdir()
    kept, failures = {}, Counter()
    for key, p in pins.items():
        local = cache/key
        if local.is_file() and local.stat().st_size <= 6_000_000:
            src = local.read_bytes()
        elif download and (min_locks is not None or p["name"] in EXTRAS):
            url = f"https://static.crates.io/crates/{p['name']}/{key}"
            run = subprocess.run(['curl','-fsS','-A','tnsr-local-corpus/1.0','--max-filesize','6000000','--max-time','15',
                                  '--connect-timeout','5',url],capture_output=True)
            if run.returncode:
                failures["download_failed"] += 1
                continue
            src = run.stdout
        else:
            failures["unavailable"] += 1
            continue
        require(sha(src)==p['sha256'], 'registry archive checksum mismatch')
        (archives/key).write_bytes(src)
        kept[key] = p
    (out/"pins.json").write_text(json.dumps(kept,indent=2)+'\n')
    print(len(kept),'archives checked',failures)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('wave','cache','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--more-waves', type=Path, nargs='+', default=[])
    parser.add_argument('--min-locks', type=int)
    parser.add_argument('--exclude-pins', type=Path, nargs='+', default=[])
    acquire(**vars(parser.parse_args()))
