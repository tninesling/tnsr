"""Inventory committed dependency edges, never resolve Cargo or run a build."""
import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import re
import subprocess
import time
import tomllib
import urllib.request

from ..contracts import ROUTER_SPLIT, digest, require
from ..corpus.sources import REGISTRY, reachable, sha

MCP = "eebbacbd0df63931889f03a21ad9ee924ae93b3c"
# Quarterly and then semiannual first-parent samples. Only Apollo crates from
# older locks are considered, not every historic version of every dependency.
DATES = ("2026-09", "2026-06", "2026-03", "2025-12", "2025-09", "2025-06",
         "2025-03", "2024-12", "2024-06", "2023-12", "2023-06", "2022-12")
EXCLUDE = {"apollo-router", "apollo-federation"}
PLATFORM = re.compile(r"^(?:winapi|windows|wasm|wasi|web-sys|js-sys|android|objc|core-foundation|"
                      r"security-framework|fsevent|redox|schannel|mach2|r-efi|wit-bindgen)")
BINDING = re.compile(r"(?:-sys|-src)$|^libfuzzer|^memorable-wordlist$")


def git(repo, *args):
    return subprocess.check_output(["git", "--no-lazy-fetch", "--no-replace-objects",
                                    "-C", repo, *args])


def edges(lock, roots):
    """Shortest workspace distance in Cargo.lock, including dev and target edges."""
    index = defaultdict(list)
    for p in lock["package"]:
        full = p["name"] + " " + p["version"]
        for label in (p["name"], full):
            index[label].append(p)
        if "source" in p:
            index[f"{full} ({p['source']})"].append(p)
    pending = deque((root, 0) for root in roots)
    seen = set()
    while pending:
        edge, depth = pending.popleft()
        require(len(index[edge]) == 1, f"ambiguous or absent edge: {edge}")
        package = index[edge][0]
        identity = package["name"], package["version"], package.get("source")
        if identity in seen:
            continue
        seen.add(identity)
        if package.get("source") == REGISTRY:
            require(re.fullmatch(r"[A-Za-z0-9_-]+", package["name"])
                    and re.fullmatch(r"[A-Za-z0-9_.+-]+", package["version"])
                    and re.fullmatch("[a-f0-9]{64}", package["checksum"]), "invalid registry pin")
            yield package, depth
        pending.extend((dep, depth + 1) for dep in package.get("dependencies", []))


def scopes(repo, revision, roots, lock):
    """Tag paths by their first workspace edge. The lock includes optional features."""
    def manifest(rel):
        return tomllib.loads(git(repo, "cat-file", "blob", revision + ":" + rel).decode())

    workspace = manifest("Cargo.toml")["workspace"]
    starts = defaultdict(set)
    for member in workspace["members"] if len(roots) > 1 else ["apollo-router"]:
        package = manifest(member + "/Cargo.toml")
        name = package["package"]["name"]
        require(name in roots, f"unlocked workspace member {member}")
        tool = member.startswith(("fuzz", "examples", "xtask", "apollo-router-benchmarks"))
        kinds = defaultdict(set)
        for section, kind in [("dependencies", "normal"), ("dev-dependencies", "test"),
                              ("build-dependencies", "build")]:
            for table in [package, *package.get("target", {}).values()]:
                for alias, spec in table.get(section, {}).items():
                    if isinstance(spec, dict) and spec.get("workspace"):
                        spec = workspace["dependencies"][alias]
                    dep = spec.get("package", alias) if isinstance(spec, dict) else alias
                    kinds[dep].add("tool" if tool else kind if table is package else "target")
        for edge in next(p for p in lock["package"] if p["name"] == name and
                         "source" not in p).get("dependencies", []):
            dep = edge.split(" ")[0]
            if dep not in roots:
                for kind in kinds.get(dep, ["unknown"]):
                    starts[kind].add(edge)
    # Crossing another workspace member would incorrectly pull in its dev tools.
    # Start instead from the explicit boundary between workspace and registry.
    result = defaultdict(set)
    for kind, deps in starts.items():
        for p, _ in edges(lock, sorted(deps)):
            result[p["name"], p["version"]].add(kind)
    return result


def workspaces(code):
    rev = json.loads(ROUTER_SPLIT.read_bytes())["train_revision"]
    router = code / "router"
    cutoff = int(git(router, "show", "-s", "--format=%ct", rev))
    mcp = code / "apollo-mcp-server"
    require(int(git(mcp, "show", "-s", "--format=%ct", MCP)) <= cutoff, "late MCP revision")
    yield router, rev
    yield mcp, MCP
    for date in DATES:
        parent = git(router, "rev-list", "--first-parent", "-1",
                     f"--before={date}-01T00:00:00Z", rev).decode().strip()
        require(re.fullmatch("[a-f0-9]{40}", parent), "missing Router history")
        yield router, parent


def inventory(code):
    baseline, result, counts = {}, {}, []
    for i, (repo, revision) in enumerate(workspaces(code)):
        raw = git(repo, "cat-file", "blob", revision + ":Cargo.lock")
        lock = tomllib.loads(raw.decode())
        if not i:
            baseline = {(p["name"], p["version"]): p["checksum"] for p in reachable(lock)
                        if p.get("source") == REGISTRY}
        roots = ([p["name"] for p in lock["package"] if "source" not in p]
                 if i < 2 else ["apollo-router"])
        deps = list(edges(lock, roots))
        usage = scopes(repo, revision, roots, lock) if i < 2 else {}
        extra = 0
        for p, depth in deps:
            name, version, checksum = p["name"], p["version"], p["checksum"]
            key = name, version
            if key in baseline:
                require(baseline[key] == checksum, "baseline checksum conflict")
                continue
            if i >= 2 and not name.startswith("apollo-"):
                continue
            if key in result:
                require(result[key]["checksum"] == checksum, "archive checksum conflict")
                continue
            extra += 1
            reason = ("router_mirror" if name in EXCLUDE else "platform" if PLATFORM.search(name)
                      else "binding_or_table" if BINDING.search(name) else None)
            result[key] = dict(name=name, revision=version, checksum=checksum, lock_repo=repo.name,
                               lock_revision=revision, lock_sha256=sha(raw), depth=depth,
                               scopes=sorted(usage.get(key, ["historical"])), skip=reason)
        counts.append(dict(repo=repo.name, revision=revision, reachable_registry=len(deps),
                           additional=extra))
    return dict(baseline=len(baseline), inventories=counts, packages=list(result.values()))


def filename(p):
    return f"{p['name']}-{p['revision']}.crate"


def locate(p, caches):
    for cache in caches:
        path = cache / filename(p)
        if path.is_file():
            require(digest(path) == p["checksum"], f"checksum mismatch for {path.name}")
            return path
    return None


def priority(p):
    name = p["name"]
    return (not name.startswith("apollo-"), not name.startswith("async-graphql"),
            p["depth"], name)


def download(packages, caches):
    failures = 0
    for p in sorted(packages, key=priority):
        if p["skip"] or locate(p, caches):
            continue
        archive = filename(p)
        url = f"https://static.crates.io/crates/{p['name']}/{archive}"
        time.sleep(0.25)
        try:
            with urllib.request.urlopen(url, timeout=15) as response:
                data = response.read(32 << 20)
        except OSError as err:
            print("Skipped", archive, err, flush=True)
            failures += 1
            if failures >= 12 or getattr(err, "code", 0) == 429:
                break
            continue
        require(sha(data) == p["checksum"], f"bad checksum for {archive}")
        (caches[-1] / archive).write_bytes(data)


def caches(root):
    return [Path.home() / ".cargo/registry/cache/index.crates.io-1949cf8c6b5b557f", root / "crates"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--code", type=Path, default=Path.home() / "code")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    report = inventory(args.code)
    (args.root / "crates").mkdir(parents=True, exist_ok=True)
    (args.root / "inventory.json").write_text(json.dumps(report, indent=2))
    print(report["inventories"], flush=True)
    if args.download:
        download(report["packages"], caches(args.root))
    print("Verified", sum(1 for p in report["packages"] if not p["skip"] and locate(p, caches(args.root))))
