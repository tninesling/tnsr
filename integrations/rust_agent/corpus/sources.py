"""Read committed Router files, locked crates.io archives and opt-in text."""

import hashlib
import json
import re
import subprocess
import tarfile
import tomllib
from collections import defaultdict
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from ..contracts import ROUTER_SPLIT, VERSION, digest, require

REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"
ROUTER = "github.com/apollographql/router"
MAX_FILE = 512 * 1024


def sha(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(repo, collector):
    split = json.loads(ROUTER_SPLIT.read_bytes())
    revision = split["train_revision"]
    require(split["version"] == VERSION and split["repository"] == "apollographql/router"
            and re.fullmatch("[0-9a-f]{40}", revision), "invalid Router split")

    def git(*args):
        return subprocess.check_output([
            "git", "--no-lazy-fetch", "--no-replace-objects", "-C", str(repo), *args
        ])

    def blob(path):
        return git("cat-file", "blob", f"{revision}:{path}")

    lock = blob("Cargo.lock")
    collector.inventory.update(router_revision=revision, lock_sha256=sha(lock))
    tree = git("ls-tree", "-rlz", revision, "--", "apollo-router", "apollo-federation")
    licenses = {}
    for root in ("apollo-router", "apollo-federation"):
        package = tomllib.loads(blob(f"{root}/Cargo.toml").decode())["package"]
        licenses[root] = dict(license=package["license"], license_sha256=sha(blob(f"{root}/LICENSE")))
    # Prefer Router proper when the per-source pilot budget is small.
    for record in sorted(tree.rstrip(b"\0").split(b"\0"), key=lambda r: b"\tapollo-router/" not in r):
        if collector.full("router", "train"):
            break
        header, path = record.decode().split("\t", 1)
        mode, kind, oid, size = header.split()
        if kind != "blob" or not mode.startswith("100") or not path.endswith(".rs"):
            continue
        if not collector.fits("router", "train", int(size)):
            continue
        collector.add("router", ROUTER, path, git("cat-file", "blob", oid),
                      revision=revision, git_blob=oid, **licenses[path.split("/")[0]])
    return tomllib.loads(lock.decode())


def reachable(lock):
    """Walk every edge in the lock, including dev and platform-specific dependencies."""
    index = defaultdict(list)
    for pkg in lock["package"]:
        name, version = pkg["name"], pkg["version"]
        index[name].append(pkg)
        index[f"{name} {version}"].append(pkg)
        if "source" in pkg:
            index[f"{name} {version} ({pkg['source']})"].append(pkg)
    pending = ["apollo-router"]
    seen = set()
    while pending:
        key = pending.pop()
        require(len(index[key]) == 1, f"missing or ambiguous dependency {key}")
        pkg = index[key][0]
        identity = (pkg["name"], pkg["version"], pkg.get("source"))
        if identity not in seen:
            seen.add(identity)
            yield pkg
            pending.extend(pkg.get("dependencies", []))


def crate_family(package):
    url = urlsplit(package.get("repository", ""))
    parts = url.path.strip("/").lower().removesuffix(".git").split("/")
    if url.hostname and len(parts) >= 2:
        return "/".join([url.hostname.lower(), *parts[:2]])
    return "crate/" + package["name"].lower().replace("_", "-")


def crate_families(packages):
    """Unify repository moves across crate versions and multiple crates per repository."""
    parent = {}

    def find(key):
        while key in parent:
            key = parent[key]
        return key

    for package in packages:
        name = "crate/" + package["name"].lower().replace("_", "-")
        left, right = find(name), find(crate_family(package))
        if left != right:
            # Prefer a canonical repository to a crate name for provenance.
            if (left.startswith("crate/"), left) < (right.startswith("crate/"), right):
                left, right = right, left
            parent[left] = right
    return [find(crate_family(package)) for package in packages]


def crates(lock, cache, collector):
    inventory = collector.inventory
    reachable_pkgs = list(reachable(lock))
    locked = sorted((pkg for pkg in reachable_pkgs if pkg.get("source") == REGISTRY),
                    key=lambda p: (p["name"], p["version"]))
    inventory.update(reachable=len(reachable_pkgs), registry=len(locked), cached=0)
    cached = []
    for pkg in locked:
        name, version = pkg["name"], pkg["version"]
        root = f"{name}-{version}"
        require(re.fullmatch(r"[\w.+-]+", root), "invalid crate name or version")
        path = cache / f"{root}.crate"
        if not path.is_file():
            continue
        inventory["cached"] += 1
        require(digest(path) == pkg["checksum"], f"checksum mismatch for {root}")
        with tarfile.open(path, "r:gz") as archive:
            manifest = archive.getmember(f"{root}/Cargo.toml")
            require(manifest.isfile() and manifest.size <= MAX_FILE, f"invalid metadata for {root}")
            package = tomllib.loads(archive.extractfile(manifest).read().decode())["package"]
            require(package["name"] == name and package["version"] == version,
                    f"unexpected crate metadata for {root}")
            cached.append((path, package, pkg["checksum"]))

    families = crate_families([package for _, package, _ in cached])
    for (path, package, checksum), family in zip(cached, families):
        name, version = package["name"], package["version"]
        root = f"{name}-{version}"
        if (family == ROUTER or crate_family(package).endswith("/router")
                or name in ("apollo-router", "apollo-federation")):
            collector.reject("crates", "router_mirror")
            continue
        license_id = package.get("license")
        if not license_id:
            collector.reject("crates", "missing_license")
            continue
        split = collector.split(family)
        if collector.full("crates", split):
            continue
        with tarfile.open(path, "r:gz") as archive:
            for member in sorted(archive, key=lambda m: m.name):
                if collector.full("crates", split):
                    break
                rel = PurePosixPath(member.name)
                if not (member.isfile() and member.name.startswith(root + "/")
                        and ".." not in rel.parts and rel.suffix == ".rs"):
                    continue
                if collector.fits("crates", split, member.size):
                    collector.add("crates", family, member.name, archive.extractfile(member).read(),
                                  crate=name, crate_version=version, license=license_id,
                                  archive_sha256=checksum)


def local_text(manifest, repo, collector):
    obj = json.loads(manifest.read_bytes())
    require(obj["version"] == VERSION, "invalid text manifest version")
    collector.inventory["text_manifest_sha256"] = digest(manifest)
    base = manifest.resolve().parent
    for entry in obj["files"]:
        source, family = entry["source"], entry["family"].lower().strip("/")
        require(source in ("english", "cs") and entry["license"].strip()
                and entry["permitted_use"] == "local-training", "invalid text source or license")
        require(re.fullmatch(r"[\w./-]+", family) and "apollographql/router" not in family
                and not family.endswith("/router"), "invalid or excluded family")
        rel = Path(entry["path"])
        path = (base / rel).resolve()
        require(not rel.is_absolute() and path.is_relative_to(base) and not path.is_relative_to(repo)
                and path.suffix in (".txt", ".md"), "invalid local text path")
        if collector.fits(source, collector.split(family), path.stat().st_size):
            raw = path.read_bytes()
            require(sha(raw) == entry["sha256"], f"digest mismatch for {rel}")
            collector.add(source, family, str(rel), raw, license=entry["license"])
