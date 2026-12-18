"""Build a local, file-disjoint Rust corpus without downloading or running code."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tomllib


def sources(registry):
    for directory in ("src", "tests", "examples", "benches"):
        for path in sorted(Path(directory).rglob("*.rs")):
            yield path, "tnsr", "workspace", str(path)

    # Use one cached release per crate so patch releases do not land in
    # different splits. Only read source under crates.io package directories.
    releases = {}
    for manifest in sorted(registry.glob("index.crates.io-*/*/Cargo.toml")):
        if len(manifest.relative_to(registry).parts) != 3:
            continue
        package = tomllib.loads(manifest.read_text()).get("package", {})
        license_id = package.get("license", "")
        if license_id not in {"MIT", "Apache-2.0", "MIT OR Apache-2.0", "Apache-2.0 OR MIT",
                              "MIT/Apache-2.0", "Apache-2.0/MIT"}:
            continue
        version = package["version"]
        if not re.fullmatch(r"\d+\.\d+\.\d+", version):
            continue
        name = package["name"]
        key = tuple(map(int, version.split(".")))
        if name not in releases or key > releases[name][0]:
            releases[name] = key, manifest.parent, license_id
    for name, (_, root, license_id) in sorted(releases.items()):
        for path in sorted((root / "src").rglob("*.rs")):
            yield path, name, license_id, str(path.relative_to(root.parent))


def prepare(output, registry):
    output.mkdir(parents=True, exist_ok=False)
    seen = set()
    stats = {split: [0, 0] for split in ("train", "valid", "test")}
    with (output / "manifest.jsonl").open("w") as manifest:
        for path, package, license_id, label in sources(registry):
            if path.is_symlink() or not 512 <= path.stat().st_size <= 512_000:
                continue
            data = path.read_bytes()
            if b"\0" in data or b"generated" in data[:300].lower():
                continue
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            # Hold out entire dependencies, and whole files for the target project.
            group = label if package == "tnsr" else package
            bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
            split = "test" if bucket < 4 else "valid" if bucket < 8 else "train"
            with (output / f"{split}.bin").open("ab") as f:
                f.write(data + b"\0")
            stats[split][0] += 1
            stats[split][1] += len(data)
            print(json.dumps(dict(source=label, license=license_id, bytes=len(data),
                                  split=split, sha256=digest)), file=manifest)
    for split, (files, size) in stats.items():
        print(f"{split}: {files} files, {size:,} bytes")
        if not files:
            raise ValueError(f"empty {split} split")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--registry", type=Path, default=Path.home() / ".cargo/registry/src")
    args = parser.parse_args()
    prepare(args.output, args.registry)
