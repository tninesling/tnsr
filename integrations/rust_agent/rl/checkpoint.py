"""Check native bundle identity and keep legacy audit records readable."""
import hashlib
import json
import math
import os
import struct

from ..contracts import digest, require


def _unique(items):
    result = dict(items)
    require(len(items) == len(result), "duplicate checkpoint key")
    return result


def native(path):
    return any(os.path.lexists(path/name) for name in (
        "checkpoint.json", "checkpoint.sha256", "config.json",
        "model.safetensors", "optimizer.safetensors"))


def weights(path):
    return path/("model.safetensors" if native(path) else "model/weights.f32")


def model_hash(archive):
    return archive["model.safetensors" if "checkpoint.json" in archive else "model/weights.f32"]


def archive(path, persistent=False):
    """Recompute payload hashes. Persistent rounds require a complete GRPO generation."""
    if not native(path):
        files = ["state.json", "model/manifest.json", "model/weights.f32"]
        if persistent:
            files.extend(["optimizer/manifest.json", "optimizer/weights.f32"])
        hashes = {name: digest(path/name) for name in files}
        if persistent:
            saved = json.loads((path/"grpo.json").read_bytes(), object_pairs_hook=_unique)
            require(saved == hashes, "GRPO checkpoint checksum mismatch")
        return hashes

    actual = set()
    for entry in path.iterdir():
        require(entry.is_file() and not entry.is_symlink(), "mixed checkpoint layouts")
        actual.add(entry.name)
    raw = (path/"checkpoint.json").read_bytes()
    identity = hashlib.sha256(raw).hexdigest()
    require((path/"checkpoint.sha256").read_bytes() == identity.encode(),
            "descriptor checksum mismatch")
    desc = json.loads(raw, object_pairs_hook=_unique)
    require(desc["schema"] == "tnsr.safetensors.v1"
            and desc["application"] in ("rust-lm", "rust-grpo")
            and desc["kind"] in ("weights", "training"), "incompatible checkpoint")
    training = desc["kind"] == "training"
    require(not persistent or (desc["application"] == "rust-grpo" and training),
            "expected persistent GRPO checkpoint")
    expected = {"state.json", "model.safetensors", "config.json"}
    if training:
        expected.add("optimizer.safetensors")
    require(set(desc["files"]) == expected
            and actual == expected | {"checkpoint.json", "checkpoint.sha256"},
            "unexpected checkpoint payloads")
    hashes = {"checkpoint.json": identity}
    for name, metadata in desc["files"].items():
        hashes[name] = digest(path/name)
        require(metadata == {"length": (path/name).stat().st_size, "sha256": hashes[name]},
                f"{name} checkpoint checksum mismatch")
    return hashes


def header(reader):
    """Validate the dense native subset, returning tensors in byte-offset order."""
    prefix = reader.read(8)
    require(len(prefix) == 8, "missing Safetensors header")
    n, = struct.unpack("<Q", prefix)
    require(0 < n <= 100_000_000, "invalid Safetensors header length")
    raw = reader.read(n)
    require(len(raw) == n and raw.startswith(b"{"), "invalid Safetensors header")
    info = json.loads(raw, object_pairs_hook=_unique)
    info.pop("__metadata__", None)
    end = 0
    ordered = {}
    for name, spec in sorted(info.items(), key=lambda item: item[1]["data_offsets"]):
        start, stop = spec["data_offsets"]
        shape = spec["shape"]
        require(name and spec["dtype"] in ("F32", "U32")
                and type(start) is int and type(stop) is int and start == end
                and isinstance(shape, list) and all(type(d) is int and d >= 0 for d in shape)
                and stop - start == math.prod(shape)*4, "invalid tensor range")
        ordered[name] = spec
        end = stop
    require(ordered and end + reader.tell() == os.fstat(reader.fileno()).st_size,
            "unmapped tensor bytes")
    return ordered


def tensors(path):
    with path.open("rb") as reader:
        info = header(reader)
        return info, memoryview(reader.read())
