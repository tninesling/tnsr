"""NumPy FP32 interchange for the Forty-Five worker and standalone ONNX export."""
import hashlib
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tnsr_bundle import (MODEL, OPTIMIZER, SCHEMA, _digest, _json, _native, publish, weights_path)

APPLICATION = "forty-five-ppo"


def _arrays(data, records):
    import numpy as np
    if not np.isfinite(data).all():
        raise ValueError("nonfinite weights")
    cursor, arrays, groups = 0, {}, {}
    for name, shape, begin, end, group in records:
        if not name or name in arrays or group not in ("policy", "value"):
            raise ValueError(f"{name}: duplicate tensor or unknown group")
        if (any(type(x) is not int or x <= 0 for x in shape)
                or begin != cursor or end - begin != math.prod(shape) or end > data.size):
            raise ValueError(f"{name}: invalid offset, count or shape")
        arrays[name] = data[begin:end].reshape(shape)
        groups[name] = group
        cursor = end
    if not arrays or cursor != data.size:
        raise ValueError("empty or unclaimed weights")
    return arrays, groups


def _legacy(directory):
    import numpy as np
    if any(os.path.lexists(directory / name) for name in ("optimizer", "checkpoint.sha256")):
        digest = hashlib.sha256()
        for name in ("manifest.json", "weights.f32", "optimizer/manifest.json", "optimizer/weights.f32"):
            data = (directory / name).read_bytes()
            digest.update(len(data).to_bytes(8, "little"))
            digest.update(data)
        if digest.hexdigest() != (directory / "checkpoint.sha256").read_text():
            raise ValueError("legacy PPO checksum mismatch")
    manifest = _json((directory / "manifest.json").read_bytes())
    if (manifest["version"] != 1 or manifest["dtype"] != "f32-le"
            or manifest["data_file"] != "weights.f32"):
        raise ValueError("unsupported legacy PPO archive")
    records = ((t["name"], t["shape"], t["offset"], t["offset"] + t["count"], t["group"])
               for t in manifest["tensors"])
    return manifest["config"], *_arrays(np.fromfile(directory / "weights.f32", dtype="<f4"), records)


def _tensors(data, layout):
    import numpy as np
    size = int.from_bytes(data[:8], "little")
    if not 0 < size <= min(100_000_000, len(data) - 8) or data[8:9] != b"{":
        raise ValueError("invalid Safetensors header")
    tensors = _json(data[8:8 + size])
    groups = layout["groups"]
    if tensors.keys() != groups.keys() or layout.get("aliases"):
        raise ValueError("unexpected PPO aliases or group mapping")
    records = []
    for name, tensor in tensors.items():
        begin, end = tensor["data_offsets"]
        if tensor["dtype"] != "F32" or any(type(i) is not int or i % 4 for i in (begin, end)):
            raise ValueError(f"{name}: invalid FP32 storage")
        records.append((name, tensor["shape"], begin // 4, end // 4, groups[name]))
    return _arrays(np.frombuffer(data, dtype="<f4", offset=8 + size),
                   sorted(records, key=lambda t: t[2]))


def load_weights(directory):
    """Return config, named NumPy arrays and groups after verifying all payloads."""
    if not _native(directory):
        return _legacy(directory)
    if any(p.is_symlink() or not p.is_file() for p in directory.iterdir()):
        raise ValueError("expected regular checkpoint files")
    descriptor = (directory / "checkpoint.json").read_bytes()
    if _digest(descriptor) != (directory / "checkpoint.sha256").read_text():
        raise ValueError("checkpoint descriptor checksum mismatch")
    info = _json(descriptor)
    training = info["kind"] == "training"
    if (info["schema"] != SCHEMA or info["application"] != APPLICATION
            or info["kind"] not in ("training", "weights") or training != ("optimizer" in info)):
        raise ValueError("unsupported PPO checkpoint")
    required = {MODEL, "config.json"}
    if training:
        required.update((OPTIMIZER, "state.json"))
    elif "state.json" in info["files"]:
        required.add("state.json")
    if (info["files"].keys() != required or
            {p.name for p in directory.iterdir()} != required | {"checkpoint.json", "checkpoint.sha256"}):
        raise ValueError("unexpected checkpoint files")

    def read(name):
        data = (directory / name).read_bytes()
        if info["files"][name] != dict(length=len(data), sha256=_digest(data)):
            raise ValueError(f"{name}: checksum mismatch")
        return data

    config = _json(read("config.json"))
    weights, groups = _tensors(read(MODEL), info["model"])
    if "state.json" in required:
        _json(read("state.json"))
    if training:
        moments, labels = _tensors(read(OPTIMIZER), info["optimizer"])
        expected = {f"{prefix}.{name}": group for prefix in ("first", "second")
                    for name, group in groups.items()}
        if labels != expected or any(t.shape != weights[k.split(".", 1)[1]].shape
                                     or (k.startswith("second.") and (t < 0).any())
                                     for k, t in moments.items()):
            raise ValueError("invalid PPO moments")
    return config, weights, groups


def save_weights(directory, config, arrays, groups):
    """Publish a weights-only bundle, with row-major little-endian FP32 tensors."""
    if set(groups.values()) - {"policy", "value"}:
        raise ValueError("unknown PPO group")
    shapes = {name: arrays[name].shape for name in sorted(arrays)}
    publish(directory, APPLICATION, config, shapes, groups, arrays.__getitem__)
