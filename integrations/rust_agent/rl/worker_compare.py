"""Byte-exact GRPO comparisons with opt-in absolute tolerance for FP32 payloads."""
import json
import math
import re
import struct

from ..contracts import require
from .checkpoint import archive, header, model_hash


def read(path):
    return json.loads(path.read_bytes())


def check_atol(atol):
    require(math.isfinite(atol) and 0 <= atol <= 1e-6, "atol must be finite and in [0, 1e-6]")


def _differences(a, b):
    # Compare raw bits (including signed zero), then subtract the FP32 values in FP64.
    try:
        import numpy as np
    except ImportError:
        mismatch, largest = 0, 0.
        for x, y in zip(struct.iter_unpack("<I", a), struct.iter_unpack("<I", b), strict=True):
            mismatch += x != y
        for (x,), (y,) in zip(struct.iter_unpack("<f", a), struct.iter_unpack("<f", b), strict=True):
            require(math.isfinite(x) and math.isfinite(y), "nonfinite checkpoint value")
            largest = max(largest, abs(x-y))
        return mismatch, largest
    x, y = np.frombuffer(a, dtype="<f4"), np.frombuffer(b, dtype="<f4")
    require(np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite checkpoint value")
    return (int(np.count_nonzero(x.view("<u4") != y.view("<u4"))),
            float(np.abs(np.subtract(x, y, dtype=np.float64)).max()))


def tensor_errors(left, right):
    """Compare two payloads under an already matched named tensor manifest."""
    native = left.suffix == ".safetensors"
    tensors, offset = {}, 0
    with (left if native else left/"weights.f32").open("rb") as a, \
            (right if native else right/"weights.f32").open("rb") as b:
        if native:
            metadata = header(a)
            require(metadata == header(b) and all(t["dtype"] == "F32" for t in metadata.values()),
                    "unmatched Safetensors headers")
            specs = [dict(name=name, offset=t["data_offsets"][0]//4,
                          count=math.prod(t["shape"]), shape=t["shape"])
                     for name, t in metadata.items()]
        else:
            manifest = read(left/"manifest.json")
            require(manifest["version"] == 1 and manifest["dtype"] == "f32-le"
                    and manifest["data_file"] == "weights.f32", "unsupported tensor archive")
            specs = manifest["tensors"]
        for spec in specs:
            name, n = spec["name"], spec["count"]
            require(name not in tensors and spec["offset"] == offset and type(n) is int and n > 0
                    and all(type(d) is int and d > 0 for d in spec["shape"])
                    and math.prod(spec["shape"]) == n, "invalid tensor range")
            count, largest = 0, 0.
            remaining = n
            while remaining:
                size = min(remaining, 1 << 20)
                x, y = a.read(size*4), b.read(size*4)
                require(len(x) == len(y) == size*4, "truncated tensor data")
                mismatches, error = _differences(x, y)
                count += mismatches
                largest = max(largest, error)
                remaining -= size
            offset += n
            tensors[name] = dict(mismatches=count, max_abs=largest)
        require(tensors and not a.read(1) and not b.read(1), "unmapped tensor bytes")
    return dict(mismatches=sum(r["mismatches"] for r in tensors.values()),
                max_abs=max(r["max_abs"] for r in tensors.values()), tensors=tensors)


def compare(out, plan, arms, atol, *, rehash):
    check_atol(atol)
    names = ("fresh", "worker")
    previous = dict.fromkeys(names, model_hash(plan["checkpoint"]))
    results = []
    for i, (group, f, w) in enumerate(zip(plan["groups"], arms["fresh"]["requests"],
                                          arms["worker"]["requests"], strict=True), 1):
        step = plan["first_step"] + i*plan["epochs"]
        paths = {name: out/name/f"update-{i:04d}" for name in names}
        normalized = []
        for mode, row in zip(names, (f, w), strict=True):
            path = paths[mode]
            if rehash:
                require(archive(path, True) == row["archive"], "timing and checkpoint digests differ")
            state = read(path/"state.json")
            schedule = state["schedule"]
            require(row["step"] == state["step"] == step and schedule["name"] == "grpo"
                    and state["tokenizer_sha256"] == plan["tokenizer"]
                    and state["dataset_sha256"] == group and state["optimizer"]["cuda"]
                    and not state["optimizer"]["model_only"]
                    and schedule["parent_weights_sha256"] == previous[mode],
                    f"wrong {mode} checkpoint lineage at step {step}")
            # Each parent digest is validated independently. Only that field may
            # differ in the metadata if a previous FP32 update was nonidentical.
            raw = (path/"state.json").read_bytes()
            pattern = rb'("parent_weights_sha256"\s*:\s*")' + previous[mode].encode() + rb'"'
            normalized_state, count = re.subn(pattern, rb'\1<parent>"', raw)
            require(count == 1, "missing or duplicate parent digest")
            normalized.append(normalized_state)
            previous[mode] = model_hash(row["archive"])
        require(normalized[0] == normalized[1], f"step {step} differs in state metadata")
        entry = dict(step=step, identical=f["archive"] == w["archive"])
        require(f["archive"].keys() == w["archive"].keys(), "different checkpoint formats")
        native = "checkpoint.json" in f["archive"]
        if native:
            records = [read(path/"checkpoint.json") for path in paths.values()]
            for record in records:
                record.pop("files")
            require(records[0] == records[1] and f["archive"]["config.json"] == w["archive"]["config.json"],
                    f"step {step} differs in bundle metadata")
        for kind in ("model", "optimizer"):
            if native:
                folder = weights = f"{kind}.safetensors"
            else:
                manifest = f"{kind}/manifest.json"
                require(f["archive"][manifest] == w["archive"][manifest],
                        f"step {step} differs in {manifest}")
                folder, weights = kind, f"{kind}/weights.f32"
            if f["archive"][weights] == w["archive"][weights]:
                entry[kind] = dict(max_abs=0., mismatches=0, tensors={})
            else:
                entry[kind] = tensor_errors(paths["fresh"]/folder, paths["worker"]/folder)
        entry["accepted"] = entry["identical"] or (
            atol > 0 and max(entry[k]["max_abs"] for k in ("model", "optimizer")) <= atol)
        results.append(entry)
    require(len(results) >= 2, "missing benchmark batches")
    return dict(accepted=all(r["accepted"] for r in results), atol=atol,
                identical_checkpoints=all(r["identical"] for r in results), comparisons=results)
