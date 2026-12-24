"""Shared checkpoint inspection for Rust LM evaluation and training studies."""
import json
import math

from .contracts import digest, require
from .rl.checkpoint import archive, header, model_hash, native, weights


def model_digest(path):
    """Preserve historical weight hashes and verify the full native generation."""
    return model_hash(archive(path)) if native(path) else digest(weights(path))


def parts(path, *, training=False):
    """Validate the study's dense FP32 generation and expose logical records.

    Legacy consumers that require optimizer config used a separate step
    field. Native optimizer tensors belong to the step recorded in state.json.
    """
    hashes = archive(path)
    descriptor = json.loads((path / "checkpoint.json").read_bytes())
    require(descriptor["application"] == "rust-lm" and
            (not training or descriptor["kind"] == "training"),
            "expected Rust LM training checkpoint" if training else "expected Rust LM checkpoint")
    config = json.loads((path / "config.json").read_bytes())
    state = json.loads((path / "state.json").read_bytes())
    result = {}
    for name in (["model", "optimizer"] if training else ["model"]):
        filename = name + ".safetensors"
        with (path / filename).open("rb") as stream:
            tensors = header(stream)
        layout = descriptor[name]
        groups = layout["groups"]
        require(groups.keys() == tensors.keys() and not layout.get("aliases")
                and all(t["dtype"] == "F32" for t in tensors.values()),
                f"invalid {name} groups or dtype")
        records = [dict(name=k, shape=t["shape"], count=math.prod(t["shape"]),
                        offset=t["data_offsets"][0] // 4, group=groups[k])
                   for k, t in tensors.items()]
        result[name] = dict(config=config if name == "model" else {"step": state["step"]},
                            tensors=records, manifest=hashes["checkpoint.json"],
                            weights=hashes[filename])
    return result


def model_layout(path):
    if native(path):
        return parts(path)["model"]
    return json.loads((path / "model/manifest.json").read_bytes())
