"""Verify a native GGUF export against model.safetensors using llama.cpp's gguf.

python integrations/inference/check_native_ptq.py SOURCE_BUNDLE EXPORTED.gguf --format q4_0 --embedding-format q8_0
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import gguf
import numpy as np
from safetensors import safe_open


F32 = gguf.GGMLQuantizationType.F32
FORMATS = {"f32": F32, "q8_0": gguf.GGMLQuantizationType.Q8_0,
           "q4_0": gguf.GGMLQuantizationType.Q4_0}


def check(bundle, exported, format_name=None, embedding_format=None):
    if format_name is None:
        checkpoint = json.loads((bundle / "checkpoint.json").read_bytes())
        if checkpoint["application"] == "rust-qat":
            policy = json.loads((bundle / "state.json").read_bytes())["qat"]["policy"]
            format_name = policy["matrices"]
            if embedding_format is None:
                embedding_format = policy["embedding"]
        else:
            format_name = "q8_0"
    if embedding_format is None:
        embedding_format = format_name
    if format_name not in FORMATS or embedding_format not in FORMATS:
        raise ValueError("invalid native weight policy")
    source = bundle / "model.safetensors"
    reader = gguf.GGUFReader(exported)
    arch = reader.fields.get("general.architecture")
    if arch is None or arch.contents() != "tnsr":
        raise ValueError("expected general.architecture=tnsr")
    version = 1 if format_name == embedding_format else 2
    expected = {"tnsr.version": version, "tnsr.format": format_name}
    if version == 2:
        expected["tnsr.embedding_format"] = embedding_format
    elif "tnsr.embedding_format" in reader.fields:
        raise ValueError("unexpected embedding format in v1")
    for key, value in expected.items():
        if key not in reader.fields or reader.fields[key].contents() != value:
            raise ValueError(f"expected {key}={value}")
    tensors = {t.name: t for t in reader.tensors}
    if not tensors or len(tensors) != len(reader.tensors):
        raise ValueError("empty or duplicate GGUF tensors")

    encodings = Counter()
    fallback_bytes = Counter()
    by_format = {}
    elements = packed_elements = payload_bytes = 0
    maximum = squared = 0.0
    with safe_open(source, framework="numpy") as model:
        names = set(model.keys())
        if names != tensors.keys():
            raise ValueError(f"missing {sorted(names - tensors.keys())}, "
                             f"unexpected {sorted(tensors.keys() - names)}")

        for name, tensor in tensors.items():
            view = model.get_slice(name)
            shape = tuple(view.get_shape())
            if view.get_dtype() != "F32" or not shape or 0 in shape:
                raise ValueError(f"{name}: expected nonempty FP32 source")
            # GGUF descriptors store the innermost dimension first. Reader
            # data and Safetensors slices are already in the same row order.
            if tuple(tensor.shape[::-1]) != shape:
                raise ValueError(f"{name}: expected {shape}, got {tuple(tensor.shape[::-1])}")
            pack = len(shape) == 2 and shape[1] % 32 == 0
            requested = embedding_format if name == "token.weight" else format_name
            actual_format = requested if pack else "f32"
            if requested != actual_format and len(shape) == 2:
                fallback_bytes[requested] += int(tensor.n_bytes)
            kind = FORMATS[actual_format]
            if tensor.tensor_type != kind:
                raise ValueError(f"{name}: expected {kind.name}, got {tensor.tensor_type.name}")
            encodings[kind.name] += 1
            elements += math.prod(shape)
            payload_bytes += int(tensor.n_bytes)
            stats = by_format.setdefault(actual_format, dict(
                tensors=0, elements=0, payload_bytes=0, squared=0.0, max_abs=0.0))
            stats["tensors"] += 1
            stats["elements"] += math.prod(shape)
            stats["payload_bytes"] += int(tensor.n_bytes)

            # Bound temporary arrays to roughly one million source elements,
            # keeping complete rows and never materializing a large embedding.
            rows = max(1, (1 << 20) // math.prod(shape[1:]))
            for start in range(0, shape[0], rows):
                end = min(start + rows, shape[0])
                weights = view[start:end]
                if not np.isfinite(weights).all():
                    raise ValueError(f"{name}[{start}:{end}]: nonfinite weight")
                expected = gguf.quants.quantize(weights, kind)
                actual = tensor.data[start:end]
                # Include FP16 scales, packed codes and signed zeros in the comparison.
                if not np.array_equal(expected.view(np.uint8), actual.view(np.uint8)):
                    raise ValueError(f"{name}[{start}:{end}]: {kind.name} byte mismatch")
                if kind != F32:
                    decoded = gguf.quants.dequantize(actual, kind)
                    error = decoded.astype(np.float64) - weights
                    if not np.isfinite(error).all():
                        raise ValueError(f"{name}[{start}:{end}]: nonfinite decoded weight")
                    packed_elements += error.size
                    peak = float(np.max(np.abs(error)))
                    total = float(np.sum(error * error))
                    stats["squared"] += total
                    stats["max_abs"] = max(stats["max_abs"], peak)
                    maximum = max(maximum, peak)
                    squared += total

    for stats in by_format.values():
        stats["rmse"] = math.sqrt(stats.pop("squared") / stats["elements"])
    return dict(format=format_name, embedding_format=embedding_format,
                by_format=by_format, fallback_bytes_by_format=dict(fallback_bytes),
                fp32_fallback_bytes=sum(fallback_bytes.values()),
                tensors=len(tensors), encodings=dict(encodings),
                elements=elements, quantized_elements=packed_elements,
                source_bytes=source.stat().st_size, gguf_bytes=exported.stat().st_size,
                source_payload_bytes=4 * elements, gguf_payload_bytes=payload_bytes,
                exact_reference_bytes=True, quantization_max_abs=maximum,
                quantization_rmse=math.sqrt(squared / packed_elements) if packed_elements else 0.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_bundle", type=Path)
    parser.add_argument("exported", type=Path)
    parser.add_argument("--format", choices=FORMATS,
                        help="Default to the rust-qat policy or uniform q8_0")
    parser.add_argument("--embedding-format", choices=FORMATS,
                        help="Override only the tied embedding")
    args = parser.parse_args()
    print(json.dumps(check(args.source_bundle, args.exported, args.format, args.embedding_format),
                     sort_keys=True, allow_nan=False))
