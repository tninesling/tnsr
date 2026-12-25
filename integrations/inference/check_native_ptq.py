"""Verify a native GGUF export against model.safetensors using llama.cpp's gguf.

python integrations/inference/check_native_ptq.py SOURCE_BUNDLE EXPORTED.gguf --format q4_0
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


def check(bundle, exported, format_name):
    source = bundle / "model.safetensors"
    reader = gguf.GGUFReader(exported)
    arch = reader.fields.get("general.architecture")
    if arch is None or arch.contents() != "tnsr":
        raise ValueError("expected general.architecture=tnsr")
    tensors = {t.name: t for t in reader.tensors}
    if not tensors or len(tensors) != len(reader.tensors):
        raise ValueError("empty or duplicate GGUF tensors")

    encodings = Counter()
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
            kind = FORMATS[format_name] if pack else F32
            if tensor.tensor_type != kind:
                raise ValueError(f"{name}: expected {kind.name}, got {tensor.tensor_type.name}")
            encodings[kind.name] += 1
            elements += math.prod(shape)
            payload_bytes += tensor.n_bytes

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
                    maximum = max(maximum, float(np.max(np.abs(error))))
                    squared += float(np.sum(error * error))

    return dict(format=format_name, tensors=len(tensors), encodings=dict(encodings),
                elements=elements, quantized_elements=packed_elements,
                source_bytes=source.stat().st_size, gguf_bytes=exported.stat().st_size,
                source_payload_bytes=4 * elements, gguf_payload_bytes=payload_bytes,
                exact_reference_bytes=True, quantization_max_abs=maximum,
                quantization_rmse=math.sqrt(squared / packed_elements) if packed_elements else 0.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_bundle", type=Path)
    parser.add_argument("exported", type=Path)
    parser.add_argument("--format", choices=FORMATS, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.source_bundle, args.exported, args.format),
                     sort_keys=True, allow_nan=False))
