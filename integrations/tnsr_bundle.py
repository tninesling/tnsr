"""Shared native FP32 Safetensors publication for Python fixture producers."""
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

MODEL = "model.safetensors"
OPTIMIZER = "optimizer.safetensors"
SCHEMA = "tnsr.safetensors.v1"


def _json(data):
    def unique(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("duplicate JSON key")
        return result

    def invalid(value):
        raise ValueError(f"invalid JSON number {value}")

    return json.loads(data.decode("utf-8"), object_pairs_hook=unique, parse_constant=invalid)


def _encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _native(directory):
    return any(os.path.lexists(directory / name) for name in ("checkpoint.json", MODEL, OPTIMIZER))


def weights_path(directory):
    return directory / (MODEL if _native(directory) else "weights.f32")


def _sync(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(source, target):
    # rename(2) alone can replace an empty directory created by a racing writer.
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(source), os.fsencode(target)
    if sys.platform.startswith("linux"):
        result = libc.renameat2(-100, src, -100, dst, 1)  # RENAME_NOREPLACE
    elif sys.platform == "darwin":
        result = libc.renamex_np(src, dst, 4)  # RENAME_EXCL
    else:
        raise OSError("atomic directory publication unavailable")
    if result:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), target)


def _file(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return dict(length=path.stat().st_size, sha256=hasher.hexdigest())


def inspect_weights(path, application):
    """Verify a weights-only archive without holding a full copy in memory."""
    if ({p.name for p in path.iterdir()} != {MODEL, "config.json", "checkpoint.json", "checkpoint.sha256"}
            or any(p.is_symlink() or not p.is_file() for p in path.iterdir())):
        raise ValueError("unexpected or mixed checkpoint files")
    descriptor = (path / "checkpoint.json").read_bytes()
    if (path / "checkpoint.sha256").read_bytes() != _digest(descriptor).encode():
        raise ValueError("checkpoint descriptor checksum mismatch")
    info = _json(descriptor)
    if (info["schema"] != SCHEMA or info["application"] != application or info["kind"] != "weights"
            or "optimizer" in info or info["model"].get("aliases")
            or info["files"] != {k: _file(path / k) for k in (MODEL, "config.json")}):
        raise ValueError("wrong checkpoint schema, kind or payload checksum")
    with (path / MODEL).open("rb") as stream:
        n = int.from_bytes(stream.read(8), "little")
        if not 0 < n <= 100_000_000:
            raise ValueError("invalid Safetensors header size")
        raw = stream.read(n)
        if len(raw) != n or not raw.startswith(b"{"):
            raise ValueError("invalid Safetensors header")
    header = _json(raw)
    groups = info["model"]["groups"]
    if not header or groups.keys() != header.keys():
        raise ValueError("wrong tensor names or groups")
    end = 0
    for name, record in sorted(header.items(), key=lambda t: t[1]["data_offsets"]):
        begin, stop = record["data_offsets"]
        shape = record["shape"]
        if (not name or not groups[name] or record["dtype"] != "F32"
                or type(begin) is not int or type(stop) is not int or begin != end
                or any(type(d) is not int or d < 1 for d in shape)
                or stop - begin != 4 * math.prod(shape)):
            raise ValueError(f"invalid tensor {name}")
        end = stop
    if end + n + 8 != (path / MODEL).stat().st_size:
        raise ValueError("unmapped tensor bytes")
    return info, _json((path / "config.json").read_bytes()), header, 8 + n


def publish(directory, application, config, shapes, groups, value, *, preserve_order=False):
    """Stream each named tensor to a fresh, verified and synced generation."""
    import numpy as np
    if os.path.lexists(directory):
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".tnsr-", suffix=".tmp", dir=directory.parent))
    try:
        header, end = {}, 0
        for name, shape in shapes.items():
            stop = end + 4 * math.prod(shape)
            header[name] = dict(dtype="F32", shape=shape, data_offsets=[end, stop])
            end = stop
        encoded = _encode(header)
        encoded += b" " * (-len(encoded) % 8)
        with (stage / MODEL).open("xb") as stream:
            stream.write(len(encoded).to_bytes(8, "little") + encoded)
            for name, shape in shapes.items():
                array = value(name)
                if (not name or name == "__metadata__" or array.dtype != np.dtype("<f4")
                        or array.shape != tuple(shape) or not np.isfinite(array).all()):
                    raise ValueError(f"{name}: expected finite FP32 weights matching shape")
                stream.write(memoryview(np.ascontiguousarray(array)).cast("B"))
            stream.flush()
            os.fsync(stream.fileno())

        def write(name, payload):
            with (stage / name).open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())

        write("config.json", _encode(config))
        files = {name: _file(stage / name) for name in (MODEL, "config.json")}
        model = dict(groups=groups)
        if preserve_order:
            model["order"] = list(shapes)
        descriptor = _encode(dict(schema=SCHEMA, application=application, kind="weights",
                                  model=model, files=files))
        write("checkpoint.json", descriptor)
        write("checkpoint.sha256", _digest(descriptor).encode())
        inspect_weights(stage, application)
        _sync(stage)
        _publish(stage, directory)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    _sync(directory.parent)


def benchmark_archive(path):
    """Logical flat qualification order is independent of Safetensors byte order."""
    if not _native(path):
        manifest = _json((path / "manifest.json").read_bytes())
        if "header_bytes" in manifest or "offsets" in manifest:
            raise ValueError("unexpected legacy archive fields")
        return manifest
    info, config, header, offset = inspect_weights(path, "transformer-bench")
    model = info["model"]
    order = model.get("order", [])
    if len(order) != len(header) or set(order) != header.keys():
        raise ValueError("missing or invalid benchmark parameter order")
    records, cursor = [], 0
    for name in order:
        shape = header[name]["shape"]
        count = math.prod(shape)
        records.append(dict(name=name, shape=shape, offset=cursor, count=count,
                            group=model["groups"][name]))
        cursor += count
    return dict(version=1, dtype="f32-le", data_file=MODEL, config=config, tensors=records,
                header_bytes=offset, offsets={k: v["data_offsets"][0] // 4 for k, v in header.items()})
