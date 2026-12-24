"""Explicitly populate or verify a pinned local fixture. Never called by the server."""
from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
import os
import shutil
import tempfile
from urllib.request import urlopen

SMOL = "HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac"
CODER = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/13fb94bfda8c8cf22497dc57b78f391a9acb426a"
HF = "Qwen/Qwen2.5-Coder-7B-Instruct/resolve/c03e6d358207e414f1eca0bb1891e29f1db0e242"
PINS = {
    "smol": {
        "config.json": (SMOL, "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a"),
        "model.safetensors": (SMOL, "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"),
        "tokenizer_config.json": (SMOL, "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df"),
        "tokenizer.json": (SMOL, "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"),
    },
    "qwen": {
        "tokenizer_config.json": (HF, "959e7f1d9a1b7641a6d6ce05ca97b75c7894fcb66cbe5a040406458fb1128ee4"),
        "tokenizer.json": (HF, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
        "qwen.gguf": (CODER, "509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c"),
    },
}


def verify(path, expected):
    with path.open("rb") as reader:
        if file_digest(reader, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


def fetch(model, root, offline):
    if not offline:
        root.mkdir(exist_ok=True, parents=True)
    for name, (pin, digest) in PINS[model].items():
        target = root / name
        if offline or target.exists():
            verify(target, digest)
            continue
        remote = "qwen2.5-coder-7b-instruct-q4_k_m.gguf" if name == "qwen.gguf" else name
        with tempfile.TemporaryDirectory(dir=root) as stage:
            path = Path(stage) / name
            with urlopen(f"https://huggingface.co/{pin}/{remote}", timeout=180) as response:
                with path.open("xb") as out:
                    shutil.copyfileobj(response, out, 1024 * 1024)
            verify(path, digest)
            os.link(path, target)  # fail if another process installed this file
    print(f"Verified {model} in {root}")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=PINS)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    fetch(args.model, args.directory, args.offline)
