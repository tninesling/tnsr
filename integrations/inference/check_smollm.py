"""Compare a local SmolLM2 run against an independent NumPy full-prefix decoder.

Usage: python check_smollm.py MODEL_DIR target/smol.out target/smol.logits
Requires numpy, tokenizers and jinja2. Only use the pinned fixture below.
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
from jinja2.sandbox import SandboxedEnvironment
from tokenizers import Tokenizer

root, output, logits = map(Path, sys.argv[1:4])
for name, expected in {
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
}.items():
    with (root / name).open("rb") as reader:
        assert hashlib.file_digest(reader, "sha256").hexdigest() == expected
run = json.loads(output.read_bytes())
template = json.loads((root / "tokenizer_config.json").read_bytes())["chat_template"]
prompt = SandboxedEnvironment().from_string(template).render(
    messages=[dict(role="user", content="The capital of France is")],
    add_generation_prompt=True,
)
assert prompt == run["prompt"]
tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
if hasattr(tokenizer, "compile"):
    tokenizer = tokenizer.compile()
tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
assert tokens == run["ids"]
with (root / "model.safetensors").open("rb") as f:
    length, = struct.unpack("<Q", f.read(8))
    header = json.loads(f.read(length))
    data = np.fromfile(f, dtype="<u2").astype("<u4") << 16
    weights = {}
    for name, item in header.items():
        if name == "__metadata__":
            continue
        assert item["dtype"] == "BF16"
        start, end = item["data_offsets"]
        weights[name] = data[start//2:end//2].view("<f4").reshape(item["shape"])


if len(sys.argv) == 5:
    # Evaluate the *quantized* bytes independently of Rust and of the
    # full-precision reference, so that runtime and quantization errors differ.
    from gguf import GGUFReader
    from gguf.quants import dequantize

    aliases = dict(attn_norm="input_layernorm", attn_q="self_attn.q_proj",
                   attn_k="self_attn.k_proj", attn_v="self_attn.v_proj",
                   attn_output="self_attn.o_proj", ffn_norm="post_attention_layernorm",
                   ffn_gate="mlp.gate_proj", ffn_up="mlp.up_proj", ffn_down="mlp.down_proj")
    dense_names = set(weights)
    weights.clear()
    for tensor in GGUFReader(sys.argv[4]).tensors:
        x = dequantize(tensor.data, tensor.tensor_type)
        if tensor.name.startswith("blk."):
            _, layer, role, _ = tensor.name.split(".")
            key = f"model.layers.{layer}.{aliases[role]}.weight"
            if role in {"attn_q", "attn_k"}:
                x = x.reshape(-1, 32, 2, 576).transpose(0, 2, 1, 3).reshape(-1, 576)
        else:
            key = {"token_embd.weight": "model.embed_tokens.weight",
                   "output_norm.weight": "model.norm.weight"}[tensor.name]
        weights[key] = x
    assert set(weights) == dense_names


def norm(x, scale):
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-5) * scale


def forward(ids):
    x = weights["model.embed_tokens.weight"][ids]
    n = len(ids)
    freq = np.outer(np.arange(n), 100000. ** (-np.arange(32)/32))
    cos, sin = np.cos(freq).astype("f"), np.sin(freq).astype("f")

    def rope(x):
        a, b = np.split(x, 2, axis=-1)
        return np.concatenate([a*cos - b*sin, b*cos + a*sin], axis=-1)

    for i in range(30):
        def w(key):
            return weights[f"model.layers.{i}.{key}.weight"]

        h = norm(x, w("input_layernorm"))
        q, k, v = [(h @ w(f"self_attn.{p}_proj").T).reshape(n, -1, 64).transpose(1, 0, 2)
                   for p in "qkv"]
        scores = rope(q) @ rope(k).repeat(3, axis=0).transpose(0, 2, 1) / 8.
        scores[:, *np.triu_indices(n, 1)] = -np.inf
        attn = np.exp(scores - scores.max(axis=-1, keepdims=True))
        context = (attn / attn.sum(axis=-1, keepdims=True)) @ v.repeat(3, axis=0)
        x += context.transpose(1, 0, 2).reshape(n, -1) @ w("self_attn.o_proj").T
        h = norm(x, w("post_attention_layernorm"))
        gate = h @ w("mlp.gate_proj").T
        x += (gate / (1 + np.exp(-gate)) * (h @ w("mlp.up_proj").T)) @ w("mlp.down_proj").T
    return norm(x[-1], weights["model.norm.weight"]) @ weights["model.embed_tokens.weight"].T


generated = []
for step in range(8):
    scores = forward(tokens + generated)
    if step == 0:
        error = np.abs(scores - np.array(json.loads(logits.read_bytes())))
        print(f"tokens={len(tokens)} max_abs={error.max():.8g} mean_abs={error.mean():.8g}")
        assert error.max() < 0.001
    next_id = int(np.argmax(scores))
    if next_id == 2:
        break
    generated.append(next_id)
assert generated == run["generated"]
print("Exact prompt, input and continuation IDs", generated)
