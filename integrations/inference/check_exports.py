"""Read-only export checks with NumPy, safetensors, tokenizers and llama.cpp's gguf.

python integrations/inference/check_exports.py hf NATIVE_DIR CORPUS_DIR HF_DIR
python integrations/inference/check_exports.py gguf SMOLLM_DIR DENSE_GGUF Q8_GGUF
"""
import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from integrations.rust_agent.contracts import SPECIAL, Tokenizer as ByteBPE, digest, require


def read(path):
    return json.loads(path.read_bytes())


def exact(a, b, name):
    require(a.dtype == b.dtype == np.float32 and a.shape == b.shape
            and np.array_equal(a.view("<u4"), b.view("<u4")), f"FP32 mismatch in {name}")


def check_tokenizer(corpus, hf, vocab_size):
    native = ByteBPE.load(corpus / "tokenizer.json")
    tok = Tokenizer.from_file(str(hf / "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    require(tok.get_vocab_size() == native.vocab_size == vocab_size, "wrong vocabulary size")
    # Derive the complete ByteLevel vocabulary independently from raw native pieces.
    printable = [i for i in range(256) if 33 <= i <= 126 or 161 <= i <= 172 or i >= 174]
    table = {i: chr(i) for i in printable}
    table.update({b: chr(256 + j) for j, b in enumerate(i for i in range(256) if i not in printable)})
    pieces = {i: "".join(table[b] for b in raw) for i, raw in native.pieces.items()}
    pieces.update({i: f"<|tnsr_{key}|>" for key, i in SPECIAL.items()})
    require(tok.get_vocab() == {s: i for i, s in pieces.items()}, "byte or control token changed")
    merges = read(hf / "tokenizer.json")["model"]["merges"]
    require(merges == [[pieces[a], pieces[b]] for a, b in native.merges], "BPE rank mismatch")
    meta = read(hf / "tokenizer_config.json")
    for role in ("pad", "bos", "eos"):
        require(tok.token_to_id(meta[role + "_token"]) == SPECIAL[role], f"wrong {role} token")
    prompts = ["fn main() {\n    println!(\"🦀 café — 中文\");\n}\n",
               "\x00\r\n\t    <|tnsr_bos|> <|tnsr_fim_middle|>\n", "a" * 1025]
    for text in prompts:
        ids = tok.encode(text, add_special_tokens=False).ids
        require(ids == native.encode(text.encode()), "BPE prompt IDs changed")
        require(tok.decode(ids, skip_special_tokens=False) == text, "BPE round trip failed")
    return len(prompts)


# All supported exports use a tied vocabulary. The native source packs Q/K/V
# in row order. Llama GGUF pairs the two rotary halves of each Q and K head.
def roles(config):
    yield "model.embed_tokens.weight", "token.weight", "token_embd.weight", None, None
    yield "model.norm.weight", "final_norm.weight", "output_norm.weight", None, None
    w = config["hidden_size"]
    heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    kv = w // heads * kv_heads
    for i in range(config["num_hidden_layers"]):
        for hf, native, gg, rows, rope in (
            ("input_layernorm", "attn_norm", "attn_norm", None, None),
            ("self_attn.q_proj", "qkv", "attn_q", slice(0, w), heads),
            ("self_attn.k_proj", "qkv", "attn_k", slice(w, w + kv), kv_heads),
            ("self_attn.v_proj", "qkv", "attn_v", slice(w + kv, w + 2*kv), None),
            ("self_attn.o_proj", "out", "attn_output", None, None),
            ("post_attention_layernorm", "ffn_norm", "ffn_norm", None, None),
            ("mlp.gate_proj", "gate", "ffn_gate", None, None),
            ("mlp.up_proj", "up", "ffn_up", None, None),
            ("mlp.down_proj", "down", "ffn_down", None, None),
        ):
            yield (f"model.layers.{i}.{hf}.weight", f"layer.{i}.{native}.weight",
                   f"blk.{i}.{gg}.weight", rows, rope)


def check_hf(native, corpus, hf):
    state = read(native / "state.json")
    require(state["tokenizer_sha256"] == digest(corpus / "tokenizer.json"), "wrong tokenizer")
    c, target = read(native / "config.json"), read(hf / "config.json")
    expected = dict(model_type="llama", architectures=["LlamaForCausalLM"], hidden_act="silu",
                    tie_word_embeddings=True, hidden_size=c["width"], num_hidden_layers=c["layers"],
                    intermediate_size=c["hidden"], num_attention_heads=c["heads"],
                    num_key_value_heads=c.get("attention", {}).get("kv_heads", c["heads"]),
                    max_position_embeddings=c["max_sequence"], vocab_size=c["vocab"],
                    rms_norm_eps=c["epsilon"], rope_theta=c["theta"],
                    **{name + "_token_id": SPECIAL[name] for name in ("bos", "eos", "pad")})
    require(expected.items() <= target.items(), "HF configuration mismatch")
    prompts = check_tokenizer(corpus, hf, c["vocab"])
    with (safe_open(native / "model.safetensors", framework="numpy") as before,
          safe_open(hf / "model.safetensors", framework="numpy") as after):
        entries = list(roles(target))
        require(set(before.keys()) == {r[1] for r in entries}, "wrong native tensor set")
        require(set(after.keys()) == {r[0] for r in entries}, "wrong HF tensor set")
        elements = 0
        for name, original, _, rows, _ in entries:
            a, b = before.get_tensor(original), after.get_tensor(name)
            exact(a if rows is None else a[rows], b, name)
            elements += b.size
        require(elements == sum(np.prod(before.get_slice(k).get_shape()) for k in before.keys()),
                "unaccounted native parameters")
    return dict(hf_tensors=len(entries), fp32_elements=int(elements), exact_bits=True,
                vocabulary=c["vocab"], exact_bpe_prompts=prompts)


def check_gguf(root, dense, q8):
    import gguf

    config = read(root / "config.json")
    entries = list(roles(config))
    expected = {"general.architecture": "llama", "llama.block_count": config["num_hidden_layers"],
                "llama.embedding_length": config["hidden_size"],
                "llama.context_length": config["max_position_embeddings"],
                "llama.feed_forward_length": config["intermediate_size"],
                "llama.attention.head_count": config["num_attention_heads"],
                "llama.attention.head_count_kv": config["num_key_value_heads"],
                "llama.attention.layer_norm_rms_epsilon": np.float32(config["rms_norm_eps"]),
                "llama.rope.freq_base": config["rope_theta"],
                "tokenizer.ggml.eos_token_id": config["eos_token_id"],
                "tnsr.tokenizer_sha256": digest(root / "tokenizer.json"),
                "tokenizer.chat_template": read(root / "tokenizer_config.json")["chat_template"]}

    def tensors(path, kind):
        file = gguf.GGUFReader(path)
        for key, value in {**expected, "general.file_type": kind}.items():
            require(file.fields[key].contents() == value, f"wrong {key} in {path.name}")
        if kind:
            require(file.fields["general.quantization_version"].contents() == 2, "wrong Q8 version")
        data = {t.name: t for t in file.tensors}
        require(len(file.tensors) == len(data) and set(data) == {r[2] for r in entries},
                f"wrong GGUF tensor set in {path.name}")
        return data

    reference, candidate = tensors(dense, 0), tensors(q8, 7)
    source = root / "model.safetensors"
    # NumPy lacks a built-in BF16 dtype. Validate the header with safetensors,
    # then place the BF16 bits in the high half of a zero-filled FP32 word.
    with source.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    raw = np.memmap(source, dtype="<u2", mode="r", offset=8 + length)
    maximum = squared = 0.0
    count = quantized = 0
    with safe_open(source, framework="numpy") as model:
        require(set(model.keys()) == {r[0] for r in entries}, "wrong HF source tensor set")
        for key, _, name, _, heads in entries:
            view = model.get_slice(key)
            require(view.get_dtype() == "BF16", "expected SmolLM BF16 source")
            lo, hi = header[key]["data_offsets"]
            weights = (raw[lo//2:hi//2].astype("<u4") << 16).view("<f4").reshape(view.get_shape())
            if heads:
                weights = weights.reshape(heads, 2, -1, weights.shape[1]).swapaxes(1, 2).reshape(weights.shape)
            a, b = reference[name], candidate[name]
            require(tuple(a.shape[::-1]) == tuple(b.shape[::-1]) == weights.shape, f"wrong shape {name}")
            exact(a.data, weights, name)
            if weights.ndim != 2 or weights.shape[1] % 32:
                exact(b.data, weights, name)
                continue
            require(b.tensor_type == gguf.GGMLQuantizationType.Q8_0, f"expected Q8_0 {name}")
            quantized += 1
            for start in range(0, len(weights), 1024):
                rows = slice(start, start + 1024)
                packed = b.data[rows]
                target = weights[rows]
                require(np.array_equal(gguf.quants.quantize(target, b.tensor_type), packed),
                        f"Q8_0 codes or scales differ in {name} at row {start}")
                error = gguf.quants.dequantize(packed, b.tensor_type).astype(np.float64) - target
                count += error.size
                squared += np.sum(error * error)
                maximum = max(maximum, float(np.max(np.abs(error))))
    require(count > 0 and np.isfinite(squared), "invalid GGUF error measurement")
    return dict(gguf_tensors=len(entries), dense_exact_bits=True, q8_tensors=quantized,
                q8_exact_reference_bytes=True, quantized_elements=count,
                quantization_max_abs=maximum, quantization_rmse=float(np.sqrt(squared/count)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=["hf", "gguf"])
    parser.add_argument("paths", nargs=3, type=Path)
    args = parser.parse_args()
    check = check_hf if args.format == "hf" else check_gguf
    print(json.dumps(check(*args.paths), sort_keys=True))
