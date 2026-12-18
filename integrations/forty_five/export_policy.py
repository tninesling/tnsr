"""Build a Forty-Five ONNX actor directly from a native tnsr archive."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def load_policy(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    filename = manifest["data_file"]
    if manifest["version"] != 1 or manifest["dtype"] != "f32-le":
        raise ValueError("expected a version 1 little-endian f32 archive")
    if not filename or Path(filename).name != filename or filename == "..":
        raise ValueError("expected a single-component data filename")
    data = np.frombuffer((directory / filename).read_bytes(), dtype="<f4")
    if not np.isfinite(data).all():
        raise ValueError("nonfinite weights")
    cursor, names, policy = 0, set(), {}
    for record in manifest["tensors"]:
        name, shape, count = record["name"], record["shape"], record["count"]
        if name in names or record["group"] not in ("policy", "value"):
            raise ValueError(f"{name}: duplicate tensor or unknown group")
        names.add(name)
        if (any(type(x) is not int or x <= 0 for x in shape)
                or record["offset"] != cursor or math.prod(shape) != count
                or cursor + count > data.size):
            raise ValueError(f"{name}: invalid offset, count or shape")
        if record["group"] == "policy":
            policy[name] = data[cursor:cursor + count].reshape(shape)
        cursor += count
    if cursor != data.size:
        raise ValueError("unclaimed weights in archive")
    return manifest["config"], policy


class Actor:
    """ONNX counterpart of the policy path in examples/forty_five/mod.rs."""

    def __init__(self, config, weights):
        if (not config["use_swiglu"] or config["use_rope"] or not config["use_phase_heads"]
                or not config["use_card_conditioned_actions"]):
            raise ValueError("expected learned positions, SwiGLU and card-conditioned phase heads")
        self.config, self.weights = config, weights
        self.d = config["token_dim"]
        self.s = config["token_max_tokens"]
        self.heads = config["token_heads"]
        self.phase = config["phase_embed_dim"]
        if (not 2 <= self.d <= 4096 or not 15 <= self.s <= 8192
                or self.heads <= 0 or self.d % self.heads or not 1 <= config["token_layers"] <= 128):
            raise ValueError("invalid width, sequence length, heads or layer count")
        self.nodes, self.initializers = [], []

    def op(self, kind, *inputs, output=None, **attrs):
        name = f"{kind}_{len(self.nodes)}"
        result = output or name
        self.nodes.append(helper.make_node(kind, inputs, [result], name=name, **attrs))
        return result

    def const(self, values, dtype=np.int64, name=None):
        name = name or f"constant_{len(self.initializers)}"
        self.initializers.append(numpy_helper.from_array(np.asarray(values, dtype=dtype), name))
        return name

    def param(self, name, shape, transpose=False):
        data = self.weights.pop(name, None)
        if data is None or data.shape != shape:
            raise ValueError(f"{name}: missing policy parameter or expected shape {shape}")
        return self.const(data.T if transpose else data, np.float32, name)

    def linear(self, name, x, n, m):
        # Fold the weight transpose so ONNX Runtime can quantize constant-B products.
        weight = self.param(name + ".weight", (m, n), transpose=True)
        bias = self.param(name + ".bias", (m,))
        return self.op("Add", self.op("MatMul", x, weight), bias)

    def norm(self, name, x, n):
        scale = self.param(name + ".weight", (n,))
        bias = self.param(name + ".bias", (n,))
        return self.op("LayerNormalization", x, scale, bias, epsilon=1e-5)

    def gelu(self, x):
        op = self.op
        error = op("Erf", op("Div", x, self.const(math.sqrt(2), np.float32)))
        cdf = op("Mul", op("Add", error, self.const(1, np.float32)), self.const(.5, np.float32))
        return op("Mul", x, cdf)

    def encode(self):
        op, d, s = self.op, self.d, self.s
        token = self.param("token_encoder.token_embedding.weight", (self.config["token_vocab_size"], d))
        kind = self.param("token_encoder.token_type_embedding.weight", (self.config["token_type_vocab_size"], d))
        position = self.param("token_encoder.position_embedding.weight", (s, d))
        positions = np.arange(s)
        positions[10:15] = 10  # All five hand cards share a position embedding.
        x = op("Add", op("Gather", token, "token_ids"), op("Gather", kind, "token_type_ids"))
        x = op("Add", x, op("Gather", position, self.const(positions)))
        padding = op("Equal", "token_ids", self.const(0))
        zero = self.const(0, np.float32)
        x = op("Where", op("Unsqueeze", padding, self.const([2])), zero, x)
        # Keep slot zero available as a key on the all-padding input only.
        empty = op("Equal", op("ReduceMax", "token_ids", self.const([1]), keepdims=1), self.const(0))
        fallback = op("And", empty, self.const(np.arange(s) == 0, np.bool_))
        mask = op("And", padding, op("Not", fallback))
        key_mask = op("Where", mask, self.const(np.finfo(np.float32).min, np.float32), zero)
        key_mask = op("Unsqueeze", key_mask, self.const([1, 2]))
        pool_mask = op("Where", mask, self.const(-np.inf, np.float32), zero)
        for i in range(self.config["token_layers"]):
            x = self.layer(f"token_encoder.encoder.layers.{i}", x, key_mask)
        return self.norm("token_encoder.output_norm", x, d), pool_mask

    def layer(self, prefix, x, mask):
        op, d, s, h = self.op, self.d, self.s, self.heads
        normalized = self.norm(prefix + ".attn_norm", x, d)
        qkv = self.linear(prefix + ".attention.qkv_proj", normalized, d, 3*d)
        qkv = op("Reshape", qkv, self.const([-1, s, 3, h, d//h]))
        q, k, v = [op("Transpose", op("Gather", qkv, self.const(i), axis=2),
                      perm=[0, 2, 3, 1] if i == 1 else [0, 2, 1, 3]) for i in range(3)]
        scores = op("Mul", op("MatMul", q, k), self.const(1/math.sqrt(d//h), np.float32))
        attn = op("Softmax", op("Add", scores, mask), axis=-1)
        context = op("Transpose", op("MatMul", attn, v), perm=[0, 2, 1, 3])
        context = op("Reshape", context, self.const([-1, s, d]))
        x = op("Add", x, self.linear(prefix + ".attention.out_proj", context, d, d))
        normalized = self.norm(prefix + ".ffn_norm", x, d)
        hidden = (8*d + 2) // 3
        ffn = prefix + ".feed_forward."
        gate = self.linear(ffn + "gate_proj", normalized, d, hidden)
        up = self.linear(ffn + "up_proj", normalized, d, hidden)
        gated = op("Mul", op("Mul", gate, op("Sigmoid", gate)), up)
        return op("Add", x, self.linear(ffn + "down_proj", gated, hidden, d))

    def scaled_dot(self, query, keys):
        query = self.op("Unsqueeze", query, self.const([1]))
        dot = self.op("ReduceSum", self.op("Mul", query, keys), self.const([2]), keepdims=0)
        return self.op("Mul", dot, self.const(1/math.sqrt(self.d), np.float32))

    def pool(self, encoded, mask):
        op, d, phase = self.op, self.d, self.phase
        cls = op("Gather", encoded, self.const(0), axis=1)
        phases = self.param("phase_embedding.weight", (self.config["num_phases"], phase))
        embedding = op("Gather", phases, "phase_ids")
        query = op("Concat", cls, embedding, axis=1)
        query = self.norm("policy_pool.query_norm", query, d + phase)
        query = self.linear("policy_pool.query_proj", query, d + phase, d)
        keys = self.linear("policy_pool.key_proj", encoded, d, d)
        values = self.linear("policy_pool.value_proj", encoded, d, d)
        attn = op("Softmax", op("Add", self.scaled_dot(query, keys), mask), axis=1)
        weighted = op("Mul", op("Unsqueeze", attn, self.const([2])), values)
        pool = op("ReduceSum", weighted, self.const([1]), keepdims=0)
        features = op("Concat", cls, pool, embedding, axis=1)
        x = self.norm("policy_trunk.0", features, 2*d + phase)
        x = self.gelu(self.linear("policy_trunk.1", x, 2*d + phase, d))
        return self.norm("policy_trunk.3", x, d)

    def card_heads(self, policy, encoded):
        op, d = self.op, self.d
        hand = op("Gather", encoded, self.const(np.arange(10, 15)), axis=1)
        prefix = "card_action_heads."
        keys = self.linear(prefix + "play_keys", hand, d, d)
        query = self.linear(prefix + "play_query", policy, d, d)
        bias = self.linear(prefix + "play_bias", hand, d, 1)
        play = op("Add", self.scaled_dot(query, keys), op("Squeeze", bias, self.const([2])))

        cards = self.linear(prefix + "discard_cards", hand, d, d)
        members = (np.arange(32)[:, None] >> np.arange(5)) & 1
        counts = members.sum(axis=1)
        sums = op("MatMul", self.const(members, np.float32), cards)
        subsets = op("Div", sums, self.const(np.sqrt(np.maximum(counts[:, None], 1)), np.float32))
        shape = op("Shape", subsets)
        embedding = self.param(prefix + "discard_count_embedding.weight", (6, d))
        count = op("Expand", op("Gather", embedding, self.const(counts)), shape)
        query = op("Expand", op("Unsqueeze", policy, self.const([1])), shape)
        x = op("Concat", subsets, count, query, axis=2)
        trunk = prefix + "discard_trunk."
        x = self.norm(trunk + "0", x, 3*d)
        x = self.gelu(self.linear(trunk + "1", x, 3*d, d))
        discard = self.linear(trunk + "3", x, d, 1)
        return op("Squeeze", discard, self.const([2])), play

    def build(self):
        encoded, mask = self.encode()
        policy = self.pool(encoded, mask)
        bids = self.linear("bid_head", policy, self.d, 5)
        suits = self.linear("suit_head", policy, self.d, 4)
        discard, play = self.card_heads(policy, encoded)
        self.op("Concat", bids, suits, discard, play, axis=1, output="logits")
        if self.weights:
            raise ValueError(f"unused policy parameters: {sorted(self.weights)}")
        info = helper.make_tensor_value_info
        inputs = [info("token_ids", TensorProto.INT64, ["batch", self.s]),
                  info("token_type_ids", TensorProto.INT64, ["batch", self.s]),
                  info("phase_ids", TensorProto.INT64, ["batch"])]
        outputs = [info("logits", TensorProto.FLOAT, ["batch", 46])]
        graph = helper.make_graph(self.nodes, "forty_five_policy", inputs, outputs, self.initializers)
        model = helper.make_model(graph, producer_name="tnsr", ir_version=8,
                                  opset_imports=[helper.make_opsetid("", 18)])
        helper.set_model_props(model, {"token_vocab_size": str(self.config["token_vocab_size"])})
        onnx.checker.check_model(model, full_check=True)
        return model


def export_policy(directory, target):
    model = Actor(*load_policy(directory)).build()
    with target.open("xb") as stream:
        onnx.save_model(model, stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("target", type=Path, help="new .onnx file")
    args = parser.parse_args()
    export_policy(args.archive, args.target)
