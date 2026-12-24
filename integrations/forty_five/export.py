"""Export a forty-five PyTorch checkpoint or v8.4 ONNX weights to tnsr Safetensors bundles."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from checkpoint_io import load_weights, save_weights


def import_project(root: Path):
    sys.path.insert(0, str(root / "python"))
    from forty_five_ai.model import PolicyValueNet
    from forty_five_ai.export_onnx import build_model_from_checkpoint
    return PolicyValueNet, build_model_from_checkpoint


def from_onnx(path: Path, root: Path):
    import numpy as np
    import onnx
    import torch
    PolicyValueNet, _ = import_project(root)
    model = PolicyValueNet(action_dim=46, use_swiglu=True, use_card_conditioned_actions=True)
    graph = onnx.load(str(path)).graph
    arrays = {tensor.name: onnx.numpy_helper.to_array(tensor).copy() for tensor in graph.initializer}
    aliases = {node.output[0]: node.input[0] for node in graph.node if node.op_type == "Identity"}
    def resolve(name):
        while name in aliases:
            name = aliases[name]
        return arrays.get(name)
    weights = {}
    for name in model.state_dict():
        value = resolve("model." + name)
        if value is not None:
            weights[name] = torch.from_numpy(value.copy())
    for node in graph.node:
        if node.op_type != "MatMul" or len(node.input) != 2:
            continue
        value = resolve(node.input[1])
        if value is None:
            continue
        segments = node.name.split("/")[2:-1]
        parts = []
        for segment in segments:
            if parts and segment.startswith(parts[-1] + "."):
                parts[-1] = segment
            else:
                parts.append(segment)
        name = ".".join(parts) + ".weight"
        if name in model.state_dict():
            weights[name] = torch.from_numpy(value.T.copy())
    for node in graph.node:
        if node.name == "/model/value_pool/Expand":
            weights["value_pool.query"] = torch.from_numpy(resolve(node.input[0]).reshape(-1).copy())
        if node.name == "/model/card_action_heads/Expand":
            values = resolve(node.input[0]).reshape(32, 256)
            rows = [next(i for i in range(32) if i.bit_count() == n) for n in range(6)]
            weights["card_action_heads.discard_count_embedding.weight"] = torch.from_numpy(values[rows].copy())
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model


def load_model(path: Path, root: Path):
    import torch
    torch.set_num_threads(2)
    if path.suffix == ".onnx":
        return from_onnx(path, root)
    _, build = import_project(root)
    # This is an explicitly supplied local training checkpoint, not an arbitrary download.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return build(checkpoint, observation_dim=0, action_dim=46)


def model_config(model):
    encoder = model.token_encoder
    return dict(token_dim=model.token_dim, token_heads=encoder.encoder.layers[0].attention.num_heads,
                token_layers=len(encoder.encoder.layers), token_max_tokens=model.token_max_tokens,
                token_vocab_size=encoder.token_embedding.num_embeddings,
                token_type_vocab_size=encoder.token_type_embedding.num_embeddings,
                phase_embed_dim=model.phase_embedding.embedding_dim,
                num_phases=model.phase_embedding.num_embeddings,
                use_phase_heads=model.use_phase_heads,
                use_card_conditioned_actions=model.use_card_conditioned_actions,
                use_separate_critic=model.use_separate_critic,
                use_privileged_critic=model.use_privileged_critic,
                use_rope=model.use_rope, use_swiglu=model.use_swiglu)


def export_model(model, directory: Path):
    import numpy as np
    policy = {id(parameter) for parameter in model.policy_parameters()}
    value = {id(parameter) for parameter in model.value_parameters()}
    if policy & value:
        raise ValueError("overlapping parameter groups")
    arrays, groups = {}, {}
    for name, parameter in model.named_parameters():
        data = parameter.detach().cpu().numpy()
        if data.dtype != np.float32 or id(parameter) not in policy | value:
            raise ValueError(f"expected grouped FP32 parameter: {name}")
        arrays[name] = data.astype("<f4", copy=False)
        groups[name] = "policy" if id(parameter) in policy else "value"
    config = model_config(model)
    save_weights(directory, config, arrays, groups)
    return dict(config=config, tensors=[dict(name=k, count=v.size) for k, v in arrays.items()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--forty-five-root", type=Path, required=True)
    args = parser.parse_args()
    model = load_model(args.source, args.forty_five_root)
    manifest = export_model(model, args.output)
    print(json.dumps(dict(parameters=len(manifest["tensors"]), elements=sum(x["count"] for x in manifest["tensors"]))))


def load_archive(directory: Path, root: Path):
    """Restore native weights to the original architecture for serving/export."""
    import torch
    PolicyValueNet, _ = import_project(root)
    config, arrays, groups = load_weights(directory)
    model = PolicyValueNet(action_dim=46, **config)
    policy = {id(p) for p in model.policy_parameters()}
    expected = {k: "policy" if id(p) in policy else "value" for k, p in model.named_parameters()}
    if expected != groups:
        raise ValueError("unexpected model parameters or groups")
    state = {k: torch.from_numpy(v.copy()) for k, v in arrays.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


if __name__ == "__main__":
    main()
