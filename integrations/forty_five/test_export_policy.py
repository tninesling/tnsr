"""CPU-only ONNX export checks using the committed tnsr fixtures."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

from export_policy import export_policy
from checkpoint_io import load_weights, save_weights


FIXTURES = Path(__file__).resolve().parents[2] / "examples/forty_five/fixtures"


def logits(path, inputs):
    options = ort.SessionOptions()
    options.inter_op_num_threads = options.intra_op_num_threads = 1
    runtime = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    result, = runtime.run(None, inputs)
    return result


class ExportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.archive = self.root / "archive"
        self.output = self.root / "actor.onnx"
        shutil.copytree(FIXTURES / "tiny", self.archive)
        self.manifest = self.archive / "manifest.json"
        self.metadata = json.loads(self.manifest.read_text())
        reference = json.loads((self.archive / "reference.json").read_text())
        self.batch = {k: np.array(v, dtype=np.int64) for k, v in reference["batch"].items()}
        self.expected = np.array(reference["logits"])

    def test_reference_padding_batch_and_separate_critic(self):
        for name in ("tiny", "tiny-separate"):
            with self.subTest(name=name):
                path = self.root / f"{name}.onnx"
                export_policy(FIXTURES / name, path)
                model = onnx.load(path)
                self.assertEqual([x.name for x in model.graph.output], ["logits"])
                self.assertFalse(any(x.name.startswith(("critic_", "value_"))
                                     for x in model.graph.initializer))
                np.testing.assert_allclose(logits(path, self.batch), self.expected, atol=2e-5, rtol=0)
                # A single all-padding state still needs a valid attention key.
                last = {k: v[-1:] for k, v in self.batch.items()}
                np.testing.assert_allclose(logits(path, last), self.expected[-1:], atol=2e-5, rtol=0)

    def test_safetensors_conversion_and_corruption(self):
        for name in ("tiny", "tiny-separate"):
            path = self.root / name
            config, arrays, groups = load_weights(FIXTURES / name)
            save_weights(path, config, arrays, groups)
            restored, actual, labels = load_weights(path)
            self.assertEqual((config, groups), (restored, labels))
            for key, data in arrays.items():
                self.assertEqual(data.tobytes(), actual[key].tobytes())
            output = path.with_suffix(".onnx")
            export_policy(path, output)
            np.testing.assert_allclose(logits(output, self.batch), self.expected, atol=2e-5, rtol=0)
            with self.assertRaises(FileExistsError):
                save_weights(path, config, arrays, groups)
            with (path / "model.safetensors").open("ab") as stream:
                stream.write(b"!")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_weights(path)
        (self.archive / "checkpoint.json").write_text("{}")
        with self.assertRaises((ValueError, OSError)):
            load_weights(self.archive)

    def test_vocabulary_expansion_and_training_only_parameters(self):
        # Add one score token initialized from an existing row, as in v10.
        tensors = self.metadata["tensors"]
        table = next(t for t in tensors if t["name"] == "token_encoder.token_embedding.weight")
        cursor = table["offset"] + table["count"]
        n, width = table["shape"]
        data = np.fromfile(self.archive / "weights.f32", dtype="<f4")
        row = table["offset"] + 5 * width
        data = np.concatenate([data[:cursor], data[row:row+width], data[cursor:]])
        for t in tensors:
            if t["offset"] >= cursor:
                t["offset"] += width
        table["shape"][0] += 1
        table["count"] += width
        tensors.append(dict(name="match_value.bias", group="value", shape=[1], count=1,
                            offset=data.size))
        self.metadata["config"].update(token_vocab_size=n+1, use_match_value=True)
        np.append(data, np.float32(1)).tofile(self.archive / "weights.f32")
        self.manifest.write_text(json.dumps(self.metadata))
        self.batch["token_ids"][0, 4] = n
        export_policy(self.archive, self.output)
        np.testing.assert_allclose(logits(self.output, self.batch), self.expected, atol=2e-5, rtol=0)
        self.assertFalse(any("match_value" in x.name for x in onnx.load(self.output).graph.initializer))

    def test_mobile_quantizer(self):
        export_policy(self.archive, self.output)
        target = self.root / "int8.onnx"
        quantize_dynamic(self.output, target, op_types_to_quantize=["MatMul"],
                         per_channel=True, weight_type=QuantType.QInt8,
                         extra_options={"MatMulConstBOnly": True})
        model = onnx.load(target)
        onnx.checker.check_model(model)
        self.assertTrue(any(x.op_type == "MatMulInteger" for x in model.graph.node))
        prediction = logits(target, self.batch)
        self.assertEqual(prediction.shape, self.expected.shape)
        self.assertTrue(np.isfinite(prediction).all())

    def test_rejects_invalid_weights_and_incompatible_architecture(self):
        with self.subTest("corrupt offset"):
            self.metadata["tensors"][0]["offset"] = 1
            self.manifest.write_text(json.dumps(self.metadata))
            with self.assertRaisesRegex(ValueError, "invalid offset"):
                export_policy(self.archive, self.output)
        self.metadata["tensors"][0]["offset"] = 0
        with self.subTest("non-card architecture"):
            self.metadata["config"]["use_card_conditioned_actions"] = False
            self.manifest.write_text(json.dumps(self.metadata))
            with self.assertRaisesRegex(ValueError, "card-conditioned"):
                export_policy(self.archive, self.output)
        self.assertFalse(self.output.exists())

    def test_refuses_overwrite(self):
        self.output.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            export_policy(self.archive, self.output)
        self.assertEqual(self.output.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
