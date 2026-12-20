from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ...contracts import MERGE_BASE
from . import (ARMS, LENGTHS, MODEL, ROUTER_SPLIT, Tokenizer, digest, plan, resume_state,
               stage_data, tensor_shapes)


def save(path, obj):
    path.write_text(json.dumps(obj))


def make_archive(path, config, moments=False):
    path.mkdir(parents=True)
    names = ["first.x", "second.x"] if moments else ["x"]
    tensors = [dict(name=k, count=2, group="train", shape=[2], offset=2*i) for i, k in enumerate(names)]
    save(path / "manifest.json", dict(version=1, dtype="f32-le", data_file="weights.f32",
                                      config=config, tensors=tensors))
    (path / "weights.f32").write_bytes(bytes(8 * len(names)))


def make_dataset(root, sequence, codec):
    root.mkdir()
    (root / "tokenizer.json").write_bytes(codec.read_bytes())
    batch = 8192 // sequence
    shards = []
    records = []
    for split, count in (("validation", 1), ("train", batch*2)):
        path = root / f"{split}.jsonl"
        with path.open("w") as stream:
            for i in range(count):
                rid = f"{split}-{i}"
                records.append(dict(id=rid, split=split, family=split))
                row = dict(id=rid, version=1, starts=[0], tokens=[257]+[65]*(sequence-2)+[258, 256],
                           loss_mask=[1]*(sequence-1)+[0])
                print(json.dumps(row), file=stream)
        shards.append(dict(file=path.name, sha256=digest(path), valid_tokens=count*(sequence-1),
                           rows=count, split=split))
    p = root / "provenance.jsonl"
    p.write_text("".join(json.dumps(row)+"\n" for row in records))
    save(root / "dataset.json", dict(version=1, shards=shards, sequence=sequence, vocab_size=16384,
                                    tokenizer_sha256=digest(codec), rows_per_update=batch,
                                    provenance_sha256=digest(p), policy_sha256="f"*64,
                                    split_sha256=digest(ROUTER_SPLIT)))


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.codec = root / "codec"
        Tokenizer([divmod(i, 256) for i in range(16384-MERGE_BASE)]).save(self.codec)
        for n in LENGTHS:
            make_dataset(root / str(n), n, self.codec)
        self.args = Namespace(datasets=root, output=root/"future", foundation=root/"init",
                              plan=None, seed=42, peak_lr=3e-5, checkpoint_ffn=True,
                              steps=2, resume=None, trainer=root/"trainer", inspect=False)
        make_archive(self.args.foundation/"model", MODEL)
        self.state = dict(version=1, step=13, tokenizer_sha256=digest(self.codec),
                          split_sha256=digest(ROUTER_SPLIT), sequence=1024)
        save(self.args.foundation/"state.json", self.state)
        self.assertEqual(len(tensor_shapes()), 86)
        self.mock = patch(__package__+".tensor_shapes", side_effect=lambda: {"x": [2]})
        self.mock.start()
        self.addCleanup(self.mock.stop)

    def test_matched_pair_and_branch_handoffs(self):
        result = plan(self.args)
        self.assertFalse(self.args.output.exists())
        self.assertEqual(len(result["commands"]), 6)
        for i, command in enumerate(result["commands"]):
            argv = command["argv"]
            self.assertNotIn("--resume", argv)
            self.assertEqual("--window" in argv, i % 2 == 1)
            self.assertIn("--checkpoint-ffn", argv)
            initial = str(self.args.foundation) if i < 2 else result["commands"][i-2]["checkpoint"]
            self.assertEqual(argv[argv.index("--init-from")+1], initial)
            self.assertEqual(int(argv[argv.index("--rows-per-update")+1])*command["sequence"], 8192)
        self.assertEqual([d["pilot_targets"] for d in result["stages"]], [16376, 16380, 16382])

    def test_recovery_restores_moments_and_counts_only_remaining_steps(self):
        args = self.args
        args.resume = args.datasets / "checkpoint"
        data, counters, _ = stage_data(args.datasets/"4096", 4096, args.steps, digest(self.codec))
        self.assertEqual(counters[1], (8190, 2))
        make_archive(args.resume/"model", MODEL | ARMS["hybrid"])
        make_archive(args.resume/"optimizer", dict(step=1), moments=True)
        save(args.resume/"state.json", self.state | resume_state(data, 1, counters, args) | dict(version=3))
        only, = plan(args)["commands"]
        self.assertEqual(only["arm"], "hybrid")
        argv = only["argv"]
        self.assertEqual(argv[argv.index("--steps")+1], "1")
        self.assertIn("--resume", argv)
        self.assertNotIn("--init-from", argv)
        args.checkpoint_ffn = False
        with self.assertRaisesRegex(ValueError, "optimizer"):
            plan(args)
        args.checkpoint_ffn = True
        (args.resume / "optimizer/weights.f32").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "incomplete archive"):
            plan(args)

    def test_dataset_tamper_refused(self):
        (self.args.datasets/"4096/train.jsonl").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "invalid train shard"):
            plan(self.args)

    def test_policy_and_tokenizer_mismatch_refused(self):
        save(self.args.foundation/"state.json", self.state | dict(tokenizer_sha256="bad"))
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            plan(self.args)
        save(self.args.foundation/"state.json", self.state)
        path = self.args.foundation/"model/manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["config"]["attention"] = {"kv_heads": 2}
        save(path, manifest)
        with self.assertRaisesRegex(ValueError, "model"):
            plan(self.args)

    def test_short_pack_and_existing_output_refused(self):
        self.args.steps = 3
        with self.assertRaisesRegex(ValueError, "insufficient training rows"):
            plan(self.args)
        self.args.output.mkdir()
        with self.assertRaisesRegex(ValueError, "fresh output"):
            plan(self.args)

    def test_training_never_invoked(self):
        self.args.inspect = True
        self.args.trainer.touch()
        with patch("subprocess.run") as run:
            plan(self.args)
            self.assertEqual(run.call_count, 3)
            self.assertTrue(all(call.args[0][1] == "inspect" for call in run.call_args_list))
