"""Exercise the replay protocol without launching a trainer or reserving a device."""
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import bench_worker as bench
from ..contracts import digest


class WorkerBenchmark(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.args = bench.arguments([str(root/name) for name in
                                     ("trainer", "base", "tok", "scratch", "groups1", "groups2")])
        a = self.args
        a.trainer.write_bytes(b"fixture")
        a.tokenizer.write_bytes(b"codec")
        for i, group in enumerate(a.groups):
            group.write_text(str(i))
        (a.checkpoint/"model").mkdir(parents=True)
        (a.checkpoint/"model/manifest.json").write_text("{}")
        (a.checkpoint/"model/weights.f32").write_bytes(b"base weights")
        (a.checkpoint/"state.json").write_text(json.dumps(
            dict(schedule=dict(name="cosine"), step=8, tokenizer_sha256=digest(a.tokenizer))))
        self.fault = None
        self.launch = self.enterContext(patch.object(bench.subprocess, "run", side_effect=self.fake))

    def fake(self, cmd, *, input, stdout, stderr, env):
        self.assertEqual(env["TNSR_GRPO_PROFILE"], "1")
        self.assertIn("--persistent", cmd)
        worker = "--worker" in cmd
        if cmd[0] == "nsys":
            self.assertTrue(worker)
            Path(cmd[cmd.index("--output")+1]+".nsys-rep").touch()
            cmd = cmd[cmd.index(str(self.args.trainer)):]
        initial = dict(checkpoint=cmd[2], groups=cmd[4], output=cmd[5])
        requests = list(map(json.loads, input.splitlines())) if worker else [initial]
        self.assertEqual(requests[0], initial)
        for req in requests:
            parent, output = Path(req["checkpoint"]), Path(req["output"])
            state = bench.read(parent/"state.json")
            step = state["step"] + 1 if state["schedule"]["name"] == "grpo" else 1
            state.update(step=step, optimizer=dict(cuda=True, model_only=False),
                         dataset_sha256=digest(req["groups"]), schedule=dict(name="grpo",
                         parent_weights_sha256=digest(parent/"model/weights.f32")))
            output.mkdir()
            (output/"state.json").write_text(json.dumps(state))
            for folder in ["model", "optimizer"]:
                (output/folder).mkdir()
                manifest = dict(version=1, dtype="f32-le", data_file="weights.f32",
                                tensors=[dict(name="foo", shape=[2], count=2, offset=0),
                                         dict(name="bar", shape=[1], count=1, offset=2)])
                if worker and self.fault == "manifest":
                    manifest["tensors"][0]["name"] = "changed"
                (output/folder/"manifest.json").write_text(json.dumps(manifest))
                value = step * .001
                if worker and step == 1:
                    if self.fault == "moments" and folder == "optimizer":
                        value += .1
                    if self.fault == "small" and folder == "model":
                        value += 1e-9
                    if self.fault == "nan":
                        value = float("nan")
                (output/folder/"weights.f32").write_bytes(struct.pack("<fff", 1., value, 2.))
            if worker and self.fault == "metadata":
                state["rows_per_update"] = 999
                (output/"state.json").write_text(json.dumps(state))
            if worker and self.fault == "lineage" and step == 2:
                state["schedule"]["parent_weights_sha256"] = "forged"
                (output/"state.json").write_text(json.dumps(state))
            marker = {str(p.relative_to(output)): digest(p)
                      for p in output.rglob("*") if p.is_file()}
            (output/"grpo.json").write_text(json.dumps(marker))
            if worker and self.fault != "ack":
                stdout.write((json.dumps(dict(worker="ok", step=step))+"\n").encode())
            if self.fault != "profile":
                duration = 1. if worker and step > 1 else 5.
                record = dict(grpo_profile=1, step=step, wall_seconds=duration,
                              phase_seconds=dict(accumulate=duration))
                stderr.write((json.dumps(record)+"\n").encode())
        return subprocess.CompletedProcess(cmd, 0)

    def test_preview_and_equivalence(self):
        self.assertTrue(bench.benchmark(self.args)["benchmark_only"])
        self.launch.assert_not_called()
        self.assertFalse(self.args.out.exists())
        self.args.cuda = True
        result = bench.benchmark(self.args)
        self.assertEqual(self.launch.call_count, 3)
        self.assertTrue(result["identical_checkpoints"])
        self.assertEqual(result["warm_speedup"], 5.)
        self.assertEqual(result["worker"]["phase_seconds"], {"accumulate": 6.})
        with self.assertRaisesRegex(ValueError, "fresh output"):
            bench.benchmark(self.args)

    def test_nsight_has_no_speedup_claim(self):
        self.args.cuda = self.args.nsys = self.args.worker_first = True
        with patch.object(bench.shutil, "which", return_value="nsys"):
            self.assertNotIn("speedup", bench.benchmark(self.args))
        self.assertIn("nsys", self.launch.call_args_list[0].args[0])

    def test_catches_moment_drift_even_if_final_checkpoint_matches(self):
        self.args.cuda = True
        self.fault = "moments"
        with self.assertRaisesRegex(ValueError, "step 1 differs in .*optimizer"):
            bench.benchmark(self.args)
        self.assertFalse((self.args.out/"result.json").exists())

    def test_missing_ack(self):
        self.args.cuda = True
        self.fault = "ack"
        with self.assertRaisesRegex(ValueError, "acknowledgements"):
            bench.benchmark(self.args)

    def test_missing_profile(self):
        self.args.cuda = True
        self.fault = "profile"
        with self.assertRaisesRegex(ValueError, "profiling records"):
            bench.benchmark(self.args)

    def test_opt_in_tolerance_validates_each_distinct_parent(self):
        self.args.cuda = True
        self.fault = "small"
        with self.assertRaisesRegex(ValueError, "step 1 differs in .*model"):
            bench.benchmark(self.args)
        self.assertTrue((self.args.out/"comparison.json").exists())
        self.assertFalse(bench.recheck(self.args.out)["accepted"])
        data = bench.recheck(self.args.out, atol=1e-8)
        self.assertTrue(data["accepted"])
        self.assertFalse(data["identical_checkpoints"])
        model = data["comparisons"][0]["model"]
        self.assertEqual(model["mismatches"], 1)
        self.assertEqual(model["tensors"]["foo"]["mismatches"], 1)
        self.assertEqual(model["tensors"]["bar"]["mismatches"], 0)
        self.assertGreater(model["max_abs"], 0.)
        self.assertLess(model["max_abs"], 1e-8)
        self.assertFalse(data["comparisons"][1]["identical"])
        self.assertEqual(self.launch.call_count, 3)
        self.assertFalse((self.args.out/"result.json").exists())

    def test_invalid_tolerances(self):
        self.args.cuda = True
        for bad in (-1., float("nan"), float("inf"), 1e-5):
            self.args.atol = bad
            with self.assertRaisesRegex(ValueError, "atol"):
                bench.benchmark(self.args)
        self.launch.assert_not_called()

    def test_tolerance_cannot_hide_metadata_or_corruption(self):
        self.args.cuda = True
        self.args.atol = 1e-6
        for fault, message in [("metadata", "state metadata"), ("lineage", "lineage"),
                               ("manifest", "manifest"), ("nan", "nonfinite"),
                               ("moments", "differs in .*optimizer")]:
            self.args.out = self.args.out.with_name(fault)
            self.fault = fault
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, message):
                bench.benchmark(self.args)

    def test_recheck_rehashes_archives(self):
        self.args.cuda = True
        bench.benchmark(self.args)
        (self.args.out/"fresh/update-0001/model/weights.f32").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            bench.recheck(self.args.out, atol=1e-6)
