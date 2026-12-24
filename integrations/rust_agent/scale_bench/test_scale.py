"""Fixtures simulate every execution path without opening the GPU."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ..contracts import digest
from ..long_context.bench.test_bench import fixture
from . import MODELS, evaluate, matrix, required_free, validate_header
from . import __main__ as cli


def output(case):
    text = fixture(case).replace("44577280", str(case["parameters"])).replace(
        "pairs=12", "pairs="+str(case["layers"]))
    if case["interval"]:
        text = text.replace("checkpoint_ffn", "checkpoint_blocks")
    profile = dict(peak_live_bytes=300, peak_pinned_bytes=200, peak_allocated_bytes=500,
                   peak_future_bytes=100, peak_future_f32_bytes=40, peak_future_bf16_bytes=60)
    return (f"moment_bits={case['moment_bits']}\nreuse_profile={json.dumps(profile)}\n"
            f"optimizer={case['optimizer']} checkpoint_interval={case['interval']} "
            f"local_pairs={case['local_pairs']}\n" + text)


class Bench(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.probe = self.root/"probe"
        self.probe.write_text("dummy")
        self.cases = matrix(self.probe, list(MODELS))["cases"]

    def test_plan_without_subprocess(self):
        for muon in (True, False):
            with patch("subprocess.Popen") as popen, redirect_stdout(StringIO()) as buf:
                cli.main(["--muon"] if muon else [])
            popen.assert_not_called()
            cases = json.loads(buf.getvalue())["cases"]
            self.assertEqual(len({c["name"] for c in cases}), 48)
            for i, c in enumerate(cases):
                self.assertEqual("--muon" in c["argv"], muon)
                self.assertEqual("--checkpoint-ffn" in c["argv"], i % 4 == 1)
                self.assertEqual("--checkpoint-blocks" in c["argv"], i % 4 >= 2)
                validate_header(output(c), c, host=True)
                evaluate(output(c), c, {c["compare_to"]: dict(
                    trajectory=[dict(loss=1.01, grad_norm=1.23)]*12, pool_reserved_mib=300,
                    median_tokens_per_s=100, peak_device_mib=500)}, 400, 100)

    def test_packed_config_and_profile(self):
        case = matrix(self.probe, ["250m"], muon=True, packed=True)["cases"][0]
        self.assertIn("--packed-moments", case["argv"])
        text = output(case)
        stats = evaluate(text, case, {}, 512, 100)
        self.assertEqual(stats["reuse"]["peak_live_bytes"], 300)
        for changed in [text.replace("moment_bits=8", "moment_bits=32"),
                        text.replace("reuse_profile=", "other=")]:
            with self.assertRaises(ValueError):
                evaluate(changed, case, {}, 512, 100)

    def test_exact_parity_including_warmups(self):
        base, _, block = self.cases[:3]
        stats = {base["name"]: evaluate(output(base), base, {}, 512, 100)}
        self.assertEqual(evaluate(output(block), block, stats, 500, 100)["saved_device_mib"], 12)
        for before, after in [("grad_norm=1.2300", "grad_norm=1.2301"), ("loss=1.01000", "loss=1.01001"),
                              ("optimizer=adamw", "optimizer=muon"), ("checkpoint_interval=1", "checkpoint_interval=0"),
                              ("checkpoint_blocks", "checkpoint_ffn")]:
            with self.assertRaises(ValueError):
                evaluate(output(block).replace(before, after, 1), block, stats, 500, 100)

    def test_conservative_headroom(self):
        self.assertEqual(self.cases[28]["pool_estimate_mib"], 17920)
        self.assertEqual(self.cases[40]["pool_estimate_mib"], 16928)
        self.assertTrue(self.cases[-1]["extrapolated"])
        base, replay = self.cases[:2]
        stats = {base["name"]: dict(pool_reserved_mib=7000, device_delta_mib=8100)}
        self.assertEqual(required_free(replay, stats), 9124)

    def test_busy_skip_and_host_only(self):
        base, replay = self.cases[28:30]
        sha = digest(self.probe)
        def plan(cmd, stdout, **kwargs):
            self.assertEqual(cmd[-1], "--plan-only")
            stdout.write(output(base))

        with patch.object(cli.subprocess, "run", side_effect=plan), patch.object(cli, "train") as train, \
                patch.object(cli.gpu, "turn", return_value=nullcontext(None)) as turn, \
                patch.object(cli.gpu.device, "snapshot", return_value=dict(free_mib=15000, uuid="gpu")):
            self.assertEqual(cli.perform(replay, self.root, sha, {}, True, None)["reason"], "no baseline")
            self.assertEqual(cli.perform(base, self.root, sha, {}, False, None)["status"], "host_only")
            turn.assert_not_called()
            folder = self.root/"measure"
            folder.mkdir()
            self.assertEqual(cli.perform(base, folder, sha, {}, True, None)["reason"], "headroom")
            turn.assert_called_once()
            train.assert_not_called()

    def test_one_turn_per_case_and_immutable_output(self):
        def case_for(cmd):
            return next(c for c in self.cases if c["argv"] == cmd)
        def host(cmd, stdout, **kwargs):
            stdout.write(output(case_for(cmd[:-1])))
        def train(cmd, log, sample, seconds):
            log.write_text(output(case_for(cmd)))
            return dict(peak_device_mib=500, wall_seconds=10.)
        plan = dict(cases=self.cases[:4], probe_sha256=digest(self.probe))
        with patch.object(cli.subprocess, "run", side_effect=host), patch.object(cli, "train", train), \
                patch.object(cli.gpu, "turn", return_value=nullcontext(None)) as turn, \
                patch.object(cli.gpu.device, "snapshot", return_value=dict(free_mib=15000, uuid="gpu", used_mib=100)), \
                redirect_stdout(StringIO()):
            cli.execute(plan, self.root, True)
            self.assertEqual(turn.call_count, 4)
            rows = list(map(json.loads, (self.root/"results.jsonl").read_text().splitlines()))
            self.assertEqual(rows[-1]["parity"], "matched_printed_precision")
            self.assertEqual(rows[-1]["device_delta_mib"], 400)
            with self.assertRaises(FileExistsError):
                cli.execute(plan, self.root, True)
