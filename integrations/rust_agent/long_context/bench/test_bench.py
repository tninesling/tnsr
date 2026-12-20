"""CPU fixtures. None of these tests invoke the CUDA driver or nvidia-smi."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from . import ORACLE, STEPS, compare, matrix, summarize, verify_oracle
from .__main__ import main
from . import device

SUCCESS = f"test {ORACLE} ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 493 filtered out"
GPU = dict(uuid="GPU-0", driver="test", name="test", used_mib=1024, free_mib=15000, percent=1)


def fixture(case):
    seq = case["sequence"]
    lines = [f"parameters=44577280 sequence={seq} graph_s=0.33",
             "streaming_pairs=12 statistics_bytes=12345",
             "swiglu_pairs=12 f32_mib=1000 bf16_mib=900", "setup_s=1.23"]
    if case["compare_to"]:
        lines.append("checkpoint_ffn recomputed_nodes=288 redirected_edges=180")
    for i in range(1, STEPS + 1):
        seconds = 100 if i <= 2 else (1 if i <= 7 else 0.5)
        lines.append(f"step={i} loss=1.01000 grad_norm=1.2300 seconds={seconds} "
                     f"tokens_per_s={seq / seconds:.0f} pool_used_high_mib={100+i} "
                     f"pool_reserved_high_mib={202-i}")
    return "\n".join(lines)


class Bench(unittest.TestCase):
    def test_dry_run_has_no_subprocess_and_never_replaces_artifacts(self):
        with TemporaryDirectory() as tmp, patch("subprocess.Popen") as popen:
            root = Path(tmp) / "bench"
            main(["--output", str(root)])
            with self.assertRaises(FileExistsError):
                main(["--output", str(root), "--execute-gpu"])
            popen.assert_not_called()
            plan = json.loads((root / "plan.json").read_text())
            self.assertEqual(plan["oracle"]["env"], {"TNSR_REQUIRE_CUDA": "1"})
            self.assertEqual(len(plan["cases"]), 16)
            names = set()
            for case in plan["cases"]:
                self.assertNotIn(case["name"], names)
                if case["compare_to"]:
                    self.assertIn(case["compare_to"], names)
                self.assertEqual("--window" in case["argv"], case["local_pairs"] == 9)
                self.assertEqual("--checkpoint-ffn" in case["argv"], bool(case["compare_to"]))
                names.add(case["name"])

    def test_oracle_requires_exact_passing_test(self):
        verify_oracle(SUCCESS)
        for bad in ("running 0 tests", SUCCESS.replace(" ... ok", " ... ignored"),
                    SUCCESS.replace("1 passed", "0 passed"), SUCCESS.replace(ORACLE, "other")):
            with self.assertRaises(ValueError):
                verify_oracle(bad)

    def test_timing_and_per_step_parity(self):
        control, replay = matrix("probe")["cases"][:2]
        base = dict(summarize(fixture(control), control), peak_device_mib=768)
        arm = dict(summarize(fixture(replay), replay), peak_device_mib=512)
        self.assertEqual(arm["median_tokens_per_s"], 1536)
        self.assertEqual(arm["pool_reserved_mib"], 201)
        self.assertEqual(arm["pool_used_mib"], 112)
        self.assertEqual(compare(arm, base)["saved_device_mib"], 256)
        arm["trajectory"][0]["grad_norm"] += 0.001
        with self.assertRaisesRegex(ValueError, "grad_norm mismatch at 1"):
            compare(arm, base)

    def test_invalid_probe_results_stop_experiment(self):
        case = matrix("probe")["cases"][-1]
        for key, bad in (("loss=1.01000", "loss=nan"), ("grad_norm=1.2300", "grad_norm=inf"),
                         ("step=1 ", "step=2 "), ("swiglu_pairs=12", "swiglu_pairs=11"),
                         ("streaming_pairs=12", "streaming_pairs=11"),
                         ("recomputed_nodes=288", "recomputed_nodes=0"),
                         ("graph_s=0.33", "CUDA_ERROR_OUT_OF_MEMORY")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(fixture(case).replace(key, bad, 1), case)

    def test_busy_device_never_starts_oracle(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"), patch.object(device, "sleep"), \
                patch.object(device, "run_log") as runner:
            for percent, free, pids in ((1, 15000, {456}), (99, 15000, set()), (1, 1200, set())):
                with patch.object(device, "snapshot", return_value=dict(GPU, percent=percent, free_mib=free)), \
                        patch.object(device, "compute_pids", return_value=pids), self.assertRaises(ValueError):
                    device.oracle(Path("no-dir"))
            runner.assert_not_called()

    def test_zero_oracles_abort_even_with_successful_exit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "probe"
            binary.write_text("fixture")
            artifact = dict(reason="compiler-artifact", profile={"test": True},
                            target={"name": "tnsr_cuda"}, executable="test-binary")
            with patch.object(device, "idle", return_value=GPU), \
                    patch.object(device, "measure") as measure, \
                    patch.object(device, "run_log", side_effect=[json.dumps(artifact), "running 0 tests"]) as run:
                with self.assertRaisesRegex(ValueError, "absent"):
                    device.execute(matrix(binary), root)
            measure.assert_not_called()
            last = run.call_args
            self.assertIn("--exact", last.args[0])
            self.assertEqual(last.kwargs["env"]["TNSR_REQUIRE_CUDA"], "1")
            self.assertEqual(last.kwargs["env"]["CUDA_VISIBLE_DEVICES"], GPU["uuid"])
            self.assertEqual(json.loads((root / "results.jsonl").read_text())["status"], "failed")

    def test_inflight_job_or_low_headroom_stops_own_child(self):
        plan = "streaming_pairs=12 swiglu_pairs=12 local_pairs=0"
        case = matrix("probe")["cases"][0]
        for pids, free, error in (({7, 8}, 15000, "another compute job"), ({7}, 10, "headroom")):
            child = Mock(pid=7)
            child.poll.return_value = None
            with TemporaryDirectory() as tmp, patch.object(device, "idle", return_value=GPU), \
                    patch.object(device, "run_log", return_value=plan), \
                    patch.object(device.subprocess, "Popen", return_value=child), \
                    patch.object(device, "snapshot", return_value=dict(GPU, free_mib=free)), \
                    patch.object(device, "compute_pids", return_value=pids):
                with self.assertRaisesRegex(ValueError, error):
                    device.measure(case, Path(tmp), GPU["uuid"])
                child.kill.assert_called_once_with()
                child.wait.assert_called_once_with()

    def test_fresh_cpu_children_and_telemetry(self):
        # Exercise actual process boundaries with a tiny executable fixture.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            executable = root / "fixture"
            plan = matrix(executable)
            plan["cases"] = plan["cases"][:2]
            executable.write_text(
                "#!/usr/bin/env python3\nimport sys, time\n"
                "if '--plan-only' in sys.argv:\n"
                "    print('streaming_pairs=12 swiglu_pairs=12 local_pairs=0')\n"
                "else:\n    time.sleep(0.15)\n"
                f"    print({fixture(plan['cases'][1])!r} if '--checkpoint-ffn' in sys.argv "
                f"else {fixture(plan['cases'][0])!r})\n")
            executable.chmod(0o700)
            # Our mock device reports the PID of only the fake probe being sampled.
            popen = device.subprocess.Popen
            children = []

            def launch(*args, **kwargs):
                proc = popen(*args, **kwargs)
                children.append(proc.pid)
                return proc

            with patch.object(device, "oracle", return_value={"gpu": GPU}), \
                    patch.object(device, "idle", return_value=GPU), \
                    patch.object(device, "snapshot", return_value=GPU), \
                    patch.object(device, "compute_pids", side_effect=lambda: {children[-1]}), \
                    patch.object(device.subprocess, "Popen", side_effect=launch):
                device.execute(plan, root)
            self.assertEqual(len(children), 4)
            rows = [json.loads(row) for row in (root / "results.jsonl").read_text().splitlines()]
            self.assertEqual(rows[-1]["parity"], "matched_printed_precision")
            self.assertGreater(rows[-1]["active_samples"], 0)
            self.assertGreater(rows[-1]["wall_s"], 0)


if __name__ == "__main__":
    unittest.main()
