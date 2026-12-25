"""Exercise the comparison gates with recorded-format data only."""
import argparse
import json
import unittest
from unittest.mock import patch

from . import compare_swiglu as harness


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(gpu=False, ptx=False, require_identical_ptx=False)
        self.info = dict(shape=[2, 3], elements=6, abi=[["in:F32"], ["out:F32"]],
                         ptx_sha256="a" * 64, automatic_selection=False)

    @patch.object(harness.subprocess, "run")
    def test_offline_does_not_request_gpu_or_accept_fallback(self, run):
        run.return_value.stdout = json.dumps(self.info)
        harness.probe("example", (2, 3), self.args)
        self.assertNotIn("--gpu", run.call_args.args[0])
        with self.assertRaisesRegex(ValueError, "generated route"):
            harness.probe("example", (2, 3), self.args, ["--generated"])
        with self.assertRaisesRegex(ValueError, "shape"):
            harness.probe("example", (3, 2), self.args)

    def test_abi_and_identity(self):
        other = dict(self.info, ptx_sha256="b" * 64)
        with self.assertRaisesRegex(ValueError, "contract"):
            harness.compare(self.info, dict(other, abi=[]), self.args)
        self.args.require_identical_ptx = True
        self.assertFalse(harness.compare(self.info, other, self.args)["passed"])

    def test_throughput_and_storage(self):
        self.args.gpu = True
        ref = dict(self.info, median_us=95, samples=20, repeats=32, preallocated_bytes=144)
        for latency, size, passed in [(100, 144, True), (101, 144, False), (95, 148, False)]:
            test = dict(ref, median_us=latency, preallocated_bytes=size)
            self.assertEqual(harness.compare(ref, test, self.args)["passed"], passed)

    @patch.object(harness.subprocess, "run")
    def test_fail_closed_without_qualified_timings(self, run):
        self.args.gpu = True
        for qualified, duration in [(False, 1.0), (True, 0.0), (True, float("nan"))]:
            row = dict(variant="fused", samples_us=[duration, 1.0], preallocated_bytes=144)
            timing = dict(qualified=qualified, results=[row], repeats=3)
            run.return_value.stdout = json.dumps(self.info) + "\n" + json.dumps(timing)
            with self.assertRaises(ValueError):
                harness.probe("example", (2, 3), self.args)
