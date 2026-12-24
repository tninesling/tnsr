"""Exercise the request protocol and device guard without a CUDA dependency."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import overnight
from .worker import OptimizerWorker, ReferenceWorker


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.script = self.root/"fake.py"
        self.script.write_text("""import sys,json
for i,line in enumerate(sys.stdin,1):
    req=json.loads(line)
    assert req['groups'] == 'groups' + str(i)
    assert req['output'] == 'child' + str(i)
    print('profiling', file=sys.stderr, flush=True)
    print(json.dumps(dict(worker='ok',step=i,reused=i>1)),flush=True)
""")

    def request(self, worker, step, **options):
        with (self.root/f"log{step}").open("x") as log:
            worker.update([sys.executable, str(self.script), "parent", "tok",
                           f"groups{step}", f"child{step}"], log, step, **options)

    def test_two_updates_share_one_process(self):
        with OptimizerWorker() as worker:
            self.assertIsNone(worker.pid)
            self.request(worker, 1)
            proc = worker.process
            self.assertFalse(worker.last["reused"])
            self.request(worker, 2)
            self.assertEqual(proc.pid, worker.pid)
            self.assertTrue(worker.last["reused"])
        self.assertEqual(proc.returncode, 0)
        self.assertIsNone(worker.pid)
        self.assertIn("profiling", (self.root/"log2").read_text())

    def test_reap_worker_after_error(self):
        for i, (script, error) in enumerate([
            ("import sys; print('bad checkpoint', file=sys.stderr)", RuntimeError),
            ("print('{\"worker\":\"ok\",\"step\":99}',flush=True)", ValueError),
            ("import time; time.sleep(20)", TimeoutError),
        ]):
            self.script.write_text("input()\n" + script)
            with self.subTest(script=script), self.assertRaises(error):
                with OptimizerWorker() as worker:
                    self.request(worker, i + 1, timeout=.5)
            self.assertIsNone(worker.pid)

    def test_reference_keeps_order_across_short_and_full_batches(self):
        self.script.write_text("#!" + sys.executable + "\n" + """import sys,json
for line in sys.stdin:
    batch = json.loads(line)
    assert 1 <= len(batch) <= 2
    print(json.dumps(batch),flush=True)
""")
        self.script.chmod(0o700)
        with ReferenceWorker(2) as ref:
            self.assertEqual(ref.score(self.script, "base", "tok", [0]), [0])
            first = ref.pid
            self.assertEqual(ref.score(self.script, "base", "tok", [1, 2, 3]), [1, 2, 3])
            self.assertEqual(first, ref.pid)
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                ref.score(self.script, "other", "tok", [4])

    def test_guard_excludes_only_the_live_worker(self):
        with patch.object(overnight.subprocess, "check_output",
                          side_effect=["8512, 1", "42, rust_agent, 8192"]):
            overnight.gpu_guard(owner_pids={42})
        for jobs in ["42, rust_agent, 8192\n77, forty_five, 100",
                     "77, rust_agent, 8192", "42, rust_agent, 4096"]:
            with self.subTest(jobs=jobs), patch.object(
                    overnight.subprocess, "check_output", side_effect=["8512, 1", jobs]):
                with self.assertRaises(ValueError):
                    overnight.gpu_guard(owner_pids={42})
