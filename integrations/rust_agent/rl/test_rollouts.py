import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from ..contracts import SPECIAL, digest
from . import overnight, rollouts


class RolloutTests(unittest.TestCase):
    def test_stop_and_behavior_alignment(self):
        codec = Mock(vocab_size=500)
        codec.decode.return_value = b"x"
        req = dict(id="a", return_logprobs=True, max_new_tokens=2, stop_ids=[SPECIAL["eos"]])
        reply = dict(version=1, id="a", generated_ids=[120], response_ids=[120, SPECIAL["eos"]],
                     old_logprobs=[-1., -2.])
        self.assertEqual(rollouts.completion(codec, req, reply), "x")
        for changes in [dict(id="wrong"), dict(old_logprobs=[-1., float("nan")]),
                        dict(response_ids=[120]), dict(generated_ids=[SPECIAL["eos"]])]:
            with self.assertRaises(ValueError):
                rollouts.completion(codec, req, dict(reply, **changes))
        codec.decode.return_value = b"\xff"
        self.assertEqual(rollouts.completion(codec, req, reply), "")

    def test_only_training_writes_updates(self):
        def sample(command, requests, workers):
            for r in requests:
                self.assertEqual(bool(r.get("return_logprobs")), self.split == "train")
                self.assertTrue({"checks", "answer", "hidden"}.isdisjoint(r))
            return [dict(id=q["id"], version=1, generated_ids=[120],
                         response_ids=[120, SPECIAL["eos"]], old_logprobs=[-2., -1.])
                    for q in requests]

        with TemporaryDirectory() as tmp, patch.object(rollouts.Tokenizer, "load") as load, \
                patch.object(rollouts, "sample", sample), patch.object(rollouts, "score_batch") as score:
            root = Path(tmp)
            tokenizer = root/"tokenizer"
            tokenizer.write_text("codec")
            (root/"state.json").write_text(json.dumps(dict(sequence=512, tokenizer_sha256=digest(tokenizer))))
            (root/"model").mkdir()
            (root/"model/weights.f32").touch()
            load.return_value = Mock(vocab_size=500)
            load.return_value.encode.return_value = [100]
            load.return_value.decode.return_value = b"x"
            for name, split, failed, expected in [("dev", "dev", "wrong", False),
                                                  ("mixed", "train", "wrong", True),
                                                  ("timeout", "train", "timeout", False),
                                                  ("tie", "train", "pass", False)]:
                self.split = split
                score.return_value = [dict(status=s, shaped_reward=float(s == "pass"),
                                           hidden_pass=s == "pass") for s in ("pass", failed)]
                report = rollouts.run(tokenizer, root, tokenizer, root/name, split, limit=1, samples=2)
                groups = root/name/"groups.jsonl"
                self.assertEqual(groups.exists(), expected)
                if expected:
                    record = json.loads(groups.read_bytes())
                    self.assertEqual([r["reward"] for r in record["candidates"]], [1., 0.])
                    groups.write_text("changed")
                    with self.assertRaisesRegex(ValueError, "changed"):
                        rollouts.update(tokenizer, root, tokenizer, root/name, report)
                if split == "dev":
                    with self.assertRaisesRegex(ValueError, "development"):
                        rollouts.update(tokenizer, root, tokenizer, root/name, report)


class LaunchTests(unittest.TestCase):
    def test_resume_uses_additional_steps(self):
        args = overnight.command("bin", "pack", Path("run/focused"), "base", 250, 1000)
        self.assertEqual(args[args.index("--steps")+1], "750")
        self.assertEqual(args[args.index("--resume")+1], "run/focused/step-250")
        self.assertNotIn("--init-from", args)
        self.assertNotIn("--validate-initial", args)

    def test_losses(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"metrics"
            rows = [dict(step=250, split="validation", group=i, loss=2.) for i in range(2)]
            path.write_text("\n".join(map(json.dumps, rows)))
            groups = ["english", "rust"]
            self.assertEqual(overnight.validation(path, 250, groups), dict(english=2., rust=2.))
            with self.assertRaisesRegex(ValueError, "rust loss"):
                overnight.validation(path, 250, groups, dict(english=2., rust=1.))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                overnight.validation(path, 100, groups)

    def test_previous_segment_utilization(self):
        with patch.object(overnight, "sleep") as sleep, patch.object(
                overnight.subprocess, "check_output", side_effect=["619, 84", "620, 3", ""]):
            overnight.gpu_guard()
            sleep.assert_called_once_with(1)
        with patch.object(overnight, "sleep"), patch.object(
                overnight.subprocess, "check_output", return_value="620, 84"):
            with self.assertRaisesRegex(ValueError, "busy"):
                overnight.gpu_guard()

    def test_occupied_gpu(self):
        with patch.object(overnight.subprocess, "check_output", side_effect=["800, 0", "131, forty_five, 100"]):
            with self.assertRaisesRegex(ValueError, "active GPU"):
                overnight.gpu_guard()
        with patch.object(overnight.subprocess, "check_output", return_value="3000, 0"):
            with self.assertRaisesRegex(ValueError, "busy"):
                overnight.gpu_guard()

    def test_plan_does_not_launch(self):
        with TemporaryDirectory() as tmp, patch.object(overnight, "prepare", return_value=[]), \
                patch.object(overnight, "gpu_guard") as guard:
            root = Path(tmp)
            overnight.main(root, None, None, None, root/"out", False)
            guard.assert_not_called()

    def test_resume_validates_prefix_and_preserves_baseline(self):
        plan = [("focused", ["english", "rust"], [250, 1000], [["first"], ["second"]])]
        with TemporaryDirectory() as tmp, patch.object(overnight, "prepare", return_value=plan), \
                patch.object(overnight, "gpu_guard"), patch.object(overnight, "score") as score, \
                patch.object(overnight.subprocess, "run") as train:
            store = Path(tmp)
            out = store/"out"
            suite = store/"rust-data/eval"
            suite.mkdir(parents=True)
            cp = out/"focused/step-250"
            (cp/"optimizer").mkdir(parents=True)
            (cp/"state.json").write_text(json.dumps(dict(step=250)))
            for name in ("dev.jsonl", "manifest.json"):
                (suite/name).touch()
                (out/name).touch()

            def rows(step, loss):
                return "".join(json.dumps(dict(step=step, split="validation", group=i,
                                              loss=loss))+"\n" for i in range(2))

            prefix = out/"focused-250.jsonl"
            prefix.write_text(rows(0, 1.)+rows(250, 1.1))
            # 1.20 is within 15% of 1.10 but exceeds the original baseline by 20%.
            (out/"focused-1000.jsonl").write_text(rows(1000, 1.2))
            with self.assertRaisesRegex(ValueError, "english loss"):
                overnight.main(store, None, None, None, out, True, resume_focused=250)
            self.assertEqual(train.call_count, 1)
            self.assertEqual(train.call_args.args[0], ["second"])
            score.assert_not_called()
            self.assertEqual(prefix.read_text(), rows(0, 1.)+rows(250, 1.1))
            with self.assertRaisesRegex(ValueError, "later attempt exists"):
                overnight.main(store, None, None, None, out, True, resume_focused=250)
