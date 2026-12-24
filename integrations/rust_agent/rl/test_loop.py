"""CPU-only behavioral checks for the GRPO round coordinator."""
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ..contracts import SPECIAL, Tokenizer, digest
from ..evaluation.harness import render
from ..expansion import bridge
from . import loop, loop_data, rollouts
from .checkpoint import weights, tensors
from .worker_compare import tensor_errors


class Schedule(unittest.TestCase):
    def test_walk_and_fallback(self):
        history = []
        bank = Path("verified")
        for target, rate in (("bridge", 1.), ("reward-1", .9), ("reward-2", .1),
                             ("reward-1", .2), ("bridge", .1), ("reserved", .5)):
            stage, options = loop_data.window(history, 32, bank)
            self.assertEqual(stage, target)
            rows = loop_data.selected(options)
            self.assertEqual(len(rows), 32)
            self.assertTrue(all(t["split"] == "train" for t in rows))
            if stage == "reserved":
                self.assertEqual(options["offset"], 960)
                self.assertEqual(rows[0]["id"], list(loop_data.problems.tasks("train"))[960]["id"])
            if stage.startswith("reward-"):
                self.assertEqual(options["reward_bank"], bank)
                self.assertEqual({t["level"] for t in rows}, {options["level"]})
            history.append(dict(stage=stage, pass_fraction=rate, eligible=0))
        self.assertEqual(loop_data.window(history, 32, bank)[0], "bridge")
        with self.assertRaisesRegex(ValueError, "demonstration"):
            loop_data.selected(dict(options, offset=950))

    def test_tail_before_window_wrap(self):
        r = dict(stage="bridge", pass_fraction=.5, eligible=5)
        seen = []
        for n in range(6):
            _, choice = loop_data.window([r]*n, 100, None)
            seen.extend(t["id"] for t in loop_data.selected(choice))
        self.assertEqual(seen, [t["id"] for t in bridge.tasks()])
        self.assertEqual(loop_data.window([r]*6, 100, None)[1]["offset"], 0)


class LoopTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.base = root/"sft"
        self.out = root/"run"
        self.tokenizer = root/"tokenizer"
        self.trainer = root/"trainer"
        self.trainer.write_bytes(b"trainer")
        self.codec = Tokenizer([])
        self.codec.save(self.tokenizer)
        (self.base/"model").mkdir(parents=True)
        (self.base/"model/manifest.json").write_text("{}")
        (self.base/"model/weights.f32").write_bytes(b"sft")
        loop.write(self.base/"state.json", dict(schedule=dict(name="cosine"),
                                                tokenizer_sha256=digest(self.tokenizer)))
        self.inputs = list(map(str, (self.trainer, self.base, self.tokenizer, self.out)))
        self.statuses = ["wrong", "pass"]
        self.sample = self.enterContext(patch.object(rollouts, "run", side_effect=self.rollout))
        self.update = self.enterContext(patch.object(loop.subprocess, "run", side_effect=self.optim))
        self.guard = self.enterContext(patch.object(loop, "gpu_guard"))
        self.enterContext(patch.object(loop.subprocess, "check_output", return_value="--persistent --cuda"))

    def start(self, *more):
        return loop.main(loop.arguments(self.inputs + ["--samples", "2", "--limit", "1", *more]))

    def rollout(self, decoder, parent, tokenizer, folder, **settings):
        self.assertEqual(settings["split"], "train")
        self.assertEqual(settings["reference"], self.base)
        folder.mkdir()
        t, = loop_data.selected(settings)
        status = self.statuses
        entry = dict(id=t["id"], statuses=status, passes=status.count("pass"), shaped_mixed=False)
        use = len(set(status)) == 2 and "pass" in status and "timeout" not in status
        report = dict(split="train", checkpoint=str(parent), offset=settings["offset"],
                      level=settings["level"], seed=settings["seed"], temperature=settings["temperature"],
                      model_sha256=digest(weights(parent)),
                      reference_sha256=digest(self.base/"model/weights.f32"),
                      decoder_sha256=digest(decoder), tokenizer_sha256=digest(tokenizer),
                      groups=[entry], stats=rollouts.summarize([entry], len(status)),
                      eligible_updates=int(use), reference_seconds=.5, sampling_seconds=2.,
                      scoring_seconds=1., bridge_sha256=digest(bridge.__file__))
        if use:
            group = dict(id=t["id"], temperature=report["temperature"],
                         prompt_ids=render(t, self.codec)["prompt_ids"],
                         candidates=[dict(reward=int(s == "pass"), response_ids=[55, SPECIAL["eos"]],
                                          old_logprobs=[-1., -2.], ref_logprobs=[-.75, -2.])
                                     for s in status])
            path = folder/"groups.jsonl"
            path.write_text(json.dumps(group)+"\n")
            report["groups_sha256"] = digest(path)
        loop.write(folder/"report.json", report)
        return report

    def optim(self, cmd, **kwargs):
        self.assertIn("--persistent", cmd)
        self.assertEqual(cmd[1], "grpo")
        parent, tokenizer, groups, child = map(Path, cmd[2:6])
        step = 0 if parent == self.base else loop.read(parent/"state.json")["step"]
        state = dict(schedule=dict(name="grpo", parent_weights_sha256=digest(weights(parent))),
                     dataset_sha256=digest(groups), tokenizer_sha256=digest(tokenizer),
                     step=step+int(cmd[cmd.index("--epochs")+1]),
                     optimizer=dict(cuda="--cuda" in cmd, model_only=False))
        child.mkdir()
        loop.write(child/"state.json", state)
        if getattr(self, "native", False):
            loop.write(child/"config.json", {})
            header = b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}  '
            for name in ("model", "optimizer"):
                (child/f"{name}.safetensors").write_bytes(
                    struct.pack("<Q", len(header))+header+struct.pack("<f", step+1))
            files = {p.name: dict(length=p.stat().st_size, sha256=digest(p)) for p in child.iterdir()}
            layout = dict(groups=dict(w="train"))
            loop.write(child/"checkpoint.json", dict(schema="tnsr.safetensors.v1",
                       kind="training", application="rust-grpo", model=layout, optimizer=layout,
                       files=files))
            (child/"checkpoint.sha256").write_text(digest(child/"checkpoint.json"))
            return
        files = ["state.json"]
        for name in ("model", "optimizer"):
            (child/name).mkdir()
            for filename in ("manifest.json", "weights.f32"):
                (child/name/filename).write_text(str(step+1))
                files.append(name+"/"+filename)
        loop.write(child/"grpo.json", {k:digest(child/k) for k in files})

    def test_native_resume_keeps_model_and_bundle_identities(self):
        self.native = True
        first = self.start("--run", "--rounds", "1")
        path = Path(first["checkpoint"])
        hashes = first["history"][0]["archive"]
        self.assertEqual(hashes["checkpoint.json"], digest(path/"checkpoint.json"))
        second = self.start("--run", "--resume")
        self.assertEqual(second["history"][1]["parent"], digest(weights(path)))
        other = Path(second["checkpoint"])
        info, data = tensors(weights(other))
        self.assertEqual(info["w"]["shape"], [1])
        self.assertEqual(struct.unpack("<f", data), (2.0,))
        self.assertEqual(tensor_errors(weights(path), weights(other))["max_abs"], 1.0)
        (other/"optimizer.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.start("--run", "--resume")
        self.assertEqual(self.update.call_count, 2)

    def test_preview(self):
        with patch("builtins.print"):
            self.start("--cuda")
        self.guard.assert_not_called()
        self.assertFalse(self.out.exists())
        self.sample.assert_not_called()

    def test_worker_options_require_capable_trainer(self):
        for flags in (["--resident"], ["--resident-reference"], ["--adaptive-temperature", "--temperature", "4"]):
            with self.assertRaises(ValueError):
                self.start(*flags)
        with patch.object(loop.subprocess, "check_output", return_value="--persistent --cuda --worker --batch-size"), patch("builtins.print"):
            self.start("--cuda", "--cuda-inference", "64", "--resident", "--resident-reference", "16")
            with self.assertRaisesRegex(ValueError, "resident-reference"):
                self.start("--cuda", "--cuda-inference", "64", "--resident", "--resident-reference", "129")
        self.sample.assert_not_called()
        self.update.assert_not_called()

    def test_chain_skip_and_resume(self):
        first = self.start("--run", "--rounds", "1", "--epochs", "2")
        self.assertEqual(first["optimizer_step"], 2)
        self.assertGreater(first["history"][0]["sampled_kl"], 0)
        self.statuses = ["timeout", "pass"]
        second = self.start("--run", "--resume", "--epochs", "2")
        self.assertEqual(second["checkpoint"], first["checkpoint"])
        self.assertEqual(second["updates"], 1)
        self.statuses = ["wrong", "pass"]
        final = self.start("--run", "--resume", "--rounds", "3", "--epochs", "2")
        self.assertEqual(final["updates"], 2)
        self.assertEqual(final["optimizer_step"], 4)
        self.assertEqual([m.kwargs["seed"] for m in self.sample.call_args_list], [1219, 1221, 1223])
        self.assertEqual(self.sample.call_args.args[1], Path(first["checkpoint"]))
        self.assertEqual(self.update.call_count, 2)
        self.guard.assert_not_called()

    def test_all_ties_and_gpu_guard(self):
        self.statuses = ["wrong", "wrong"]
        result = self.start("--run", "--cuda")
        self.assertEqual(result["checkpoint"], str(self.base))
        self.assertEqual(result["updates"], 0)
        self.assertEqual(result["history"][1]["stage"], "reserved")
        self.update.assert_not_called()
        self.guard.assert_called_once()
        self.guard.side_effect = ValueError("busy")
        with self.assertRaisesRegex(ValueError, "busy"):
            self.start("--run", "--cuda", "--resume", "--rounds", "3")
        self.assertEqual(self.sample.call_count, 2)

    def test_corrupt_reference_or_tokens(self):
        for key in ("reference_sha256", "split", "groups_sha256"):
            def tamper(*a, **kw):
                report = self.rollout(*a, **kw)
                report[key] = "bad"
                loop.write(a[3]/"report.json", report)
                return report
            self.sample.side_effect = tamper
            with self.assertRaises(ValueError):
                self.start("--run", *(["--resume"] if self.out.exists() else []))
        self.update.assert_not_called()
        self.assertEqual(loop.read(self.out/"progress.json")["rounds"], 0)

    def test_failed_update_no_partial_publish(self):
        self.update.side_effect = RuntimeError("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.start("--run")
        self.assertFalse((self.out/"round-0001").exists())
        self.update.side_effect = self.optim
        self.start("--run", "--resume")
        self.assertEqual(self.sample.call_count, 3)
        self.assertEqual(self.update.call_count, 3)

    def test_resume_guard(self):
        first = self.start("--run", "--rounds", "1")
        with self.assertRaisesRegex(ValueError, "configuration"):
            self.start("--run", "--resume", "--beta", "0.02")
        path = Path(first["checkpoint"])/"optimizer/weights.f32"
        path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.start("--run", "--resume")
        self.assertEqual(self.update.call_count, 1)

    def test_recover_commit_before_progress_write(self):
        self.start("--run", "--rounds", "1")
        previous = loop.read(self.out/"progress.json")
        self.start("--run", "--resume")
        loop.write(self.out/"progress.json", previous)
        done = self.start("--run", "--resume")
        self.assertEqual(done["rounds"], 2)
        self.assertEqual(self.update.call_count, 2)
        (self.out/"round-0001/groups.jsonl").write_text("changed")
        with self.assertRaisesRegex(ValueError, "changed groups"):
            self.start("--run", "--resume")

    def test_busy_between_sampling_and_cuda_update(self):
        self.guard.side_effect = [None, ValueError("busy")]
        with self.assertRaisesRegex(ValueError, "busy"):
            self.start("--run", "--cuda")
        self.guard.assert_called()
        self.sample.assert_called_once()
        self.update.assert_not_called()
        self.assertFalse((self.out/"round-0001").exists())

    def test_timeout_cannot_produce_optimizer_group(self):
        def tamper(*a, **kw):
            report = self.rollout(*a, **kw)
            row = report["groups"][0]
            row["statuses"][0] = "timeout"
            report["stats"] = rollouts.summarize([row], 2)
            loop.write(a[3]/"report.json", report)
            return report
        self.sample.side_effect = tamper
        with self.assertRaisesRegex(ValueError, "inconsistent reward"):
            self.start("--run")
        self.update.assert_not_called()

    def test_well_formed_misattributed_group_rejected(self):
        def tamper(*a, **kw):
            report = self.rollout(*a, **kw)
            groups = a[3]/"groups.jsonl"
            item = loop.read(groups)
            item["prompt_ids"] = [100, 101]
            groups.write_text(json.dumps(item)+"\n")
            report["groups_sha256"] = digest(groups)
            loop.write(a[3]/"report.json", report)
            return report
        self.sample.side_effect = tamper
        with self.assertRaisesRegex(ValueError, "wrong prompt"):
            self.start("--run")
        self.update.assert_not_called()
