"""Deterministic sampling schedules and no-update diagnostics with fake model outputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ..contracts import SPECIAL, Tokenizer, digest
from . import loop_data, rollouts, sample_probe


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.history = []

    def record(self, stage, family, passes, distinct, timeout=False):
        number = 1 + len(self.history)
        path = self.root/f"round-{number:04d}"/"report.json"
        path.parent.mkdir()
        statuses = ["pass"]*passes + ["wrong"]*(4-passes)
        if timeout:
            statuses[-1] = "timeout"
        group = dict(family=family, passes=passes, distinct=distinct, statuses=statuses)
        fields = dict(offset=number, seed=number*8, stats={"samples":4})
        path.write_text(json.dumps(dict(fields, groups=[group]*2, split="train")))
        self.history.append(dict(fields, round=number, stage=stage, report_sha256=digest(path)))
        return path

    def test_mixed_groups_distinguish_compiled_failures(self):
        groups = [dict(passes=1, distinct=2, shaped_mixed=True, statuses=["pass", x])
                  for x in ("wrong", "compile", "invalid", "public", "timeout")]
        report = dict(groups=groups, eligible_updates=4, stats=rollouts.summarize(groups, 2),
                      sampling_seconds=1., scoring_seconds=1., reference_seconds=1.)
        metrics = sample_probe.metrics(report)
        self.assertEqual((metrics["behavioral_mixed"], metrics["syntax_only_mixed"]), (2, 2))

    def test_history_selection_caps_and_integrity(self):
        self.record("reserved", "old", 4, 1)
        self.record("reserved", "easy", 4, 1)
        self.record("reserved", "hard", 0, 3)
        self.record("bridge", "other", 4, 1)
        report = self.record("reserved", "timeout", 0, 3, timeout=True)

        def plan(t):
            return loop_data.sampling_plan(self.root, self.history, "reserved", t)

        self.assertEqual(plan(.8), plan(.8))
        self.assertEqual([r["round"] for r in plan(.8)["sources"]], [5, 3, 2])
        self.assertEqual(plan(.8)["temperatures"], {"easy":1.2, "hard":.65})
        self.assertEqual(plan(1.4)["temperatures"]["easy"], 1.5)
        self.assertEqual(plan(.55)["temperatures"]["hard"], .5)
        self.assertEqual(loop_data.sampling_plan(self.root, [], "bridge", .8)["temperatures"], {})
        report.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "changed sampling history"):
            plan(.8)

    def test_no_adaptation_on_dev_demonstrations_or_other_stages(self):
        plan = loop_data.sampling_plan(self.root, [], "reserved", .8)
        with self.assertRaisesRegex(ValueError, "temperature"):
            loop_data.sampling_plan(self.root, [], "reserved", 2.)
        for split, offset, bridge in [("dev", 960, False), ("train", 0, False),
                                      ("train", 960, True)]:
            with self.assertRaisesRegex(ValueError, "matching Rust training pool"):
                rollouts.run(None, None, None, None, split=split, offset=offset,
                             bridge=bridge, sampling_plan=plan)

    def test_paired_probe_uses_all_candidates_and_audits_temperatures(self):
        self.record("reserved", "affine", 4, 1)
        self.record("reserved", "clamp", 0, 4)
        plan = loop_data.sampling_plan(self.root, self.history, "reserved", .8)
        codec = Tokenizer([])
        tokenizer = self.root/"tokenizer"
        codec.save(tokenizer)
        for folder in ("policy", "ref"):
            model = self.root/folder
            (model/"model").mkdir(parents=True)
            (model/"model/weights.f32").write_text(folder)
            (model/"state.json").write_text(json.dumps(dict(sequence=512, tokenizer_sha256=digest(tokenizer))))
        decoder = self.root/"decoder"
        decoder.touch()
        opt = dict(bridge=False, reward_bank=None, offset=960, limit=3, level=None)
        archive = {"model/weights.f32":digest(self.root/"policy/model/weights.f32")}
        reference = {"model/weights.f32":digest(self.root/"ref/model/weights.f32")}
        inputs = dict(tokenizer=digest(tokenizer), reference=reference)
        cases = [(123, opt), (135, dict(opt, offset=963))]
        prepared = (self.root/"policy", self.root/"ref", tokenizer, archive, inputs, 4, plan, cases)
        generations, references = [], []

        def sample(cmd, requests, workers):
            if cmd[1] == "generate":
                generations.append([r["sampling"] for r in requests])
                return [dict(version=1, id=r["id"], generated_ids=[97+i%2],
                             response_ids=[97+i%2, SPECIAL["eos"]], old_logprobs=[-.4, -.2])
                        for i, r in enumerate(requests)]
            self.assertEqual(cmd[1], "score-actions")
            references.append([r["temperature"] for r in requests])
            return [dict(r, ref_logprobs=[-.5, -.25]) for r in requests]

        out = self.root/"probe"
        scores = [dict(status="pass" if i%2 else "wrong", hidden_pass=i%2, shaped_reward=i%2)
                  for i in range(12)]
        with patch.object(sample_probe, "prepare", return_value=prepared), \
             patch.object(rollouts, "sample", sample), \
             patch.object(rollouts, "score_batch", return_value=scores), \
             patch.object(rollouts, "update") as update:
            result = sample_probe.probe(decoder, self.root/"prior", out, windows=2)
            update.assert_not_called()

        self.assertEqual([p["eligible_delta"] for p in result["comparisons"]], [0, 0])
        for run, start in zip(generations, [123, 123, 135, 135], strict=True):
            self.assertEqual([r["seed"] for r in run], list(range(start,start+12)))
        self.assertEqual([r["temperature"] for r in generations[0]], [.8]*12)
        self.assertEqual([r["temperature"] for r in generations[1]], [1.2]*4+[.65]*4+[.8]*4)
        self.assertEqual(references[1], [1.2]*2+[.65]*2+[.8]*2)
        folder = out/"01-adaptive"
        groups = [json.loads(line) for line in (folder/"groups.jsonl").read_text().splitlines()]
        self.assertEqual([g["temperature"] for g in groups], [1.2, .65, .8])
        for group in groups:
            self.assertEqual([c["reward"] for c in group["candidates"]], [0., 1., 0., 1.])
            self.assertTrue(all(c["ref_logprobs"] == [-.5, -.25] and
                                c["old_logprobs"] == [-.4, -.2] for c in group["candidates"]))

        def audit(report):
            (folder/"report.json").write_text(json.dumps(report))
            loop_data.audit(folder, report, {"temperature":.8}, dict(opt, sampling_plan=plan), 4, codec)

        report = json.loads((folder/"report.json").read_text())
        report["groups"][0]["first_seed"] += 1
        with self.assertRaisesRegex(ValueError, "seed"):
            audit(report)
        report["groups"][0]["first_seed"] -= 1
        groups[0]["temperature"] = .8
        path = folder/"groups.jsonl"
        path.write_text("".join(json.dumps(g)+"\n" for g in groups))
        report["groups_sha256"] = digest(path)
        with self.assertRaisesRegex(ValueError, "sampling temperature"):
            audit(report)
