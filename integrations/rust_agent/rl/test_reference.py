"""Reference-policy scoring and grouped CPU decode invariants."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from ..contracts import SPECIAL, digest
from . import rollouts


class ReferenceTests(unittest.TestCase):
    def test_lanes_keep_prompts_together_and_restore_order(self):
        requests = [dict(id=str(i), prompt_ids=[p]) for i,p in enumerate([1,1,2,2,3,3,4,4])]
        lanes = []
        def echo(cmd, input, **kwargs):
            lanes.append([json.loads(line)["prompt_ids"][0] for line in input.splitlines()])
            return Mock(stdout=input)
        with patch.object(rollouts.subprocess, "run", echo):
            self.assertEqual(rollouts.sample(["fake"], requests, 2), requests)
            self.assertCountEqual(lanes, [[1,1,3,3], [2,2,4,4]])
            self.assertEqual(rollouts.sample(["fake"], requests[:2], 3), requests[:2])
            self.assertEqual(rollouts.sample(["fake"], [], 2), [])

    def test_deduplicates_only_matching_prefix_temperature_and_actions(self):
        eos = SPECIAL["eos"]
        keys = [(1, .8, [42, eos]), (1, .8, [42, eos]), (2, .8, [42, eos]),
                (1, .4, [42, eos]), (1, .8, [42])]
        groups = [dict(prompt_ids=[p], temperature=t, candidates=[dict(response_ids=r)])
                  for p,t,r in keys]
        def fake(command, requests, workers):
            self.assertEqual(command, ["agent", "score-actions", "sft", "tok"])
            self.assertEqual(len(requests), 4)
            return [dict(req, ref_logprobs=[-i-1]*len(req["response_ids"]))
                    for i,req in enumerate(requests)]
        with patch.object(rollouts, "sample", fake):
            self.assertEqual(rollouts.score_reference("agent", "sft", "tok", groups, 1), 4)
        self.assertEqual([g["candidates"][0]["ref_logprobs"] for g in groups],
                         [[-1,-1], [-1,-1], [-2,-2], [-3,-3], [-4]])

    def test_cuda_keeps_one_owner_for_both_passes(self):
        with patch.object(rollouts, "sample") as sample:
            for mode in ("generate", "score-actions"):
                rollouts.infer("agent", mode, "ckpt", "tok", ["req"], 3, 32)
                sample.assert_called_with(["agent", mode, "ckpt", "tok", "--cuda", "--batch-size", "32"],
                                          ["req"], 1)
            with self.assertRaisesRegex(ValueError, "batch"):
                rollouts.infer("agent", "generate", "ckpt", "tok", [], 3, 129)

    def test_invalid_scores(self):
        group = dict(prompt_ids=[257], temperature=.8, candidates=[dict(response_ids=[10,258])])
        reply = dict(version=1, id="0", response_ids=[10,258], ref_logprobs=[-1,-2])
        for change in (dict(id="1"), dict(response_ids=[258,10]), dict(ref_logprobs=[-1]),
                       dict(ref_logprobs=[0,1]), dict(ref_logprobs=[0,float("nan")])):
            with patch.object(rollouts, "sample", return_value=[dict(reply, **change)]):
                with self.assertRaisesRegex(ValueError, "invalid reference"):
                    rollouts.score_reference("agent", "sft", "tok", [group], 2)
        self.assertNotIn("ref_logprobs", group["candidates"][0])

    def test_frozen_checkpoint_scored_only_for_mixed_train_groups(self):
        with TemporaryDirectory() as tmp, patch.object(rollouts.Tokenizer, "load") as load, \
                patch.object(rollouts, "sample") as sample, patch.object(rollouts, "score_batch") as score:
            root = Path(tmp)
            tok = root/"tokenizer"
            tok.write_text("codec")
            load.return_value = Mock(vocab_size=500)
            load.return_value.encode.return_value = [100]
            load.return_value.decode.return_value = b"x"
            for path in (root/"parent", root/"ref"):
                (path/"model").mkdir(parents=True)
                (path/"model/weights.f32").write_text(path.name)
                (path/"state.json").write_text(json.dumps(dict(sequence=512, tokenizer_sha256=digest(tok))))
            def fake(command, requests, workers):
                if command[1] == "generate":
                    return [dict(id=q["id"], version=1, generated_ids=[120],
                                 response_ids=[120, SPECIAL["eos"]], old_logprobs=[-2., -1.])
                            for q in requests]
                self.assertEqual(command[2], root/"ref")
                return [dict(q, ref_logprobs=[-3., -2.]) for q in requests]
            sample.side_effect = fake
            def run(name, split="train"):
                return rollouts.run(tok, root/"parent", tok, root/name, split, limit=1, samples=2,
                                    reference=root/"ref")
            for n in (0, 1):
                sample.reset_mock()
                score.return_value = [dict(status=s, shaped_reward=float(s == "pass"),
                                           hidden_pass=s == "pass")
                                      for s in ("pass", "wrong" if n else "pass")]
                report = run(str(n))
                self.assertEqual(report["reference_sha256"], digest(root/"ref/model/weights.f32"))
                self.assertEqual(report["reference_trajectories"], n)
                self.assertEqual(sample.call_count, 1+n)
            record = json.loads((root/"1/groups.jsonl").read_bytes())
            self.assertEqual(record["candidates"][0]["ref_logprobs"], [-3., -2.])
            self.assertEqual(record["candidates"][0]["old_logprobs"], [-2., -1.])
            with self.assertRaisesRegex(ValueError, "training only"):
                run("dev", "dev")
            (root/"ref/state.json").write_text(json.dumps(dict(sequence=512, tokenizer_sha256="other")))
            with self.assertRaisesRegex(ValueError, "reference tokenizer"):
                run("bad")
