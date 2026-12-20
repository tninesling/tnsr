"""Check the interpreter, reward split, on-policy recording and tampering checks."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ..contracts import SPECIAL, Tokenizer, digest
from ..rl import loop_data, rollouts
from . import pack, reward, verify
from .exercises.generate import generate, records
from .simulate import simulate, Unsupported


class Language(unittest.TestCase):
    def test_reference_parity(self):
        count = 0
        for split in verify.SPLITS:
            for row, hidden in records(split):
                for fixture in (row, hidden):
                    self.assertEqual(simulate(fixture["files"], row["answer"]), fixture["stdout"])
                    count += 1
        self.assertEqual(count, 5040)

    def test_alternate_and_counterfactual(self):
        task = dict(cases=[({"in.tsv": "a\t1\na\t2\n"}, "a\n"),
                           ({"in.tsv": "b\t1\na\t0\n"}, "a\nb\n")])
        edits = ["cut -f1 in.tsv | sort | uniq", "cut -f1 in.tsv | sort -u",
                 "cut -f1 in.tsv | head -n 1", "cat in.tsv", "cat in.tsv\nexit",
                 "cat /etc/passwd", "", "cut -f1 in.tsv | sort | uniq"]
        scores = reward.score_batch([(task, e) for e in edits])
        self.assertEqual([s["status"] for s in scores],
                         ["pass", "pass", "public", "wrong", "invalid", "unsupported", "invalid", "pass"])
        self.assertEqual([s["reward"] for s in scores], [1, 1, 0, 0, 0, 0, 0, 1])

    def test_unsupported(self):
        with patch("subprocess.run", side_effect=AssertionError("no shell")):
            for cmd in ["cat ../a", "cat *", "cat a > result", "cat a | bash",
                        "cat a; echo oops", "cat $(pwd)", "cat a\0", "cat a" + " | cat"*8]:
                with self.assertRaises(Unsupported):
                    simulate({"a": "hi\n"}, cmd)
        self.assertEqual(simulate({"a": "hi\n"}, "wc -l a"), "1 a\n")


class Adapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.tok = cls.root / "tokenizer.json"
        cls.codec = Tokenizer([])
        cls.codec.save(cls.tok)
        cls.checkpoint = cls.root / "model-parent"
        (cls.checkpoint / "model").mkdir(parents=True)
        (cls.checkpoint / "model/weights.f32").write_bytes(b"weights")
        (cls.checkpoint / "state.json").write_text(json.dumps(
            dict(sequence=512, tokenizer_sha256=digest(cls.tok))))
        folder = cls.root / "exercises"
        with redirect_stdout(io.StringIO()):
            generate(folder)
        report = cls.root / "reports/verification.json"
        report.parent.mkdir()
        # Structural stub. The parity test above independently checks all generated answers.
        report.write_text(json.dumps(dict(script=digest(verify.__file__),
                                          inputs={p.name: digest(p) for p in folder.glob("*.jsonl")},
                                          splits=dict(train=dict(rows=1920), dev=dict(rows=300)))))
        pack.pack(folder, report, cls.tok, cls.root / "commands-512")

    def test_reserved(self):
        tasks, _ = reward.load(self.root, "train", self.tok)
        self.assertEqual(len(tasks), 320)
        self.assertEqual(len({t["family"] for t in tasks[:20]}), 5)
        self.assertTrue(all("answer" not in t for t in tasks))
        self.assertEqual(len(reward.load(self.root, "dev", self.tok)[0]), 300)
        with self.assertRaises(ValueError):
            reward.load(self.root, "test", self.tok)
        path = self.root / "commands-512/reward-ids.json"
        data = path.read_bytes()
        try:
            path.write_text("[]")
            with self.assertRaises(ValueError):
                reward.load(self.root, "train", self.tok)
        finally:
            path.write_bytes(data)

    def test_audited_update(self):
        task = reward.load(self.root, "train", self.tok)[0][0]
        gold = next(r for r, _ in records("train") if r["id"] == task["id"])
        prompt = reward.render(task, self.codec)["prompt_ids"]
        row = pack.command_row(gold, self.codec, 512)
        self.assertEqual(prompt, row["tokens"][:len(prompt)])

        def sample(cmd, requests, workers):
            replies = []
            for i, req in enumerate(requests):
                self.assertEqual(req["prompt_ids"], prompt)
                self.assertTrue({"cases", "answer", "stdout", "files"}.isdisjoint(req))
                if cmd[1] == "score-actions":
                    replies.append(dict(req, ref_logprobs=[-1.] * len(req["response_ids"])))
                else:
                    ids = self.codec.encode((gold["answer"] if i == 0 else "unrecognized").encode())
                    replies.append(dict(id=req["id"], version=1, generated_ids=ids,
                                        response_ids=ids + [SPECIAL["eos"]],
                                        old_logprobs=[-1.] * (len(ids)+1)))
            return replies

        out = self.root / "replay"
        with patch.object(rollouts, "sample", sample), redirect_stdout(io.StringIO()):
            report = rollouts.run(self.tok, self.checkpoint, self.tok, out, split="train",
                                  samples=2, limit=1, bash_bank=self.root, reference=self.checkpoint)
        options = dict(tokenizer=self.tok, bash_bank=self.root, offset=0, limit=1,
                       fingerprint=report["bash_sha256"])
        self.assertEqual(report["eligible_updates"], 1)
        self.assertEqual(loop_data.audit(out, report, {}, options, 2, self.codec), 0.)
        groups = out / "groups.jsonl"
        g = json.loads(groups.read_bytes())
        g["candidates"][0]["response_ids"][0] = ord("?")
        groups.write_text(json.dumps(g) + "\n")
        report["groups_sha256"] = digest(groups)
        (out/"report.json").write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "action reward mismatch"):
            loop_data.audit(out, report, {}, options, 2, self.codec)

    def test_no_update_on_tied_rewards(self):
        from ..rl import loop
        out = self.root / "skip"
        (self.checkpoint / "model/manifest.json").write_text("{}")
        (self.checkpoint / "state.json").write_text(json.dumps(
            dict(sequence=512, tokenizer_sha256=digest(self.tok), schedule=dict(name="cosine"))))

        def tied(cmd, requests, workers):
            return [dict(version=1, id=req["id"], generated_ids=[], response_ids=[SPECIAL["eos"]],
                         old_logprobs=[-1.]) for req in requests]

        args = loop.arguments(list(map(str, (self.tok, self.checkpoint, self.tok, out))) +
                              ["--bash-bank", str(self.root), "--rounds", "1", "--limit", "2",
                               "--samples", "2", "--run"])
        with patch.object(loop.subprocess, "check_output", return_value="--persistent"), \
                patch.object(rollouts, "sample", tied), patch.object(loop, "update") as update, \
                redirect_stdout(io.StringIO()):
            result = loop.main(args)
            self.assertEqual(result["attempts"], 4)
            self.assertEqual(result["updates"], 0)
            self.assertFalse((out / "round-0001/groups.jsonl").exists())
            args.resume = True
            args.rounds = 2
            resumed = loop.main(args)
            self.assertEqual([r["offset"] for r in resumed["history"]], [0, 2])
            self.assertEqual(resumed["checkpoint"], str(self.checkpoint))
            update.assert_not_called()
