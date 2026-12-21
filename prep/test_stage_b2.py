"""Offline tests for B_2. Slurm is stubbed and no model downloads are required."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import stage_b2 as s
import submit_stage_b2 as sub


class Toy:
    def decode(self, ids):
        return "".join("a2bcd5efgh"[i] for i in ids)

    def batch_decode(self, batches):
        return [self.decode(ids) for ids in batches]

    def __call__(self, texts, **kw):
        return {"input_ids": [list(t) for t in texts]}


class B2(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_replay_and_protection(self):
        tok = Toy()
        ex = dict(idx=7, key="i7", n=10, reason=list(range(10)), full_count=10, target=7,
                  question="q", gold="9", response_reason="a2bcd5efgh", response_answer='{"answer": 9}')
        rec = dict(path=[1, 3, 2], seconds=[1]*3, n_del=3, logprobs=[-i for i in range(10)])
        with patch.object(s.bs, "render_stats", return_value={}), patch.object(s.b, "boundary_problems", return_value=[]), \
                patch.object(s.bs, "random_order", return_value=list(range(10))):
            rows, sel = s.select(ex, rec, tok, tok)
            old, _ = s.b.select_rows(ex, rec["path"], rec["logprobs"], tok, tok)
            self.assertEqual({c: rows[c] for c in old}, old)
            self.assertEqual(set(rows) - set(old), set(s.NEW))
            for c, row in rows.items():
                self.assertEqual(row["mistral_reasoning_tokens"], int(c[-2:]) // 10)
                self.assertTrue(row["target"].endswith(ex["response_answer"]))
            self.assertEqual(rows[s.PROTECTED]["target"], '2d5efgh{"answer": 9}')
            self.assertEqual(sel["protected_tokens"], 2)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                s.select(ex, dict(rec, path=[1], seconds=[1], n_del=1), tok, tok)

    def test_comparison(self):
        folder = self.folder
        ev = folder / "eval"
        ev.mkdir()
        for d, arms in ((folder, s.NEW), (folder / s.SOURCE, s.b.CONDITIONS)):
            (d / "data").mkdir(parents=True)
            s.save(d / "data/summary.json", dict(conditions={c: {} for c in arms}))

        def emit(tag, score):
            rs = [dict(idx=i, gold="1", qhash=str(i), correct=i < score) for i in range(10)]
            (ev / (tag + ".jsonl")).write_text("".join(json.dumps(x)+"\n" for x in rs))
            s.save(ev / (tag + ".summary.json"), dict(n=10, correct=score, accuracy=score/10, label=tag,
                   config=s.es.CONFIG, parse_rate=1, truncated=0, repeated=0, lenient_correct=score,
                   lenient_not_strict=0, output_tokens=dict(mean=3)))

        emit(s.BASE, 3)
        for c in ("full", "answer") + s.NEW + s.b.CONDITIONS:
            for e in range(1, 6):
                emit(s.label(c, e), {"full": 10, "answer": 0}.get(c, 6 if e == 2 else 5))
        with patch.object(s.es, "N_DEV", 10), contextlib.redirect_stdout(io.StringIO()):
            s.compare(folder, folder)
        r = s.read(folder / "stage_b2.json")
        self.assertEqual(r["best_dev_descriptive"][s.PROTECTED]["epoch"], 2)
        self.assertEqual(r["gain_retained"][s.PROTECTED], .5)
        self.assertIn(s.label(s.PROTECTED) + ":" + s.label("random_70"), r["pairs"])
        self.assertEqual(len(r["summaries"]), 61)

    def test_submission(self):
        jobs = []

        def fake(tool, *args):
            if tool == "squeue":
                return ""
            if tool == "sacctmgr":
                return "short|\ngpu|8\ngpu-short|8"
            self.assertEqual(tool, "sbatch")
            jobs.append(args)
            return str(len(jobs))

        with contextlib.redirect_stdout(io.StringIO()):
            sub.launch(self.folder, fake)
            with self.assertRaises(FileExistsError):
                sub.launch(self.folder, fake)
        self.assertEqual(len(jobs), 6)
        self.assertEqual(sorted(c for arms in sub.GROUPS.values() for c in arms), sorted(s.NEW))
        self.assertTrue(all("--no-requeue" in j for j in jobs))
        for job in jobs[1:-1]:
            for flag in ("--gres=gpu:h200:1", "--exclude=d4053", "--dependency=afterok:1"):
                self.assertIn(flag, job)
        self.assertIn("--dependency=afterok:2:3:4:5", jobs[-1])

    def test_bundle(self):
        dst = self.folder / "bundle"
        sub.bundle(Path(__file__).resolve().parent, dst)
        for f in sub.FILES:
            self.assertNotIn(b"\r", (dst / f).read_bytes())


if __name__ == "__main__":
    unittest.main()
