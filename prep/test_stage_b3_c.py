"""No network or Slurm. Tiny tokenizer and synthetic per-question predictions."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import stage_b3_c as s
import submit_stage_b3_c as sub


class Toy:
    def decode(self, ids):
        return "".join("a2+c=5efgh"[i] for i in ids)

    def batch_decode(self, batches):
        return [self.decode(ids) for ids in batches]

    def __call__(self, texts, **kw):
        return {"input_ids": [list(t) for t in texts]}


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.ex = dict(idx=7, key="i7", n=10, reason=list(range(10)), full_count=10, target=7,
                       question="q", gold="9", response_reason="a2+c=5efgh", response_answer='{"answer": 9}')
        self.rec = dict(key="i7", job="10", states_sha="hash", done=True, path=[5, 3, 2],
                        seconds=[1]*3, n_del=3, logprobs=[-i for i in range(10)])
        self.order = self.rec["path"] + [0, 4, 6, 7, 8, 9, 1]

    def select(self, stage):
        tok = Toy()
        with patch.object(s.bs, "render_stats", return_value={}), patch.object(s.b, "boundary_problems", return_value=[]), \
                patch.object(s.bs, "random_order", return_value=list(range(10))):
            old, _ = s.b.select_rows(self.ex, self.rec["path"], self.rec["logprobs"], tok, tok)
            rows, sel = s.select(stage, self.ex, self.rec, self.order if stage == "c" else self.rec["path"],
                                 old["greedy_70"], tok, tok)
            for c, row in rows.items():
                self.assertEqual(row["mistral_reasoning_tokens"], int(c[-2:]) // 10)
                self.assertTrue(row["target"].endswith(self.ex["response_answer"]))
            return rows, sel, old

    def test_protected(self):
        rows, sel, _ = self.select("b3")
        self.assertEqual(set(rows), set(s.B3))
        self.assertTrue(rows[s.MATH]["target"].startswith("2+=5fgh"))
        self.assertTrue(rows[s.SURP]["target"].startswith("2=5efgh"))
        self.assertEqual(sel["cuts"][s.MATCH]["digits"], 1)
        self.assertEqual(sel["cuts"][s.MATCH]["order"][0], 1)
        self.assertEqual(s.digit_deletions([0, 1, 2], [2, 1, 3], 3), [0, 1])
        self.assertEqual(s.digit_deletions([0], [1], 0), [])
        with self.assertRaises(ValueError):
            s.digit_deletions([0], [2], 1)

    def test_sparse(self):
        rows, sel, old = self.select("c")
        self.assertEqual(set(rows), set(s.C) | {"greedy_70", "random_70"})
        for c in ("greedy_70", "random_70"):
            self.assertEqual(rows[c], old[c])
        self.assertEqual(sel["cuts"]["random_10"]["deleted"], 9)

    def test_resume_and_reject_drift(self):
        rec = s.extend(self.ex, self.rec, "20")
        self.assertFalse(rec["done"])
        self.assertEqual(rec["n_del"], 9)
        rec.update(path=self.order[:-1], seconds=[1]*9, done=True, n=10)
        self.assertEqual(s.continued_order(self.ex, self.rec, rec), self.order)
        rec["path"] = rec["path"][::-1]
        with self.assertRaises(ValueError):
            s.continued_order(self.ex, self.rec, rec)

    def test_both_reports(self):
        baseline = {"full": 1, "answer": 0, s.BASE: .3}
        baseline.update({c: .5 for c in s.b.CONDITIONS + (s.PROTECTED,)})
        (self.folder / s.B2).mkdir()
        s.save(self.folder / s.B2 / "stage_b2.json", dict(design="toy", accuracy_e5=baseline, retention={}))
        for stage, arms in s.ARMS.items():
            root = self.folder / stage
            ev = root / "eval"
            ev.mkdir(parents=True)
            (root / "data").mkdir()
            s.save(root / "data/summary.json", dict(conditions={c: {} for c in arms}))
            for c in tuple(baseline) + arms:
                for epoch in ([5] if c == s.BASE else range(1, 6)):
                    tag = s.BASE if c == s.BASE else s.label(c, epoch)
                    acc = baseline.get(c, .6 if epoch == 2 else .5)
                    score = round(acc * 10)
                    rs = [dict(idx=i, gold="1", qhash=str(i), correct=i < score) for i in range(10)]
                    (ev / (tag + ".jsonl")).write_text("".join(json.dumps(x)+"\n" for x in rs))
                    s.save(ev / (tag + ".summary.json"), dict(n=10, correct=score, accuracy=acc, label=tag,
                           config=s.es.CONFIG, parse_rate=1, truncated=0, repeated=0, lenient_correct=score,
                           lenient_not_strict=0, output_tokens=dict(mean=3)))
            with patch.object(s.es, "N_DEV", 10), contextlib.redirect_stdout(io.StringIO()):
                s.compare(stage, self.folder, root)
            report = s.read(root / f"stage_{stage}.json")
            self.assertEqual(report["best_dev_descriptive"][arms[0]]["epoch"], 2)
            self.assertEqual(report["gain_retained"][arms[0]], .5)
            self.assertEqual(set(report["pairs"]), set(s.pairs(stage)))

    def test_graph(self):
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
        self.assertEqual(len(jobs), 13)
        self.assertEqual([x for j in jobs for x in j if x in s.B3 + s.C], list(s.B3 + s.C))
        self.assertTrue(all("--no-requeue" in j for j in jobs))
        for j in jobs:
            if j[j.index("-p")+1].startswith("gpu"):
                self.assertIn("--gres=gpu:h200:1", j)
                self.assertIn("--exclude=d4053", j)
        self.assertIn("--dependency=afterok:2", jobs[2])
        self.assertFalse(any(x.startswith("--dependency=") for x in jobs[3]))
        self.assertIn("--dependency=afterok:5:6:7:8", jobs[8])
        self.assertIn("--dependency=afterok:10:11:12", jobs[-1])
        dst = self.folder / "bundle"
        sub.bundle(Path(__file__).resolve().parent, dst)
        for f in sub.FILES:
            self.assertNotIn(b"\r", (dst / f).read_bytes())


if __name__ == "__main__":
    unittest.main()
