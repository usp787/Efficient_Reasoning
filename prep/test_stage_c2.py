"""No Slurm calls. Run in both the local standard library and the Explorer bundle."""
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import stage_c2 as c
import stage_confirm as conf
import stage_mask
import submit_stage_c2 as sub
import train_sft
from test_stage_b3_c import Toy


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_nested(self):
        tok = Toy()
        ex = dict(idx=5, key="i5", n=10, reason=list(range(10)), full_count=10,
                  question="q", gold="9", response_reason="a2+c=5efgh", response_answer='{"answer": 9}')
        with patch.object(c.bs, "render_stats", return_value={}), patch.object(c.b, "boundary_problems", return_value=[]):
            rows, sel = c.select(ex, list(range(10)), tok, tok)
            self.assertEqual(set(rows), set(c.REPLAY) | (set(c.ARMS)-set(c.MASKS)))
            for k, r in rows.items():
                self.assertEqual(r["mistral_reasoning_tokens"], int(k[-2:])//10)
                self.assertTrue(r["target"].endswith(ex["response_answer"]))
            self.assertEqual(sel["cuts"]["greedy_20"]["deleted"], 8)
            for k in c.MATH:
                reason = rows[k]["target"][:rows[k]["reasoning_chars"]]
                self.assertEqual("".join(ch for ch in reason if ch in "2+=5"), "2+=5")
            extra, _ = c.select(ex, list(range(5)), tok, tok, 1, (70, 50), False)
            self.assertEqual(set(extra), set(conf.ARMS))
            with self.assertRaises(ValueError):
                c.select(ex, list(range(4)), tok, tok, 1, (70, 50), False)

    def test_projection(self):
        # Two Qwen tokens share a character. A mixed token ties, and the answer straddles.
        q = [(0, 1), (0, 1), (1, 2), (2, 3), (3, 4)]
        offsets = [(9, 10), (10, 12), (12, 13), (13, 15), (15, 16), (16, 20)]
        pos, split = stage_mask.project(q, [0, 3, 4], 4, offsets, 10, 3)
        self.assertEqual((pos, split), ([1, 3, 4, 5], 1))
        ids = [11, 12, 13, 14, 15, 16]
        row = dict(condition="masked_greedy_50", loss_positions=pos, answer_start=3,
                   assistant_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        self.assertEqual(train_sft.assistant_labels(ids, row), [-100, 12, -100, 14, 15, 16])
        self.assertEqual(train_sft.assistant_labels(ids, dict(condition="full")), ids)
        for bad in [dict(row, loss_positions=[1, 4, 5]), dict(row, condition="full"),
                    dict(row, assistant_sha256="changed"), dict(condition="masked_greedy_70")]:
            with self.assertRaises(ValueError):
                train_sft.assistant_labels(ids, bad)

    def test_real_mask_if_available(self):
        import os
        if not os.environ.get("ER_ROOT"):
            self.skipTest("runs in Explorer preflight")
        from transformers import AutoTokenizer
        root = Path(os.environ["ER_ROOT"])
        mt = c.b.student(root)
        qt = AutoTokenizer.from_pretrained(root / "models" / c.bs.QWEN, local_files_only=True)
        states, sha = c.b.load(root / c.SOURCE)
        paths = c.paths(root, sha)
        full = c.b.indexed(root / c.b.SCALE / "conditions/full_n1024.jsonl", c.b.N)
        half = c.b.indexed(root / c.C / "data/conditions/greedy_50.jsonl", c.b.N)
        for ex in states[::128]:
            i = ex["idx"]
            order = c.old_order(root, paths, ex, sha)
            row = stage_mask.make_mask(ex, full[i], order, half[i], qt, mt, 50)
            x, y = train_sft.encode(mt, row)
            u, v = train_sft.encode(mt, full[i])
            self.assertEqual(x, u)
            self.assertLess(sum(k != -100 for k in y), sum(k != -100 for k in v))
            self.assertTrue(all(a == -100 or a == b for a, b in zip(y, v)))

    def test_confirm(self):
        work = {str(k): dict(n=100) for k in range(32)}
        groups, costs = conf.balance(work)
        self.assertEqual(len(set(costs)), 1)
        self.assertEqual(sorted(sum(groups, [])), sorted(work))
        q = dict(qhash="example")
        self.assertEqual(conf.choose(q, [1, 7], 1), conf.choose(q, [1, 7], 1))
        self.assertEqual(conf.choose(q, [7], 2), 7)
        self.assertNotEqual(c.bs.random_order(5, 20, 1), c.bs.random_order(5, 20, 2))

    def test_reports(self):
        def write(ev, key, score):
            data = [dict(idx=i, qhash=str(i), gold="1", correct=i < score) for i in range(4)]
            (ev / f"{key}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in data))
            c.save(ev / f"{key}.summary.json", dict(label=key, n=4, correct=score, accuracy=score/4,
                   config=c.es.CONFIG, parse_rate=1, truncated=0, repeated=0, lenient_correct=score,
                   lenient_not_strict=0, output_tokens=dict(mean=3)))
        base = {"full": 1, "answer": 0, c.BASE: .5}
        base.update({k: .5 for k in c.REPLAY if k != c.MATH[0]})
        for subdir, name, acc in [(c.C, "stage_c", base), (c.B3, "stage_b3", {c.MATH[0]: .5})]:
            (self.folder/subdir).mkdir()
            c.save(self.folder/subdir/(name+".json"), dict(accuracy_e5=acc, retention={k: {} for k in acc}, design="toy"))
        for task in ("c2", "confirm"):
            run = self.folder/task
            ev = run/"eval"
            ev.mkdir(parents=True)
            with patch.object(c.es, "N_DEV", 4), contextlib.redirect_stdout(io.StringIO()):
                if task == "c2":
                    (run/"data").mkdir()
                    c.save(run/"data/summary.json", dict(conditions={k: {} for k in c.ARMS}))
                    write(ev, c.BASE, 2)
                    for k in (set(base) | set(c.ARMS) | set(c.MATH)) - {c.BASE}:
                        for e in range(1, 6):
                            write(ev, c.label(k, e), int(base.get(k, .5)*4))
                    c.compare(self.folder, run)
                    r = c.read(run/"stage_c2.json")
                    self.assertEqual(r["best_dev_descriptive"]["greedy_20"]["epoch"], 1)
                    self.assertEqual(len(r["pairs"]), 37)
                else:
                    for s in (0, 1, 2):
                        for k in conf.ARMS:
                            for e in range(1, 6):
                                write(ev, conf.label(k, s, e), s)
                    conf.compare(run)
                    r = c.read(run/"stage_confirm.json")
                    self.assertEqual(r["by_seed"]["2"]["greedy_70"], [.5]*5)
                    self.assertEqual(len(r["pairs"]), 12)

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
        self.assertEqual(len(jobs), 17)
        self.assertEqual(sum("--gres=gpu:h200:1" in j for j in jobs), 12)
        self.assertTrue(all("--no-requeue" in j for j in jobs))
        self.assertTrue(all("--exclude=d4053" in j for j in jobs if "--gres=gpu:h200:1" in j))
        self.assertIn("--dependency=afterok:6:7:8:9:10:11:12:13", jobs[13])
        self.assertIn("--dependency=afterok:15:16:4", jobs[16])
        self.assertEqual(jobs[16][-2:], ("5", "1"))
        dst = self.folder/"bundle"
        sub.bundle(Path(__file__).resolve().parent, dst)
        for f in sub.FILES:
            self.assertNotIn(b"\r", (dst / f).read_bytes())

    def test_capacity_and_stop(self):
        calls = []
        def fake(tool, *args):
            if tool == "squeue":
                return "gpu" if not calls else ""
            if tool == "sacctmgr":
                return "short|\ngpu|8\ngpu-short|8"
            calls.append(args)
            raise SystemExit("submission error")
        with self.assertRaisesRegex(SystemExit, "insufficient"):
            sub.launch(self.folder, fake)
        self.assertFalse(calls)
        calls.append("ready")
        with self.assertRaisesRegex(SystemExit, "submission error"), contextlib.redirect_stdout(io.StringIO()):
            sub.launch(self.folder, fake)
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
