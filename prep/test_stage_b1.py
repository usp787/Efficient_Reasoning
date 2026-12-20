"""CPU regression tests. Run the tiny Qwen checks with the pruner environment on Explorer."""
import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import stage_b1 as b
import stage_b1_compare as report


class Toy:
    def decode(self, ids):
        return "".join(map(str, ids))

    def batch_decode(self, batch):
        return [self.decode(ids) for ids in batch]

    def __call__(self, texts, **kwargs):
        return {"input_ids": [list(t) for t in texts]}


class SelectionTests(unittest.TestCase):
    def test_rank_direction_and_ties(self):
        self.assertEqual(b.surprisal_order([-2, -7, -1, -2]), [2, 0, 3, 1])
        with self.assertRaises(ValueError):
            b.surprisal_order([float("nan")])

    def test_early_path_and_forced_last_token(self):
        ex = dict(key="i1", n=5)
        for path, expected in [([3, 2], [3, 2]), ([3, 2, 0, 4], [3, 2, 0, 4, 1])]:
            rec = dict(path=path, seconds=[1] * len(path), n_del=len(path))
            self.assertEqual(b.greedy_order(ex, rec), expected)
        with self.assertRaises(ValueError):
            b.greedy_order(ex, dict(path=[1, 1], seconds=[1, 1], n_del=2))

    def test_matched_and_incomplete(self):
        ex = dict(key="i7", idx=7, reason=list(range(10)), n=10, full_count=10, target=7, question="q",
                  gold="6", response_reason="0123456789", response_answer="answer")
        with patch.object(b.bs, "render_stats", return_value={}), patch.object(b, "boundary_problems", return_value=[]):
            rows, sel = b.select_rows(ex, [2, 1, 4], [-i for i in range(10)], Toy(), Toy())
            self.assertEqual(set(rows), set(b.CONDITIONS))
            self.assertTrue(all(r["matched_to"] == r["mistral_reasoning_tokens"] == 7 for r in rows.values()))
            self.assertEqual(rows["surprisal_70"]["target"], "3456789answer")
            self.assertEqual(rows["greedy_70"]["target"], "0356789answer")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                b.select_rows(ex, [2, 1], None, Toy(), Toy())
            with patch.object(b.bs, "count_curve", side_effect=[[10, 8, 6, 5, 4, 3, 2, 1, 1, 1, 0], list(range(10,-1,-1))]):
                with patch.object(b.bs, "make_row", return_value={"boundary_problems": []}):
                    _, sel = b.select_rows(ex, list(range(10)), None, Toy(), Toy())
                self.assertEqual(sel["cuts"]["random_70"]["matched_to"], 8)


@unittest.skipUnless(importlib.util.find_spec("torch"), "run inside Explorer pruner env")
class ScoringTests(unittest.TestCase):
    def test_shards_to_student(self):
        from test_prune_greedy import tiny_model
        from test_train_sft import toy_tokenizer
        tok = toy_tokenizer()
        states = []
        for i in range(4):
            ex = dict(idx=i, key=f"i{i}", n=10, pre=[12, 14], reason=list(range(10)), post=[8],
                      question="Q?", gold="5", response_reason="0123456789", response_answer='{"answer": 5}',
                      full_count=10, target=7, shard=i % 2)
            if i == 0:
                ex["pilot_order"] = list(range(10))
            states.append(ex)
        data = dict(states=states)
        data["sha256"] = b.fingerprint(data)
        with tempfile.TemporaryDirectory() as temp, patch.object(b, "N", 4), patch.object(b, "SHARDS", 2), \
                patch.object(b, "student", return_value=tok), patch.object(b, "torch_model", return_value=tiny_model()), \
                patch("transformers.AutoTokenizer.from_pretrained", return_value=Toy()), \
                patch.dict(os.environ, DEADLINE="inf", SLURM_JOB_ID="local"), contextlib.redirect_stdout(io.StringIO()):
            run = Path(temp)
            b.save(run / "states.json", data)
            for j in range(2):
                b.prune(run, run, j)
            self.assertEqual(b.read(run / "shard0/i0.json")["path"], [])
            for _ in range(2):
                b.merge(run, run)
            for c in b.CONDITIONS:
                rows = b.train_sft.load_rows(run / f"data/conditions/{c}.jsonl", n=4)
                for row in rows:
                    self.assertEqual(row["mistral_reasoning_tokens"], 7)
                    b.train_sft.encode(tok, row)

    def test_surprisal_alignment_and_exact_stop(self):
        import torch
        from test_prune_greedy import tiny_model, example, reference_path
        import prune_greedy as pg
        model = tiny_model()
        ex = example("a", 4, 10, 2, 99)
        seq = torch.tensor([ex["pre"] + ex["reason"] + ex["post"]])
        with torch.no_grad():
            lp = model(input_ids=seq).logits[0].float().log_softmax(-1)
        expected = [lp[3 + j, t].item() for j, t in enumerate(ex["reason"])]
        torch.testing.assert_close(torch.tensor(b.logprobs(model, ex)), torch.tensor(expected))
        for hit, steps in [(3, 3), (12, 9)]:
            rec = pg.new_record(ex, None, n_del=9)
            self.assertTrue(pg.run(model, ex, rec, reached=lambda path: len(path) == hit))
            self.assertEqual(rec["path"], reference_path(model, ex, steps))
            self.assertEqual(rec["n_del"], steps)


class ReportTests(unittest.TestCase):
    def test_gate_and_contrasts(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(report.es, "N_DEV", 20):
            run = Path(temp)
            d = run / "eval"
            d.mkdir()

            def write(label, correct):
                rs = [dict(idx=i, qhash=str(i), gold="5", correct=i < correct) for i in range(20)]
                (d / (label + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rs))
                summary = dict(n=20, label=label, config=report.es.CONFIG, correct=correct, accuracy=correct/20,
                               parse_rate=1, repeated=0, truncated=0, lenient_correct=correct, lenient_not_strict=0,
                               output_tokens=dict(mean=10))
                b.save(d / (label + ".summary.json"), summary)

            write(report.BASE, 4)
            write(report.FULL, 4)
            for i in range(1, 6):
                write(f"answer_n1024_s0_e{i}", 2)
                if i < 5:
                    write(f"full_n6659_s0_e{i}", 16)
            with self.assertRaisesRegex(SystemExit, "did not pass"):
                report.compare(run, "stage_a")
            write(report.FULL, 18)
            report.compare(run, "stage_a")
            for i in range(1, 6):
                for c, n in zip(b.CONDITIONS, [14, 8, 6]):
                    write(f"{c}_n1024_s0_e{i}", n)
            (run / "data").mkdir()
            b.save(run / "data/summary.json", {"conditions": {}})
            report.compare(run, "stage_b1")
            result = b.read(run / "stage_b1.json")
            self.assertAlmostEqual(result["gain_retained"]["greedy_70_n1024_s0_e5"], .75)
            self.assertEqual(result["pairs"]["greedy_70_n1024_s0_e5:random_70_n1024_s0_e5"]["a_only"], 6)


if __name__ == "__main__":
    unittest.main()
