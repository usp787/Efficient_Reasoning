"""Offline benchmark bookkeeping checks. Run with python prep/test_bench_prune.py."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import bench_prune as bench


class Flat:
    def __init__(self, ids, scores):
        self.token_ids = ids
        self.logprobs = scores

    def __len__(self):
        return len(self.token_ids) + 1


class BenchmarkTests(unittest.TestCase):
    def test_alignment_and_answer(self):
        seq = [9, 8, 7, 6, 5]
        scores = [-100., -1., -2., -3.]
        pl = [None] + [{t: SimpleNamespace(logprob=x)} for t, x in zip(seq[1:], scores)]
        self.assertEqual(bench.vllm_totals(seq, pl, 2, False), -6.)
        self.assertEqual(bench.vllm_totals(seq, Flat(seq[1:], scores), 2, True), -6.)
        with self.assertRaises(ValueError):
            bench.vllm_totals(seq, Flat(seq[:-1], scores), 2, True)

    def test_original_indices_and_ties(self):
        case = dict(qid="1", pre=[1], reason=[2, 3, 4, 5], post=[6], path=[1],
                    steps=[{}, {"cands": [0, 2, 3]}])
        s = bench.snapshot(case, 1)
        self.assertEqual(bench.candidates(s), [[1, 4, 5, 6], [1, 2, 5, 6], [1, 2, 4, 6]])
        self.assertEqual(bench.rank(s, [-2, -1, -1]), dict(winner=2, margin=0))
        for scores in ([-1, -2], [-1, float("nan"), -3]):
            with self.assertRaises(ValueError):
                bench.rank(s, scores)

    def test_matched_summary(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            out = Path(td)
            states = [dict(key="a"), dict(key="b")]
            refs = {"a": dict(winner=0, margin=0.5), "b": dict(winner=0, margin=1.)}
            bench.save(out / "reference.json", refs)
            for phase, names in bench.PHASES.items():
                rows = []
                for name in names:
                    for rep in range(2):
                        cases = {"a": dict(winner=rep, scores=[-1, -2 + 2*rep]),
                                 "b": dict(winner=0, scores=[-1, -2])}
                        groups = [cases] if name == "packed" else [{k: v} for k, v in cases.items()]
                        for group in groups:
                            rows.append(dict(name=name, rep=rep, seconds=1, cases=group))
                bench.save(out / f"{phase}.json", dict(states_sha256=bench.fingerprint(states), measurements=rows))
            bench.summarize(out, states)
            result = bench.read(out / "summary.json")["packed"]
            self.assertEqual(result["speedup_vs_parent"], 2)
            self.assertEqual(result["repeat_flips"], ["a"])
            self.assertEqual(result["close_misses"], [[1, "a"]])
            refs["a"]["margin"] = 0.51
            bench.save(out / "reference.json", refs)
            with self.assertRaises(SystemExit):
                bench.summarize(out, states)
            self.assertEqual(bench.read(out / "summary.json")["base"]["clear_misses"], [[1, "a"]])


if __name__ == "__main__":
    unittest.main()
