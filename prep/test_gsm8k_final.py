"""Synthetic tests for the held-out comparison. No Explorer or test examples required."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import gsm8k_final as g


class FinalTest(unittest.TestCase):
    def test_inventory(self):
        models = g.models()
        self.assertEqual(len(models), 17)
        self.assertEqual(models["untouched"]["path"], g.BASE)
        for pct in (70, 50):
            for method in ("greedy", "math_random", "random"):
                for s in range(1 if method == "random" else 3):
                    arm = f"{method}_{pct}"
                    item = models[g.label(arm, s)]
                    self.assertEqual((item["arm"], item["seed"], item["group"]), (arm, s, f"r{pct}"))
                    self.assertTrue(item["path"].endswith(f"/train/{arm}_n1024_s{s}/ckpt_e5"))
        self.assertEqual(models[g.label("greedy_70", 2)]["job"], 12919133)
        self.assertNotIn(".partial", str(models))
        self.assertNotEqual(g.TEST, g.es.DEV)
        self.assertEqual(g.N, 1319)

    def test_strict_pairing(self):
        test = [dict(idx=i, qhash=str(i), gold="8") for i in range(2)]
        rows = [dict(r, n_tokens=1, decode_mismatch=False, repeated=False, error=None, lenient=True,
                     parsed=True, matched=True, correct=not i, truncated=bool(i),
                     finish="length" if i else "stop") for i, r in enumerate(test)]
        stats = dict(g.es.summarize(rows), split="test", test_sha256=g.TEST_SHA, config=g.es.CONFIG, label="a")
        with patch.object(g, "N", 2):
            g.check(rows, stats, test, "a")
            for bad in (rows[::-1], rows[:1], [rows[0], rows[0]], [rows[0], dict(rows[1], correct=True)]):
                with self.assertRaises(ValueError):
                    g.check(bad, stats, test, "a")
            with self.assertRaises(ValueError):
                g.check(rows, dict(stats, split="dev"), test, "a")

    def test_bootstrap_by_question(self):
        arms = {k: np.zeros(24, dtype=bool) for k in g.models()}
        tokens = {k: np.full(24, 8) for k in arms}
        arms[g.label("greedy_70", 0)][:] = True
        arms[g.label("greedy_70", 1)][:12] = True
        arms[g.label("greedy_70", 2)][12:] = True
        tokens[g.label("greedy_70", 1)][:] = 20
        result = g.contrasts(arms, tokens, draws=200)
        p = result["primary_pp"]
        np.testing.assert_allclose(p["70"]["ci97_5"], [200/3, 200/3])
        self.assertEqual(p["70"]["direction"], "greedy")
        self.assertEqual(p["50"]["direction"], "unresolved")
        self.assertEqual(result["secondary"]["token_gap_70"]["estimate"], 4)
        self.assertEqual(result["secondary"]["greedy_mean_drop"]["ci95"], p["70"]["ci95"])
        for s in range(3):
            arms[g.label("math_random_50", s)][:] = True
        self.assertEqual(g.contrasts(arms, tokens, draws=200)["primary_pp"]["50"]["direction"], "protected")
        arms.pop(g.label("answer"))
        with self.assertRaises(ValueError):
            g.contrasts(arms, tokens, draws=100)

    def test_synthetic_generation_to_report(self):
        test = [dict(idx=i, qhash=str(i), question=f"question {i}", gold="7") for i in range(3)]
        llm, tok = Mock(), Mock()
        tok.decode.return_value = "7"
        def fake_generate(requests, params, use_tqdm):
            self.assertEqual(requests, [{"prompt_token_ids": [1, i]} for i in range(3)])
            out = SimpleNamespace(token_ids=[7], text="7", finish_reason="stop")
            return [SimpleNamespace(**r, outputs=[out]) for r in requests]
        llm.generate.side_effect = fake_generate
        modules = dict(vllm=SimpleNamespace(LLM=Mock(return_value=llm), SamplingParams=Mock(), __version__="toy"),
                       transformers=SimpleNamespace(AutoTokenizer=Mock(), __version__="toy"))
        modules["transformers"].AutoTokenizer.from_pretrained.return_value = tok
        grader = (lambda d, text: (text, "", "", True), lambda d, a, b: a == b)
        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules, modules), \
                patch.dict(g.os.environ, SLURM_JOB_ID="123"), patch.object(g, "N", len(test)), \
                patch.object(g, "load_test", return_value=test), patch.object(g, "inventory", return_value={}), \
                patch.object(g.es, "load_grader", return_value=grader), \
                patch.object(g.es, "prompt_ids", side_effect=lambda tok, q: [1, int(q[-1])]):
            run = Path(d)
            (run / "eval").mkdir()
            g.preflight(run, run)
            for k in g.models():
                g.generate(run, run, k)
            with self.assertRaises(ValueError):
                g.generate(run, run, "untouched")
            g.compare(run, run)
            result = json.loads((run / "gsm8k_test.json").read_text())
            self.assertEqual(len(result["summaries"]), 17)
            self.assertEqual(result["summaries"]["untouched"]["correct"], 3)
            self.assertEqual(result["primary_pp"]["70"]["direction"], "unresolved")


if __name__ == "__main__":
    unittest.main()
