"""Offline CPU checks for prune_greedy.py and the scorer's timing hook, with a tiny random Qwen2 model."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import prune_greedy as pg
from bench_prune import candidates, rank
from bench_torch import reference, score


def tiny_model():
    torch.manual_seed(23)
    torch.set_num_threads(1)
    config = Qwen2Config(vocab_size=101, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa")
    return Qwen2ForCausalLM(config).eval()


def example(key, p, n, a, seed):
    g = torch.Generator().manual_seed(seed)
    draw = lambda size: torch.randint(0, 101, (size,), generator=g).tolist()
    return dict(key=key, pre=draw(p), reason=draw(n), post=draw(a))


def reference_path(model, ex, n_del):
    """Independent greedy loop: full-sequence forwards, no prefix sharing."""
    path = []
    for _ in range(n_del):
        s = pg.state_after(ex, path)
        scores = reference(model, s, candidates(s))
        path.append(rank(s, scores)["winner"] if len(scores) > 1 else s["indices"][0])
    return path


class GreedyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model()
        cls.cases = [example("a", 5, 12, 3, 1), example("b", 3, 40, 4, 2), example("c", 9, 33, 1, 3)]

    def test_path_matches_independent_loop(self):
        for ex in self.cases:
            for ratio in (0.7, 0.1):
                with self.subTest(key=ex["key"], ratio=ratio):
                    rec = pg.new_record(ex, ratio)
                    self.assertTrue(pg.run(self.model, ex, rec))
                    self.assertEqual(rec["path"], reference_path(self.model, ex, rec["n_del"]))
                    self.assertEqual(len(set(rec["path"])), rec["n_del"])
                    self.assertEqual(len(rec["seconds"]), rec["n_del"])

    def test_resume_from_saved_file_is_exact(self):
        ex = self.cases[1]
        whole = pg.new_record(ex, 0.1)
        pg.run(self.model, ex, whole)
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "rec.json"
            part = pg.new_record(ex, 0.1)
            self.assertFalse(pg.run(self.model, ex, part, deadline=0, save_to=f))  # stops before any step
            self.assertEqual(json.loads(f.read_text())["path"], [])
            k = 7
            for key in ("path", "margin", "top", "seconds", "logical_tokens"):
                part[key] = whole[key][:k]
            pg.run(self.model, ex, part, save_to=f)  # no deadline: completes, writes the final state
            loaded = json.loads(f.read_text())
        self.assertTrue(loaded["done"])
        self.assertEqual(loaded["path"], whole["path"])
        self.assertEqual(loaded["top"], whole["top"])
        self.assertEqual(pg.replay(self.model, ex, loaded, 5), [True, True, True])

    def test_stopping_point_and_single_candidate(self):
        self.assertEqual(pg.n_deletions(245, 0.7), 245 - 171)
        self.assertEqual(pg.n_deletions(96, 0.1), 87)
        ex = example("d", 4, 3, 2, 4)
        rec = pg.new_record(ex, 0.0)  # deletes everything, so the last step has one candidate
        self.assertTrue(pg.run(self.model, ex, rec))
        self.assertEqual(sorted(rec["path"]), [0, 1, 2])
        self.assertIsNone(rec["margin"][-1])
        with self.assertRaises(ValueError):
            pg.run(self.model, self.cases[0], pg.new_record(ex, 0.5))

    def test_timing_hook_leaves_scores_unchanged(self):
        ex = self.cases[1]
        s = pg.state_after(ex, [0, 5])  # 38 kept tokens: tiles at 0 and 32
        plain = score(self.model, s, candidates(s), shared=True)
        stats = []
        timed = score(self.model, s, candidates(s), shared=True, stats=stats)
        self.assertEqual(plain, timed)
        tiles = [x for x in stats if x["part"] == "tile"]
        self.assertEqual([x["part"] for x in stats], ["prefix", "tile", "tile"])
        self.assertEqual([x["rows"] for x in tiles], [32, 6])
        self.assertTrue(all(x["body_s"] >= 0 and x["head_s"] >= 0 and x["input_tokens"] > 0 for x in tiles))
        n, a = len(s["reason"]), len(s["post"])
        # A row deleting d is scored from its tile start d - d % 32 to the end.
        self.assertEqual(sum(x["target_tokens"] for x in tiles), sum(n - 1 + a - (d - d % 32) for d in range(n)))
        self.assertTrue(math.isfinite(sum(timed)))


if __name__ == "__main__":
    unittest.main()
