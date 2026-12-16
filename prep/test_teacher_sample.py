"""Offline checks for teacher_sample.py selection, grading bookkeeping and filters. No GPU or model needed."""
import unittest

import numpy as np

import teacher_sample as ts


def sample(text="Reasoning " * 12 + '{"answer": "3"}', correct=True, parsed=True, finish="stop"):
    end = text.index('{"answer"') if parsed else None
    return dict(text=text, n_tokens=len(text.split()), finish=finish, parsed=parsed, answer="3" if parsed else "",
                reason_end=end, correct=correct and parsed, error=None)


def question(idx, flags):
    return dict(idx=idx, qhash=f"h{idx:04d}", question=f"Question {idx} " + "word " * (idx % 7), gold="3",
                samples=[sample(correct=f) for f in flags])


class TeacherTests(unittest.TestCase):
    def test_grade_partitions_and_matches_once_per_answer(self):
        calls = []

        def parse(dataset, text):
            self.assertEqual(dataset, ts.DATASET)
            if "{" not in text:
                return "", "", "", False
            i = text.index("{")
            return text[i + 11:i + 12], text[:i], text[i:], True

        def match(dataset, pred, gold):
            calls.append(pred)
            if pred == "9":
                raise RuntimeError("grader crash")
            return pred == gold

        texts = ['abc {"answer": 3}', 'xyz {"answer": 3}', 'no json', 'q {"answer": 9}']
        rows = ts.grade(texts, "3", parse, match)
        self.assertEqual([r["correct"] for r in rows], [True, True, False, False])
        self.assertEqual([r["parsed"] for r in rows], [True, True, False, True])
        self.assertEqual(rows[0]["reason_end"], 4)
        self.assertEqual(calls, ["3", "9"])
        self.assertIn("RuntimeError", rows[3]["error"])

        def bad_parse(dataset, text):
            return "3", "other", "tail", True
        with self.assertRaises(ValueError):
            ts.grade(["abc"], "3", bad_parse, match)

    def test_choice_is_uniform_and_fixed(self):
        q = question(1, [False, True, False, True, True])
        picks = {ts.choose(q) for _ in range(3)}
        self.assertEqual(len(picks), 1)
        self.assertIn(picks.pop(), (1, 3, 4))
        self.assertIsNone(ts.choose(question(2, [False] * 10)))
        counts = [0] * 10
        for i in range(2000):
            counts[ts.choose(question(i, [True] * 10))] += 1
        self.assertGreater(min(counts), 150)

    def test_percentile_matches_numpy(self):
        rng = np.random.default_rng(0)
        for size in (1, 2, 7, 100, 6973):
            v = rng.integers(1, 900, size).tolist()
            for p in (0, 10, 50, 99, 100):
                self.assertAlmostEqual(ts.percentile(v, p), float(np.percentile(v, p)), places=9)

    def test_filters_and_pilot(self):
        qs = [question(i, [i % 5 != 0] + [False] * 9) for i in range(1200)]
        qs[1]["samples"][0] = sample(text='short {"answer": "3"}')  # reasoning under 100 characters
        pool, counts, caps = ts.select_pool(qs, lambda text: len(text.split()))
        self.assertEqual(counts["questions"], 1200)
        self.assertEqual(counts["with_correct_sample"], 960)
        self.assertEqual(counts["reasoning_at_least_100_chars"], 959)
        self.assertEqual(counts["within_99th_percentile_caps"], len(pool))
        self.assertTrue(all(x["question_tokens"] <= caps["question_tokens"] for x in pool))
        self.assertTrue(all(x["response"] == x["response_reason"] + x["response_answer"] for x in pool))
        pilot = ts.pilot_subset(pool, size=64, bins=8)
        self.assertEqual(len(pilot), 64)
        self.assertEqual(len(set(pilot)), 64)
        self.assertEqual(pilot, ts.pilot_subset(pool, size=64, bins=8))
        with self.assertRaises(ValueError):
            ts.pilot_subset(pool[:10], size=64, bins=8)


if __name__ == "__main__":
    unittest.main()
