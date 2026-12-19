"""Offline CPU checks for build_scale.py: the length bins are the pilot's, subsets are nested, stratified and contain
the pilot, and each example's rows equal what build_snapshots.build writes for `full` and `answer`."""
import json
import random
import tempfile
import unittest
from pathlib import Path

import build_scale as sc
import build_snapshots as bs
import teacher_sample as tsamp
from test_build_snapshots import ANSWER, count_many, decode, decode_many, example, fake_stats


def toy_pool(n=200, seed=1):
    rng = random.Random(seed)
    return [dict(idx=i, reason_tokens=rng.randrange(100, 500), question=f"q{i}?", gold="5",
                 response_reason=f"r{i} ", response_answer=ANSWER) for i in range(n)]


def toy_pilot(pool, size=16, bins=8):
    """Drawn the way teacher_sample.pilot_subset draws, with the same bins."""
    return sorted(i for b, g in enumerate(sc.length_bins(pool, bins))
                  for i in random.Random(b).sample(g, size // bins))


class SubsetTests(unittest.TestCase):
    def test_bins_are_the_pilot_draws_bins(self):
        pool = toy_pool()
        groups = sc.length_bins(pool)
        self.assertEqual(sorted(i for g in groups for i in g), list(range(len(pool))))
        self.assertEqual({len(g) for g in groups}, {25})
        # the real pilot draw takes the same number from each of these bins
        pilot = set(tsamp.pilot_subset(pool, size=16, bins=8))
        self.assertEqual([sum(i in pilot for i in g) for g in groups], [2] * 8)

    def test_nested_stratified_and_contain_the_pilot(self):
        pool = toy_pool()
        pilot = toy_pilot(pool)
        subs = sc.nested_subsets(pool, pilot, (64, 32, 128))
        self.assertEqual(list(subs), [32, 64, 128, 200])
        groups = sc.length_bins(pool)
        prev = set(pilot)
        for n, idx in subs.items():
            self.assertEqual(len(idx), n)
            self.assertEqual(idx, sorted(set(idx)))
            self.assertTrue(prev <= set(idx))
            if n < len(pool):
                self.assertEqual([sum(i in set(idx) for i in g) for g in groups], [n // 8] * 8)
            prev = set(idx)
        self.assertEqual(subs, sc.nested_subsets(pool, list(reversed(pilot)), (32, 64, 128)))  # deterministic
        self.assertNotEqual(subs[64], sc.nested_subsets(pool, pilot, (64,), seed=7)[64])

    def test_rejections(self):
        pool = toy_pool()
        pilot = toy_pilot(pool)
        with self.assertRaises(ValueError):  # not a multiple of the bin count
            sc.nested_subsets(pool, pilot, (60,))
        with self.assertRaises(ValueError):  # smaller than the pilot
            sc.nested_subsets(pool, pilot, (8,))
        with self.assertRaises(ValueError):  # more than a bin holds
            sc.nested_subsets(pool, pilot, (208,))
        groups = sc.length_bins(pool)
        drop = next(i for i in pilot if i not in groups[0])
        uneven = [i for i in pilot if i != drop] + [next(i for i in groups[0] if i not in pilot)]
        with self.assertRaises(ValueError):
            sc.nested_subsets(pool, uneven, (64,))


class RowTests(unittest.TestCase):
    count = staticmethod(lambda text: count_many([text])[0])

    def test_rows_equal_build_snapshots(self):
        for idx, order in ((3, [9, 0, 8, 1, 7, 2, 6, 3, 5, 4]), (704, list(range(10)))):
            ex = example(idx, order)
            ref, _ = bs.build([ex], decode, decode_many, count_many, fake_stats, lambda q, t: [])
            pool_ex = dict(idx=idx, question=ex["question"], gold=ex["gold"], response_reason=ex["response_reason"],
                           response_answer=ex["response_answer"], reason_tokens=ex["n"])
            mine = sc.example_rows(pool_ex, self.count, fake_stats, lambda q, t: [])
            for cond in sc.CONDITIONS:
                self.assertEqual(mine[cond], ref[cond][0])
                self.assertEqual(sc.line(mine[cond]), bs.outputs(ref, [], {}, {})[f"conditions/{cond}.jsonl"]
                                 .decode("utf-8"))

    def test_build_checks_the_pilot_and_writes_every_size(self):
        pool = toy_pool()
        pilot = toy_pilot(pool)
        problems = lambda q, t: []
        rows = {i: sc.example_rows(x, self.count, fake_stats, problems) for i, x in enumerate(pool)}
        pilot_lines = {c: [sc.line(rows[i][c]) for i in pilot] for c in sc.CONDITIONS}
        files, subs, summary = sc.build(pool, pilot, pilot_lines, self.count, fake_stats, problems, sizes=(32, 64))
        self.assertEqual(sorted(files), sorted(f"conditions/{c}_n{n}.jsonl" for c in sc.CONDITIONS for n in (32, 64, 200)))
        self.assertEqual(files["conditions/full_n200.jsonl"].count("\n"), 200)
        self.assertEqual(summary["conditions/answer_n64.jsonl"]["examples"], 64)
        broken = dict(pilot_lines, full=pilot_lines["full"][:3] + [pilot_lines["full"][3].replace("q", "Q")]
                      + pilot_lines["full"][4:])
        with self.assertRaisesRegex(ValueError, "first difference at 3"):
            sc.build(pool, pilot, broken, self.count, fake_stats, problems, sizes=(32,))

    def test_read_lines_preserves_unicode_line_separators(self):
        q = "Part 1.\u2028Part 2.\u2029Part 3.\u0085"
        row = dict(idx=899, key="i899", question=q)
        expected = sc.line(row)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.jsonl"
            p.write_text(expected, encoding="utf-8")
            lines = sc.read_lines(p)
        self.assertEqual(lines, [expected])
        self.assertEqual(json.loads(lines[0])["question"], q)


if __name__ == "__main__":
    unittest.main()
