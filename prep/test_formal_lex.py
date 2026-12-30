"""Offline tests for independent lengths, pairing and strict budget replays."""
import json
import tempfile
import unittest
from pathlib import Path

import formal_lex as fl


class IndependentTests(unittest.TestCase):
    def test_floor_nonmonotone_and_fewer_deletions(self):
        with self.assertRaises(ValueError):
            list(fl.independent_cuts([11, 8, 6, 7, 4, 3, 0]))
        self.assertEqual(list(fl.independent_cuts([11, 8, 7, 8, 6, 4, 0])), [(70, 7, 2), (50, 5, 4)])
        self.assertEqual(list(fl.independent_cuts([90, 63, 45, 0])), [(70, 63, 1), (50, 45, 2)])

    def test_unchanged_source(self):
        row = dict(question="Q", gold="5", key="k", mistral_full_tokens=10, target="abc5",
                   reasoning_chars=3, matched_to=5, mistral_reasoning_tokens=5)
        self.assertEqual(fl.changes({0:row}, {0:dict(row, matched_to=6)})["changed_texts"], 0)
        other = dict(row, target="ab5", reasoning_chars=2, matched_to=4, mistral_reasoning_tokens=4)
        self.assertEqual(fl.changes({0:row}, {0:other})["changed_ids"], [0])
        with self.assertRaises(ValueError):
            fl.changes({0:row}, {0:dict(other, target="ab6")})
        with self.assertRaises(ValueError):
            fl.changes({0:row}, {0:dict(other, matched_to=5)})

    def test_read_without_summary_hash_and_repair_order(self):
        dev = [dict(idx=i, qhash=str(i), gold="1") for i in range(2)]
        rows = [dict(q, correct=True, parsed=True, matched=True, truncated=False, repeated=False,
                     n_tokens=190+q["idx"], lenient=True, error=None, decode_mismatch=False,
                     finish="stop") for q in dev]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            stats = dict(fl.es.summarize(rows), label="model", config=fl.es.CONFIG)
            (folder / "model.summary.json").write_text(json.dumps(stats))
            (folder / "model.jsonl").write_text("".join(json.dumps(r)+"\n" for r in reversed(rows)))
            self.assertEqual(fl.verified_eval(folder, "model", dev)[1], [(1,190), (1,191)])
            with self.assertRaises(ValueError):
                fl.verified_eval(folder, "model", [dict(dev[0], qhash="bad"), dev[1]])
            stats["correct"] = 0
            (folder / "model.summary.json").write_text(json.dumps(stats))
            with self.assertRaises(ValueError):
                fl.verified_eval(folder, "model", dev)

    def test_192_is_inclusive_and_denominator_fixed(self):
        pairs = {f"{a}_{p}": [[(1, 192 if a == "formal_lex" else 193), (0, 100)]] * 3
                 for p in fl.LEVELS for a in ("formal_lex", "greedy")}
        gaps = fl.contrasts(pairs, draws=100)["gaps"]
        self.assertEqual(len(gaps), 2)
        g = gaps["formal_lex_50:greedy_50"]
        self.assertEqual(g["correct_by_192_pp"]["seeds"], [50]*3)
        self.assertEqual(g["charged_192"]["mean"], 0)
        self.assertEqual(g["accuracy_pp"]["mean"], 0)
        self.assertEqual(g["tokens"]["mean"], -0.5)
