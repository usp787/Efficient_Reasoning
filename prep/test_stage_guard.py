"""Synthetic checks for the dev-only guard study."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import stage_guard as g


class GuardStudyTests(unittest.TestCase):
    def test_question_pairing_and_budget(self):
        data = {arm: [[(0, 1)] * 6 for _ in g.SEEDS] for arm in (g.ARM, *g.REFS)}
        data[g.ARM] = [[(1, 192), (1, 193)] * 3, [(0, 191)] * 6, [(1, 192)] * 6]
        out = g.contrasts(data, 200)
        for delta in out["guarded_minus"].values():
            self.assertAlmostEqual(delta["accuracy_pp"]["paired"]["mean"], 200/3)
            self.assertEqual(delta["correct_by_192_pp"]["paired"]["mean"], 50)
            self.assertEqual(delta["finished_by_192_pp"]["seeds"][0]["mean"], -50)
            self.assertAlmostEqual(delta["accuracy_pp"]["paired"]["ci95"][0], 200/3)
        data[g.ARM].pop()
        with self.assertRaises(ValueError):
            g.contrasts(data, 10)

    def test_archive_to_report_and_bad_id(self):
        dev = [dict(idx=i, qhash=str(i), gold="4") for i in range(2)]
        with tempfile.TemporaryDirectory() as d, patch.object(g.es, "N_DEV", 2), \
                patch.object(g.es, "load_dev", return_value=dev):
            root = Path(d)
            run = root / "guard"
            (run / "data").mkdir(parents=True)
            for arm in (g.ARM, *g.REFS):
                folder = (run if arm == g.ARM else root / g.PRIOR) / "eval"
                folder.mkdir(exist_ok=True, parents=True)
                for seed in g.SEEDS:
                    model = g.name(seed, arm)
                    if arm == g.ARM:
                        train = run / "train" / model
                        train.mkdir(parents=True)
                        inp = run / "data" / (model + ".jsonl")
                        inp.write_text("data")
                        (train / "config.json").write_text(json.dumps(dict(
                            seed=seed, updates=183, condition=arm, examples=1024,
                            hyperparameters=g.train_sft.HP, input_sha256=g.bs.file_sha256(inp))))
                        (run / "data" / f"summary{seed}.json").write_text("{}")
                    for epoch in range(1, 6):
                        tag = model + f"_e{epoch}"
                        success = arm == g.ARM and epoch == 5
                        rows = [dict(r, correct=success, parsed=True, matched=success, finish="stop",
                                     truncated=False, lenient=success, repeated=False, n_tokens=2,
                                     error=None, decode_mismatch=False) for r in dev]
                        pred = folder / (tag + ".jsonl")
                        pred.write_text("".join(json.dumps(x) + "\n" for x in rows))
                        summary = dict(g.es.summarize(rows), label=tag, config=g.es.CONFIG)
                        (folder / (tag + ".summary.json")).write_text(json.dumps(summary))
            g.compare(root, run)
            result = g.read(run / "guard_dev.json")
            self.assertEqual(len(result["summaries"]), 45)
            self.assertEqual(result["per_seed"][g.ARM]["accuracy_pp"], [100] * 3)
            rows[0]["qhash"] = "mismatch"
            pred.write_text("".join(json.dumps(x) + "\n" for x in rows))
            with self.assertRaisesRegex(ValueError, "unpaired"):
                g.compare(root, run)
