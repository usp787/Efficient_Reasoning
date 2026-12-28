import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import submit_confirm_recovery as sub


class TestConfirmationRecovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "bundle"
        sub.bundle(Path(__file__).resolve().parent, self.folder)
        self.jobs = []

    def fake(self, tool, *args):
        if tool == "sacct":
            return sub.AUDIT + "|COMPLETED|0:0|None|time"
        if tool == "sacctmgr":
            return "short|\ngpu|8\ngpu-short|8"
        if tool == "squeue":
            return ""
        self.assertEqual(tool, "sbatch")
        self.jobs.append(args)
        return str(len(self.jobs))

    def test_once(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sub.launch(self.folder, self.fake)
            with self.assertRaises(FileExistsError):
                sub.launch(self.folder, self.fake)
        self.assertEqual(len(self.jobs), 4)
        self.assertEqual([j[-2] for j in self.jobs], ["math_random_70", "greedy_50", "math_random_50", "compare"])
        self.assertTrue(all("--no-requeue" in j for j in self.jobs))
        for j in self.jobs[:3]:
            for flag in ("gpu-short", "--gres=gpu:h200:1", "--exclude=d4053", "--mem=144G"):
                self.assertIn(flag, j)
        self.assertIn("--dependency=afterok:1:2:3", self.jobs[3])
        self.assertIn("--kill-on-invalid-dep=yes", self.jobs[3])
        self.assertIn("short", self.jobs[3])
        self.assertEqual(len((self.folder / "submitted.tsv").read_text().splitlines()), 4)
        for f in sub.EXTRA:
            self.assertNotIn(b"\r", (self.folder / f).read_bytes())

    def test_stop(self):
        def fail(tool, *args):
            if tool == "sbatch" and self.jobs:
                raise SystemExit("failed submission")
            return self.fake(tool, *args)

        with self.assertRaisesRegex(SystemExit, "failed submission"), contextlib.redirect_stdout(io.StringIO()):
            sub.launch(self.folder, fail)
        self.assertEqual(len(self.jobs), 1)
        with self.assertRaises(FileExistsError):
            sub.launch(self.folder, self.fake)
        self.assertEqual(len(self.jobs), 1)

    def test_inputs(self):
        with self.assertRaisesRegex(SystemExit, "Audit"):
            sub.launch(self.folder, lambda *args: sub.AUDIT + "|FAILED|1:0|None|time")
        with patch.object(sub, "slots", return_value={"gpu-short": 2, "short": 4}):
            with self.assertRaisesRegex(SystemExit, "Insufficient"):
                sub.launch(self.folder, self.fake)
        (self.folder / "train_sft.py").write_text("changed")
        with self.assertRaisesRegex(SystemExit, "Frozen"):
            sub.launch(self.folder, self.fake)
        self.assertFalse(self.jobs)


if __name__ == "__main__":
    unittest.main()
