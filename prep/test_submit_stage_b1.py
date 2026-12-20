"""Exercise the offline packaging and scheduling logic with an in-memory Slurm stand-in only."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import submit_stage_b1 as submit


class FakeSlurm:
    def __init__(self, queue=(), fail_at=None):
        self.queue = list(queue)
        self.jobs = []
        self.fail_at = fail_at
        self.states = {}

    def __call__(self, tool, *args):
        if tool == "sacctmgr":
            return "short|\ngpu|8\ngpu-short|8"
        if tool == "squeue":
            return "\n".join(self.queue)
        if tool == "sacct":
            job = args[args.index("-j") + 1]
            return f"{job}|{self.states.get(job, 'PENDING')}|Priority|Unknown"
        if tool != "sbatch":
            raise AssertionError(tool)
        if self.fail_at == len(self.jobs):
            raise SystemExit("no capacity")
        self.jobs.append(args)
        return str(len(self.jobs))


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.folder = Path(d.name)
        stdout = contextlib.redirect_stdout(io.StringIO())
        stdout.__enter__()
        self.addCleanup(stdout.__exit__, None, None, None)

    def test_bundle(self):
        dst = self.folder / "copy"
        submit.bundle(Path(__file__).resolve().parent, dst)
        self.assertEqual((dst / "core.sha256").read_bytes(), submit.manifest(dst).encode())
        for f in submit.FILES:
            self.assertNotIn(b"\r", (dst / f).read_bytes())
        with self.assertRaises(FileExistsError):
            submit.bundle(Path(__file__).resolve().parent, dst)

    def test_full_graph(self):
        fake = FakeSlurm()
        submit.launch(self.folder, fake)
        self.assertEqual(len(fake.jobs), 11)
        for i, job in enumerate(fake.jobs, 1):
            self.assertIn("--no-requeue", job)
            if i > 1:
                self.assertIn("--kill-on-invalid-dep=yes", job)
                self.assertEqual(job[-2], "1")
            if i in (3, 4, 5, 6):
                self.assertIn("--dependency=afterok:2", job)
                self.assertIn("--gres=gpu:h200:1", job)
        self.assertIn("--dependency=afterok:3:4:5:6", fake.jobs[6])
        self.assertIn("--dependency=afterok:8:9:10", fake.jobs[-1])
        submit.launch(self.folder, fake)
        self.assertEqual(len(fake.jobs), 11)

    def test_partial_and_manual_continuation(self):
        fake = FakeSlurm(["gpu"] * 6)
        submit.launch(self.folder, fake)
        self.assertEqual([job[-1] for job in fake.jobs[1:]], ["finish", "prune0", "prune1"])
        fake.queue = []
        fake.states = {"1": "COMPLETED", "2": "COMPLETED", "3": "COMPLETED"}
        submit.launch(self.folder, fake)
        self.assertEqual(len(fake.jobs), 11)
        self.assertEqual(fake.jobs[4][-1], "prune2")
        self.assertIn("--dependency=afterok:4:5:6", fake.jobs[6])
        self.assertTrue(all(not x.startswith("--dependency=") for x in fake.jobs[4]))

    def test_public_cap_and_stopped_job(self):
        fake = FakeSlurm(["gpu-short"] * 4)
        submit.launch(self.folder, fake)
        self.assertEqual(len(fake.jobs), 1)
        fake.states["1"] = "FAILED"
        with self.assertRaisesRegex(SystemExit, "FAILED"):
            submit.launch(self.folder, fake)
        self.assertEqual(len(fake.jobs), 1)

    def test_unknown_submission_is_not_repeated(self):
        fake = FakeSlurm(fail_at=1)
        with self.assertRaisesRegex(SystemExit, "capacity"):
            submit.launch(self.folder, fake)
        self.assertTrue((self.folder / "submitting.txt").exists())
        with self.assertRaisesRegex(SystemExit, "uncertain"):
            submit.launch(self.folder, fake)
        self.assertEqual(len(fake.jobs), 1)


if __name__ == "__main__":
    unittest.main()
