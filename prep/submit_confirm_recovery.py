"""Complete just the six missing students from 12919122. Default is an offline preview."""
import argparse
import hashlib
import os
import shutil
from datetime import datetime
from pathlib import Path

from submit_stage_b1 import command, slots
from submit_stage_c2 import FILES, ROOT, manifest

AUDIT = "13037498"
CORE = "beb343af9a3d5dc82d8c30be9f58a0add8ed2200f80342640508a11b9d9022d9"
EXTRA = ("check_confirm_storage.sh", "confirm_recovery.slurm", "submit_confirm_recovery.py",
         "test_confirm_recovery.py")
ARMS = ("math_random_70", "greedy_50", "math_random_50")
PLAN = [(arm, "gpu-short", "02:00:00") for arm in ARMS] + [("compare", "short", "00:30:00")]


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def seal(folder):
    core = manifest(folder).encode()
    if digest(core) != CORE or (folder / "core.sha256").read_bytes() != core:
        raise SystemExit("Frozen C2 bundle changed")
    return "".join(f"{digest((folder / f).read_bytes())}  {f}\n" for f in (*EXTRA, "core.sha256")).encode()


def bundle(src, dst):
    dst.mkdir()
    for f in (*FILES, *EXTRA):
        shutil.copyfile(src / f, dst / f)
    (dst / "core.sha256").write_bytes(manifest(dst).encode())
    (dst / "recovery.sha256").write_bytes(seal(dst))


def launch(folder, call=command):
    if (folder / "recovery.sha256").read_bytes() != seal(folder):
        raise SystemExit("Recovery bundle changed")
    status = call("sacct", "-nXP", "-j", AUDIT, "--format=JobID,State,ExitCode,Reason,End")
    if status.split("|")[:3] != [AUDIT, "COMPLETED", "0:0"]:
        raise SystemExit(f"Audit not complete: {status}")
    free = slots(call)
    if free["gpu-short"] < len(ARMS) or free["short"] < 1:
        raise SystemExit(f"Insufficient submission slots: {free}")
    jobs = {}
    with (folder / "submitted.tsv").open("x") as ledger:
        for task, partition, wall in PLAN:
            args = ["sbatch", "--parsable", "--no-requeue", "--job-name=er_cr_" + task,
                    "-p", partition, "-t", wall]
            if task == "compare":
                args += ["--dependency=afterok:" + ":".join(jobs[a] for a in ARMS),
                         "--kill-on-invalid-dep=yes", "--mem=16G"]
            else:
                args += ["--gres=gpu:h200:1", "--exclude=d4053", "--mem=144G"]
            args += ["confirm_recovery.slurm", task, AUDIT]
            stamp = datetime.now().astimezone().isoformat()
            print(stamp, *args, flush=True)
            job = call(*args).split(";")[0]
            if not job.isdigit():
                raise SystemExit(f"Unrecognized submission response: {job!r}")
            jobs[task] = job
            print(task, job, stamp, sep="\t", file=ledger, flush=True)
            os.fsync(ledger.fileno())
            print(task, job, flush=True)
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--bundle", type=Path)
    group.add_argument("--submit", action="store_true")
    opts = parser.parse_args()
    folder = Path(__file__).resolve().parent
    if opts.bundle:
        bundle(folder, opts.bundle)
    elif opts.submit:
        os.umask(0o077)
        os.chdir(folder)
        if not (ROOT / "logs").is_dir() or (ROOT / ("stage_confirm_recovery_" + AUDIT)).exists():
            raise SystemExit("Missing logs directory or pre-existing recovery run")
        launch(folder)
    else:
        for row in PLAN:
            print(*row)
