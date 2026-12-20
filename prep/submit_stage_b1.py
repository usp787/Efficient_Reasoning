"""Prepare the Stage A closeout and Stage B_1 graph. No arguments = offline preview.
Use --bundle NEW_DIR locally to collect the exact sources. Only --submit, run manually on
Explorer in that dedicated copy, calls Slurm. No polling, fallback, or automatic resubmission.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

FILES = """bench_prune.py bench_torch.py build_snapshots.py chat_format.py eval_student.py
prune_greedy.py prune_calib.py prune_pilot.py prune_parity_vllm.py teacher_sample.py train_sft.py
stage_b1.py stage_b1_compare.py test_build_snapshots.py test_eval_student.py test_prune_greedy.py
test_stage_b1.py test_train_sft.py stage_b1_preflight.slurm stage_b1.slurm stage_b1_inputs.sha256
submit_stage_b1.py""".split()
# Conservative per-user submission ceilings from the published Explorer partition table.
LIMITS = {"short": 1000, "gpu": 8, "gpu-short": 4}
PRUNE = tuple(f"prune{i}" for i in range(4))
ARMS = ("greedy_70", "random_70", "surprisal_70")
PLAN = [
    ("check", "short", "00:45:00", ()),
    ("finish", "gpu-short", "02:00:00", ("check",)),
    *((k, "gpu", "08:00:00", ("finish",)) for k in PRUNE),
    ("merge", "short", "01:00:00", PRUNE),
    *((k, "gpu-short", "02:00:00", ("merge",)) for k in ARMS),
    ("compare", "short", "00:20:00", ARMS),
]


def manifest(folder):
    return "".join(f"{hashlib.sha256((folder / f).read_bytes()).hexdigest()}  {f}\n" for f in FILES)


def bundle(src, dst):
    dst.mkdir()
    for f in FILES:
        shutil.copyfile(src / f, dst / f)
    (dst / "core.sha256").write_bytes(manifest(dst).encode())


def command(*args):
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"{datetime.now().astimezone().isoformat()} {' '.join(args)} failed: "
                         f"{result.stderr.strip()} {result.stdout.strip()}")
    return result.stdout.strip()


def slots(call):
    # Count array elements individually. Read both the public ceiling and live partition QoS.
    qos = call("sacctmgr", "-nP", "show", "qos", "where", "name=short,gpu,gpu-short", "format=Name,MaxSubmitPU")
    rules = dict(row.split("|")[:2] for row in qos.splitlines())
    queued = call("squeue", "--me", "-r", "-h", "-o", "%P").splitlines()
    left = {}
    for p, cap in LIMITS.items():
        if p not in rules:
            raise SystemExit(f"could not verify {p} submission limit")
        cap = min(cap, int(rules[p] or cap))
        left[p] = max(0, cap - sum(p in line.strip().split(",") for line in queued))
    return left


def remaining(plan, available):
    """Reserve a prefix only. Do not jump over an unavailable partition."""
    available = available.copy()
    for i, (_, p, _, _) in enumerate(plan):
        if available[p] <= 0:
            return plan[:i], plan[i:]
        available[p] -= 1
    return plan, []


def existing(ledger, call):
    ids, done = {}, set()
    if not ledger.exists():
        return ids, done
    for line in ledger.read_text().splitlines():
        key, job, stamp = line.split()
        if key != PLAN[len(ids)][0] or not job.isdigit():
            raise SystemExit("invalid submission ledger; inspect before continuing")
        status = call("sacct", "-nXP", "-j", job, "--format=JobID,State,Reason,End")
        fields = status.split("|")
        if fields[0] != job or len(fields) < 4:
            raise SystemExit(f"cannot verify {key} {job}; no action")
        if fields[1] == "COMPLETED":
            done.add(key)
        elif fields[1] not in ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING"):
            raise SystemExit(f"stopped at {key}: {status}. Inspect logs and saved progress.")
        ids[key] = job
    return ids, done


def launch(folder, call=command):
    ledger = folder / "submitted.tsv"
    pending = folder / "submitting.txt"
    if pending.exists():
        raise SystemExit(f"previous submission status uncertain; inspect {pending} and Slurm")
    ids, done = existing(ledger, call)
    available = slots(call)
    now, later = remaining(PLAN[len(ids):], available)
    print("Free submission slots", available, "deferred in order", [x[0] for x in later], flush=True)
    for key, part, limit, parents in now:
        args = ["sbatch", "--parsable", "--no-requeue", "--job-name=er_b1_" + key, "-p", part, "-t", limit]
        deps = [ids[x] for x in parents if x not in done]
        if deps:
            args += ["--dependency=afterok:" + ":".join(deps), "--kill-on-invalid-dep=yes"]
        if part in ("gpu", "gpu-short"):
            args += ["--gres=gpu:h200:1", "--exclude=d4053"]
        if key == "check":
            args += ["stage_b1_preflight.slurm"]
        else:
            args += ["stage_b1.slurm", ids["check"], key]
        stamp = datetime.now().astimezone().isoformat()
        # Keep a durable marker across the non-atomic interval between Slurm and the local ledger.
        with pending.open("x") as f:
            print(stamp, *args, file=f)
        job = call(*args).split(";")[0]
        if not job.isdigit():
            raise SystemExit(f"unexpected submission response: {job!r}")
        ids[key] = job
        with ledger.open("a") as f:
            print(key, job, stamp, sep="\t", file=f, flush=True)
            os.fsync(f.fileno())
        pending.unlink()
        print(stamp, key, part, job, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bundle", type=Path, metavar="NEW_DIR")
    mode.add_argument("--submit", action="store_true", help="explicitly submit the next prefix on Explorer")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    if args.bundle:
        bundle(folder, args.bundle)
        return
    if not args.submit:
        print("Offline plan only. No submissions.")
        for key, p, limit, deps in PLAN:
            print(f"{key:15} {p:10} {limit} afterok {','.join(deps) or '-'}")
        return
    import fcntl
    os.umask(0o077)
    os.chdir(folder)
    if not Path("/scratch/zha.j/efficient_reasoning/logs").is_dir():
        raise SystemExit("Explorer project path not found")
    if (folder / "core.sha256").read_bytes() != manifest(folder).encode():
        raise SystemExit("bundle changed; refusing to mix code versions")
    with (folder / "submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(folder)


if __name__ == "__main__":
    main()
