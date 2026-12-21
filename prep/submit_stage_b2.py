"""Offline preview by default. Bundle once, then --submit from the dedicated Explorer directory."""
import argparse
import hashlib
import os
import shutil
from datetime import datetime
from pathlib import Path

from submit_stage_b1 import command, slots

FILES = """bench_prune.py build_snapshots.py chat_format.py eval_student.py teacher_sample.py train_sft.py
stage_b1.py stage_b1_compare.py stage_b2.py submit_stage_b1.py submit_stage_b2.py
test_build_snapshots.py test_eval_student.py test_train_sft.py test_stage_b2.py
check_b2_inputs.sh stage_b2.slurm""".split()
GROUPS = {m: (f"{m}_80", f"{m}_90") for m in ("greedy", "random", "surprisal")}
GROUPS["numbers"] = ("number_random_70",)
ROOT = Path("/scratch/zha.j/efficient_reasoning")


def manifest(folder):
    return "".join(f"{hashlib.sha256((folder / f).read_bytes()).hexdigest()}  {f}\n" for f in FILES)


def bundle(src, dst):
    dst.mkdir()
    for f in FILES:
        shutil.copyfile(src / f, dst / f)
    (dst / "core.sha256").write_bytes(manifest(dst).encode())


def launch(folder, call=command):
    # Exclusive ledger prevents a second submission even if the SSH response was interrupted.
    available = slots(call)
    if available["short"] < 2 or available["gpu-short"] < len(GROUPS):
        raise SystemExit(f"{datetime.now().astimezone().isoformat()} insufficient submission slots {available}")
    ids = {}
    with (folder / "submitted.tsv").open("x") as ledger:
        for key in ("build", *GROUPS, "compare"):
            part = "gpu-short" if key in GROUPS else "short"
            limit = "02:00:00" if key in GROUPS else ("01:00:00" if key == "build" else "00:20:00")
            args = ["sbatch", "--parsable", "--no-requeue", "--job-name=er_b2_" + key, "-p", part, "-t", limit]
            if key in GROUPS:
                args.extend(["--gres=gpu:h200:1", "--exclude=d4053"])
            if key != "build":
                parents = GROUPS if key == "compare" else ("build",)
                args.extend(["--dependency=afterok:" + ":".join(ids[k] for k in parents), "--kill-on-invalid-dep=yes"])
            args.extend(["stage_b2.slurm", key])
            if key != "build":
                args.extend([ids["build"], *GROUPS.get(key, ())])
            stamp = datetime.now().astimezone().isoformat()
            print(stamp, *args, flush=True)
            job = call(*args).split(";")[0]
            if not job.isdigit():
                raise SystemExit(f"unexpected Slurm response {job!r}")
            ids[key] = job
            print(key, job, stamp, sep="\t", file=ledger, flush=True)
            os.fsync(ledger.fileno())
            print(key, job, flush=True)
    return ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bundle", type=Path)
    mode.add_argument("--submit", action="store_true")
    opts = parser.parse_args()
    folder = Path(__file__).resolve().parent
    if opts.bundle:
        bundle(folder, opts.bundle)
    elif opts.submit:
        os.umask(0o077)
        os.chdir(folder)
        if not (ROOT / "logs").is_dir() or (folder / "core.sha256").read_bytes() != manifest(folder).encode():
            raise SystemExit("missing Explorer project or bundle changed")
        launch(folder)
    else:
        print("Preview only. CPU build -> four independent single-H200 jobs -> CPU dev comparison")
        for k, arms in GROUPS.items():
            print(k, *arms)
