"""Preview by default. Submit exactly once from a verified Explorer bundle."""
import argparse
import hashlib
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import stage_c2 as c
import stage_confirm as confirm
from submit_stage_b1 import command, slots
from submit_stage_b2 import ROOT
from submit_stage_b3_c import FILES as PRIOR

FILES = PRIOR + """stage_c2.py stage_confirm.py stage_mask.py stage_c2.slurm submit_stage_c2.py
check_c2_inputs.sh teacher_c2.sha256 test_stage_c2.py prune_calib.py prune_parity_vllm.py""".split()
SHARDS = tuple(f"confirm_prune{i}" for i in range(confirm.SHARDS))
# key, partition, wall hours, afterok keys, student conditions
PLAN = [
    ("c2_build", "short", 1, (), ()),
    ("c2_fitA", "gpu-short", 2, ("c2_build",), c.ARMS[:3]),
    ("c2_fitB", "gpu-short", 2, ("c2_build",), c.ARMS[3:]),
    ("c2_compare", "short", 1, ("c2_fitA", "c2_fitB"), ()),
    ("confirm_prepare", "short", 1, (), ()),
    *((k, "gpu", 8, ("confirm_prepare",), ()) for k in SHARDS),
    ("confirm_build", "short", 1, SHARDS, ()),
    *((f"confirm_fit{s}", "gpu-short", 2, ("confirm_build",), confirm.ARMS) for s in confirm.SEEDS),
    ("confirm_compare", "short", 1, ("confirm_fit1", "confirm_fit2", "c2_compare"), ()),
]


def manifest(folder):
    return "".join(f"{hashlib.sha256((folder / f).read_bytes()).hexdigest()}  {f}\n" for f in FILES)


def bundle(src, dst):
    dst.mkdir()
    for f in FILES:
        shutil.copyfile(src / f, dst / f)
    (dst / "core.sha256").write_bytes(manifest(dst).encode())


def launch(folder, call=command):
    free = slots(call)
    needed = Counter(r[1] for r in PLAN)
    if any(needed[p] > free[p] for p in needed):
        raise SystemExit(f"insufficient free submission slots: {free}, need {needed}")
    ids = {}
    with (folder / "submitted.tsv").open("x") as log:
        for key, part, hours, parents, arms in PLAN:
            stage, task = key.split("_")
            args = ["sbatch", "--parsable", "--no-requeue", "--job-name=er_" + key,
                    "-p", part, "-t", f"{hours:02}:00:00"]
            if part.startswith("gpu"):
                args.extend(["--gres=gpu:h200:1", "--exclude=d4053"])
            if parents:
                deps = ":".join(ids[p] for p in parents)
                args.extend(["--dependency=afterok:" + deps, "--kill-on-invalid-dep=yes"])
            first = "c2_build" if stage == "c2" else "confirm_prepare"
            args.extend(["stage_c2.slurm", stage, task, ids.get(first, "new"), *arms])
            if key == "confirm_compare":
                args.append(ids["c2_build"])
            stamp = datetime.now().astimezone().isoformat()
            print(stamp, *args, flush=True)
            job = call(*args).split(";")[0]
            if not job.isdigit():
                raise SystemExit(f"unknown Slurm response {job!r}")
            ids[key] = job
            print(key, job, stamp, sep="\t", file=log, flush=True)
            os.fsync(log.fileno())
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
            raise SystemExit("not an intact Explorer bundle")
        launch(folder)
    else:
        for row in PLAN:
            print(*row)
