"""Bundle both graphs once. Only --submit inside the sealed Explorer bundle submits jobs."""
import argparse
import hashlib
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

from stage_b3_c import B3, LEVELS
from submit_stage_b1 import command, slots
from submit_stage_b2 import FILES as B2_FILES, ROOT

FILES = [f for f in B2_FILES if not f.endswith(".slurm")] + """
stage_b3_c.py submit_stage_b3_c.py stage_b3_c.slurm check_b3_c_inputs.sh
prune_greedy.py bench_torch.py test_prune_greedy.py test_stage_b3_c.py""".split()
PRUNE = tuple(f"prune{j}" for j in range(4))
TRAIN = {f"fit{p}": (f"greedy_{p}", f"random_{p}") for p in LEVELS}
# Stage, task, partition, hours, same-stage parents, student arms
PLAN = [
    ("b3", "build", "short", 1, (), ()),
    ("b3", "fit", "gpu-short", 2, ("build",), B3),
    ("b3", "compare", "short", 1, ("fit",), ()),
    ("c", "prepare", "short", 1, (), ()),
    *(("c", t, "gpu", 8, ("prepare",), ()) for t in PRUNE),
    ("c", "build", "short", 1, PRUNE, ()),
    *(("c", t, "gpu-short", 2, ("build",), arms) for t, arms in TRAIN.items()),
    ("c", "compare", "short", 1, tuple(TRAIN), ()),
]


def manifest(folder):
    return "".join(f"{hashlib.sha256((folder / f).read_bytes()).hexdigest()}  {f}\n" for f in FILES)


def bundle(src, dst):
    dst.mkdir()
    for f in FILES:
        shutil.copyfile(src / f, dst / f)
    (dst / "core.sha256").write_bytes(manifest(dst).encode())


def launch(folder, call=command):
    available = slots(call)
    needed = Counter(row[2] for row in PLAN)
    if any(needed[p] > available[p] for p in needed):
        raise SystemExit(f"insufficient slots {available}, need {needed}")
    ids = {}
    with (folder / "submitted.tsv").open("x") as ledger:
        for stage, task, part, hours, parents, arms in PLAN:
            key = f"{stage}_{task}"
            args = ["sbatch", "--parsable", "--no-requeue", "--job-name=er_" + key,
                    "-p", part, "-t", f"{hours:02}:00:00"]
            if part.startswith("gpu"):
                args += ["--gres=gpu:h200:1", "--exclude=d4053"]
            if parents:
                deps = ":".join(ids[f"{stage}_{p}"] for p in parents)
                args += ["--dependency=afterok:" + deps, "--kill-on-invalid-dep=yes"]
            args += ["stage_b3_c.slurm", stage, task]
            if parents:
                args += [ids["b3_build" if stage == "b3" else "c_prepare"], *arms]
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
        for row in PLAN:
            print(*row)
