"""Validate shared dev IDs. Only a Stage A gate failure blocks downstream Slurm jobs.
Stage B reports the observed paired effects without using their direction as a job status.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_student as es
from bench_prune import read, save
from stage_b1 import CONDITIONS, indexed, require

FULL = "full_n1024_s0_e5"
ANSWER = "answer_n1024_s0_e5"
BASE = "untouched"


def checked(path, labels):
    ref = None
    for label in labels:
        rows = indexed(path / (label + ".jsonl"), es.N_DEV)
        summary = read(path / (label + ".summary.json"))
        require(summary["n"] == es.N_DEV and summary["config"] == es.CONFIG and summary["label"] == label,
                f"{label}: incompatible generation config")
        require(summary["correct"] == sum(r["correct"] for r in rows.values()), f"{label}: corrupt evaluation")
        keys = {i: (r["qhash"], r["gold"]) for i, r in rows.items()}
        if ref is None:
            ref = keys
        require(keys == ref and len(set(ref.values())) == es.N_DEV, f"{label}: dev ID mismatch")


def compare(run, phase):
    path = run / "eval"
    a = [BASE, FULL] + [f"answer_n1024_s0_e{i}" for i in range(1, 6)]
    full6659 = [f"full_n6659_s0_e{i}" for i in range(1, 5)]
    out = run / (phase + ".json")
    if phase == "stage_a":
        checked(path, a + full6659)
        gate = [f"{FULL}:{ANSWER}", f"{FULL}:{BASE}"]
        pairs = gate + [f"{ANSWER}:{BASE}"] + [f"{x}:{BASE}" for x in full6659]
        es.compare(path, out, pairs, gate)
        if read(out)["verdict"] != "PASS":
            raise SystemExit("Stage A full vs both controls did not pass; do not launch Stage B")
        return
    require(phase == "stage_b1", "unknown phase")
    checked(path, a + full6659 + [f"{c}_n1024_s0_e{i}" for c in CONDITIONS for i in range(1, 6)])
    greedy, uniform, surprisal = [c + "_n1024_s0_e5" for c in CONDITIONS]
    pairs = [f"{greedy}:{x}" for x in (uniform, surprisal, FULL, ANSWER, BASE)]
    pairs += [f"{x}:{FULL}" for x in (uniform, surprisal)] + [f"{FULL}:{ANSWER}", f"{FULL}:{BASE}"]
    es.compare(path, out, pairs, [])
    result = read(out)
    accuracy = {k: result["summaries"][k]["accuracy"] for k in (FULL, ANSWER, BASE, greedy, uniform, surprisal)}
    gap = accuracy[FULL] - accuracy[ANSWER]
    gain = {k: (accuracy[k] - accuracy[ANSWER]) / gap for k in (greedy, uniform, surprisal)} \
        if result["pairs"][f"{FULL}:{ANSWER}"]["lo"] > 0 else None
    result.update(accuracy_e5=accuracy, gain_retained=gain, design="dev only, seed 0, 1024, epoch 5",
                  retention=read(run / "data/summary.json")["conditions"])
    save(out, result)
    print("ACCURACY", accuracy, "GAIN", gain)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), sys.argv[2])
