"""Replay the locked test contrasts and separate exploratory analyses from the public outcome tables.

Run python prep/replay_gsm8k.py with NumPy. No model, grader, question text or GPU is required.
"""
import csv
from pathlib import Path

import numpy as np

import gsm8k_final as frozen

RESULTS = Path(__file__).resolve().parent / "results"


def test_outcomes():
    """Index by the original model labels and check for duplicate or missing test rows."""
    expected = {(m["arm"], m["seed"]): name for name, m in frozen.models().items()}
    columns = ("correct", "n_tokens", "parsed", "truncated", "repeated", "lenient")
    data = {name: np.full((frozen.N, len(columns)), -1, dtype=int) for name in expected.values()}
    with (RESULTS / "gsm8k_test.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            name = expected[row["arm"], int(row["seed"]) if row["seed"] else None]
            i = int(row["test_idx"])
            frozen.require(0 <= i < frozen.N and data[name][i, 0] == -1, f"invalid test index {name} {i}")
            data[name][i] = [int(row[key]) for key in columns]
    for name, matrix in data.items():
        flags = matrix[:, [0, 2, 3, 4, 5]]
        correct, tokens, parsed, truncated = matrix.T[:4]
        frozen.require(np.isin(flags, [0, 1]).all(), f"invalid flag or missing row {name}")
        frozen.require(((tokens > 0) & (tokens <= 1536)).all(), f"invalid length {name}")
        frozen.require(not ((correct == 1) & ((parsed == 0) | (truncated == 1))).any(),
                       f"invalid correct answer {name}")
    return {key: {name: matrix[:, j] for name, matrix in data.items()} for j, key in enumerate(columns)}


def diagnostics(data):
    """Post hoc interaction and length checks. The test cap stays at 1,536."""
    gaps = {}
    for pct in (70, 50):
        def pair(key):
            return [np.stack([data[key][frozen.label(f"{arm}_{pct}", s)] for s in range(3)])
                    for arm in ("greedy", "math_random")]

        g, p = pair("correct")
        a, b = pair("n_tokens")
        gaps[pct] = g - p
        print(f"{pct}% means (greedy, protected)    accuracy {100*g.mean():.2f}, {100*p.mean():.2f}"
              f"    tokens {a.mean():.2f}, {b.mean():.2f}")
        print("Seed gaps (pp)", 100 * gaps[pct].mean(axis=1))
        clean = ~np.any([*pair("truncated"), *pair("repeated")], axis=0)
        for group, mask in [("Both correct", (g + p) == 2), ("Neither truncated nor repeated", clean)]:
            print(f"{group}    n={mask.sum()}    tokens {a[mask].mean():.2f}, {b[mask].mean():.2f}")
    interaction = 100 * (gaps[50] - gaps[70]).mean(axis=0)
    idx = np.random.default_rng(frozen.SEED).integers(0, frozen.N, (frozen.BOOT, frozen.N))
    print("Exploratory 50% minus 70% gap (pp), pointwise 95% interval", interaction.mean(),
          np.percentile(interaction[idx].mean(axis=1), [2.5, 97.5]))


def dev_outcomes():
    """Each series contains strict correctness and original output length on the dev set only."""
    def read(file):
        return np.genfromtxt(RESULTS / file, delimiter=",", names=True, dtype=int)

    dev = read("stage_confirm_dev.csv")
    anchors = read("gsm8k_anchors_dev.csv")
    np.testing.assert_array_equal(anchors["dev_idx"], np.arange(500))
    series = {}
    for pct in (70, 50):
        rows = np.sort(dev[dev["retention_pct"] == pct], order=["seed", "dev_idx"])
        np.testing.assert_array_equal(rows["seed"], np.repeat(np.arange(3), 500))
        np.testing.assert_array_equal(rows["dev_idx"], np.tile(np.arange(500), 3))
        for policy in ("greedy", "protected"):
            series[f"{policy}_{pct}"] = rows[policy + "_correct"], rows[policy + "_n_tokens"]
    for policy in ("untouched", "full"):
        series[policy] = anchors[policy + "_correct"], anchors[policy + "_n_tokens"]
    return series


def dev_budget(series, cap):
    """Credit only correct completions by the cap. Charge every output up to the cap."""
    return {name: (100 * np.mean(correct & (tokens <= cap)), np.minimum(tokens, cap).mean())
            for name, (correct, tokens) in series.items()}


if __name__ == "__main__":
    outcomes = test_outcomes()
    locked = frozen.contrasts(outcomes["correct"], outcomes["n_tokens"])
    for section in ("primary_pp", "secondary"):
        for comparison, stats in locked[section].items():
            print(comparison, stats)
    diagnostics(outcomes)
    dev = dev_outcomes()
    print("Exploratory dev replay    accuracy (%) / mean tokens")
    print(" cap", *(f"{name:>16}" for name in dev))
    for cap in (128, 192, 256, 384, 512, 1536):
        print(f"{cap:4}", *(f"{acc:8.2f} / {cost:5.1f}" for acc, cost in dev_budget(dev, cap).values()))
