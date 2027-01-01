"""Replay the independent Formal Lex dev comparison and exploratory efficiency checks."""
import json

import numpy as np

import formal_lex as lex
from replay_lexical import load_series, replay


def load_verified():
    series = load_series()
    report = json.loads((replay.RESULTS / "formal_lex_independent_dev.json").read_bytes())
    table = np.genfromtxt(replay.RESULTS / "formal_lex_independent_dev.csv", names=True,
                          delimiter=",", dtype=int)
    np.testing.assert_array_equal(table["retention_pct"], np.repeat([50, 70], 1500))
    for p in lex.LEVELS:
        arm = f"formal_lex_{p}"
        rows = table[table["retention_pct"] == p]
        np.testing.assert_array_equal(rows["seed"], np.repeat(lex.SEEDS, 500))
        np.testing.assert_array_equal(rows["dev_idx"], np.tile(np.arange(500), 3))
        c, n = rows["correct"], rows["n_tokens"]
        flags = np.stack([c, rows["truncated"], rows["repeated"]])
        if not np.isin(flags, [0, 1]).all() or (c & rows["truncated"]).any():
            raise ValueError(f"Invalid outcome flags for {arm}")
        if not ((n > 0) & (n <= 1536)).all():
            raise ValueError(f"Invalid length for {arm}")
        for seed in lex.SEEDS:
            summary = report["summaries"][f"{arm}_n1024_s{seed}_e5"]
            group = rows[rows["seed"] == seed]
            for field in ("correct", "repeated", "truncated"):
                np.testing.assert_equal(group[field].sum(), summary[field])
        series[arm] = c, n
    fits = {k: np.stack(series[k], axis=1).reshape(3, 500, 2) for k in report["per_seed"]}
    for key, value in lex.contrasts(fits).items():
        if report[key] != value:
            raise ValueError(f"Explorer replay differs for {key}")
    print("Reproduced all saved epoch-5 comparisons.")
    for label, metrics in report["gaps"].items():
        print(label)
        for k in ("accuracy_pp", "tokens", "correct_by_192_pp"):
            print(" ", k, metrics[k])
    return series


def compare_anchor(series, arm, ref, draws):
    # Only one prediction per question for each anchor. Resample the same
    # question indices across all seeds and both sides of the contrast.
    c, n = (x.reshape(3, 500) for x in series[arm])
    a, t = series[ref]
    print(f"\n{arm} minus {ref}")
    for key, diff in (("accuracy, pp", 100 * (c - a)), ("output tokens", n - t)):
        d = diff.mean(axis=0)
        lo, hi = np.percentile(d[draws].mean(axis=1), [2.5, 97.5])
        print(f"{key:18s} {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] by seed", diff.mean(axis=1))
    print(f"Output change {100 * (n.mean() / t.mean() - 1):+.2f}%")
    print(f"Correct per token change {100 * (c.mean() * t.mean() / (n.mean() * a.mean()) - 1):+.2f}%")
    for i, j in ((1, 1), (1, 0), (0, 1), (0, 0)):
        group = (c == i) & (a == j)
        print(f"Correct {i}/{j}  pairs {group.sum():3d}  "
              f"lengths {n[group].mean():.1f}/{np.broadcast_to(t, n.shape)[group].mean():.1f}  "
              f"contribution {np.where(group, n - t, 0).mean():+.2f}")


if __name__ == "__main__":
    data = load_verified()
    caps = (128, 160, 192, 224, 256, 320, 384, 512, 1536)
    print("\nModel, correct per 1k tokens, then % correct / mean charge by cap", caps)
    budgets = [replay.dev_budget(data, cap) for cap in caps]
    for name, (correct, tokens) in data.items():
        print(f"{name:23s} {1000 * correct.sum()/tokens.sum():.3f}",
              *(f"{b[name][0]:5.2f}/{b[name][1]:5.1f}" for b in budgets))
    idx = np.random.default_rng(lex.BOOT_SEED).integers(0, 500, (10000, 500))
    for pct in lex.LEVELS:
        for anchor in ("untouched", "full"):
            compare_anchor(data, f"formal_lex_{pct}", anchor, idx)
