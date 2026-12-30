"""Reproduce the epoch-5 lexical studies from dev outcomes, using NumPy only."""
import json

import numpy as np

import formal_lex_gemini as lex
import replay_gsm8k as replay
import stage_guard as guard


def load_series():
    series = replay.dev_outcomes()
    results = replay.RESULTS
    guarded, formal = [
        np.genfromtxt(results / filename, names=True, delimiter=",", dtype=int)
        for filename in ("guard_dev.csv", "formal_lex_dev.csv")
    ]
    np.testing.assert_array_equal(np.sort(np.unique(formal["retention_pct"])), [50, 70])
    tables = [(guard.ARM, "guarded", guarded)]
    for p in lex.LEVELS:
        tables.append((f"{lex.ARM_PREFIX}_{p}", "lex", formal[formal["retention_pct"] == p]))
    for name, prefix, rows in tables:
        np.testing.assert_array_equal(rows["seed"], np.repeat(np.arange(3), 500))
        np.testing.assert_array_equal(rows["dev_idx"], np.tile(np.arange(500), 3))
        c, n = rows[prefix + "_correct"], rows[prefix + "_n_tokens"]
        if not (np.isin(c, [0, 1]).all() and ((n > 0) & (n <= 1536)).all()):
            raise ValueError(f"Invalid outcomes in {name}")
        if (c & rows[prefix + "_truncated"]).any():
            raise ValueError(f"Truncated success in {name}")
        series[name] = c, n
    for p in lex.LEVELS:
        series[f"math_random_{p}"] = series.pop(f"protected_{p}")
    return series


def verify(series):
    """Check both paired reports, preserving each study's own bootstrap seed."""
    results = replay.RESULTS
    reference = json.loads((results / "guard_dev.json").read_bytes())
    guarded = {a: np.stack(series[a], axis=1).reshape(3, 500, 2) for a in (guard.ARM, *guard.REFS)}
    for k, v in guard.contrasts(guarded).items():
        if reference[k] != v:
            raise ValueError(f"Guard replay differs for {k}")

    reference = json.loads((results / "formal_lex_gemini_dev.json").read_bytes())
    correct, lengths = {}, {}
    for p in lex.LEVELS:
        for policy in ("greedy", "math_random", lex.ARM_PREFIX):
            arm = f"{policy}_{p}"
            for seed in lex.SEEDS:
                label = lex.eval_label(arm, seed)
                correct[label], lengths[label] = (v.reshape(3, 500)[seed] for v in series[arm])
    if lex.paired_contrasts(correct, lengths) != reference["contrasts"]:
        raise ValueError("Formal Lex replay differs")


def budget_gap(series, a, b, cap=192):
    """Exploratory paired gaps for all questions, including unfinished outputs."""
    def metrics(name):
        c, n = series[name]
        return np.stack([100 * c, n, 100 * c * (n <= cap), 100 * (n <= cap), np.minimum(n, cap)])

    diff = (metrics(a) - metrics(b)).reshape(5, 3, 500).mean(axis=1)
    draws = np.random.default_rng(lex.BOOT_SEED).integers(0, 500, size=(lex.BOOT, 500))
    for key, v in zip(("accuracy_pp", "tokens", "correct_by_cap_pp", "finished_pp", "charged"), diff):
        lo, hi = np.percentile(v[draws].mean(axis=1), [2.5, 97.5])
        print(f"  {key:20} {v.mean():7.2f} [{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    data = load_series()
    verify(data)
    print("Both dev reports reproduced. Each cell gives % correct by cap / mean tokens charged.")
    caps = (128, 160, 192, 224, 256, 384, 1536)
    print(f"{'Model':23}", *(f"{cap:12}" for cap in caps))
    budgets = [replay.dev_budget(data, cap) for cap in caps]
    for arm in data:
        print(f"{arm:23}", *(f"{row[arm][0]:6.2f}/{row[arm][1]:5.1f}" for row in budgets))
    for other in ("greedy_50", "math_random_50", guard.ARM):
        print(f"Formal Lex 50% minus {other}, 192-token cap")
        budget_gap(data, "formal_lex_gemini_50", other)
