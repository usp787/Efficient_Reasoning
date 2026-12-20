"""Resumable greedy JOINT pruning with the shared-prefix BF16 scorer from benchmark 12653874.

Each step scores every single-token deletion of the kept reasoning: prompt fixed, kept reasoning plus answer and
turn ending scored (bench_torch.score, shared=True). It deletes the highest-scoring candidate, ties going to the
lowest original index (bench_prune.rank), as the authors' lowest-perplexity rule does at equal scored length.
The record holds the deletion path in original reasoning indices plus per-step diagnostics. The scorer depends
only on the current state, so resuming from a saved path continues exactly where the run stopped.
"""
import math
import time

import bench_torch
from bench_prune import candidates, rank, save


def n_deletions(n, keep_ratio):
    """The authors' stopping point: keep int(n * keep_ratio) reasoning tokens."""
    return n - int(n * keep_ratio)


def state_after(ex, path):
    gone = set(path)
    if len(gone) != len(path) or not gone <= set(range(len(ex["reason"]))):
        raise ValueError(f"invalid deletion path for {ex['key']}")
    keep = [i for i in range(len(ex["reason"])) if i not in gone]
    return dict(key=ex["key"], pre=ex["pre"], post=ex["post"], reason=[ex["reason"][i] for i in keep], indices=keep)


def logical_tokens(s):
    """Benchmark 12653874's unit: candidates times candidate length minus one."""
    n = len(s["reason"])
    return n * (len(s["pre"]) + n - 1 + len(s["post"]))


def top(s, scores, k=3):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], s["indices"][i]))[:k]
    return [[s["indices"][i], scores[i]] for i in order]


def new_record(ex, keep_ratio, n_del=None):
    """Stop at the authors' point for keep_ratio, or after exactly n_del deletions (keep_ratio=None)."""
    n = len(ex["reason"])
    if n_del is None:
        n_del = n_deletions(n, keep_ratio)
    elif keep_ratio is not None or not 0 <= n_del <= n:
        raise ValueError("give keep_ratio or a valid n_del, not both")
    return dict(key=ex["key"], n=n, keep_ratio=keep_ratio, n_del=n_del, path=[], margin=[],
                top=[], seconds=[], logical_tokens=[], done=False)


def step(model, ex, path, tile=32):
    """Score one state. Returns (state, scores, winner, margin); margin is None with a single candidate."""
    s = state_after(ex, path)
    scores = bench_torch.score(model, s, candidates(s), shared=True, tile=tile)
    if len(scores) == 1:
        if not math.isfinite(scores[0]):
            raise ValueError(f"nonfinite score for {ex['key']}")
        return s, scores, s["indices"][0], None
    r = rank(s, scores)
    return s, scores, r["winner"], r["margin"]


def run(model, ex, rec, *, deadline=math.inf, save_to=None, save_every=30.0, tile=32, reached=None):
    """Extend rec["path"] toward rec["n_del"]. Returns True when complete, False if the deadline came first.

    Timing per step covers candidate construction, scoring and ranking, as in the benchmark.
    An optional predicate on the deletion path can shorten the run at the first exact student-length match.
    """
    if rec["key"] != ex["key"] or rec["n"] != len(ex["reason"]):
        raise ValueError(f"record does not belong to {ex['key']}")
    last = time.monotonic()
    while len(rec["path"]) < rec["n_del"] and time.time() < deadline:
        t = time.perf_counter()
        s, scores, winner, margin = step(model, ex, rec["path"], tile)
        seconds = time.perf_counter() - t
        rec["path"].append(winner)
        rec["margin"].append(margin)
        rec["top"].append(top(s, scores))
        rec["seconds"].append(seconds)
        rec["logical_tokens"].append(logical_tokens(s))
        if reached is not None and reached(rec["path"]):
            rec["n_del"] = len(rec["path"])
        if save_to is not None and time.monotonic() - last >= save_every:
            save(save_to, rec)
            last = time.monotonic()
    rec["done"] = len(rec["path"]) == rec["n_del"]
    if save_to is not None:
        save(save_to, rec)
    return rec["done"]


def replay(model, ex, rec, first, count=3, tile=32):
    """Rescore logged steps from the saved path alone. Resuming is exact when every entry is True."""
    return [top(*step(model, ex, rec["path"][:k], tile)[:2]) == rec["top"][k]
            for k in range(first, min(first + count, len(rec["path"])))]
