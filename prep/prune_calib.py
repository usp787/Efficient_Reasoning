"""End-to-end calibration of greedy JOINT pruning with the shared-prefix BF16 scorer. See prune_calib.slurm.

Benchmark 12653874 timed single fixed steps. This job times complete pruning paths before the pilot is sized.
Phases run as separate processes:
  freeze     12 of the authors' published train demonstrations (train split, no U+FFFD) at evenly spaced length
             quantiles, built as prune_with_greedy.py builds them; the answer is rebuilt as {"answer": "<gold>"}.
  vllm_loop  Diagnostic. Reruns parity job 12648679's vLLM loop on two of its cases, timing llm.generate apart
             from Python post-processing. That loop ran at about 9,500 tokens/s; the benchmark's vLLM steps at
             31,600. This locates the gap: the node, or the loop.
  prune      Full paths to 10% retention, checkpointed; time to 70% is read off the same path. Stops at DEADLINE.
             Then a replay check (resume exactness) and a per-forward profile of a few states.
  fp32check  One visited state per trace, from early to late steps, rescored with FP32 Transformers.
  summary    Rates, per-trace times, projections, FP32 agreement, published-order agreement, GPU telemetry.
             Exits nonzero after saving if FP32 disagrees on a clear-cut step or the replay check fails.

usage: python -I prune_calib.py <phase> <root> <out>      (DEADLINE: Unix time limit for prune and fp32check)
"""
import csv
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prune_greedy as pg
from bench_prune import MODEL, TAU, candidates, fingerprint, rank, read, save

TARGET = 0.10
CHECK = 0.70
N_TRACES = 12
ORDER = (6, 0, 11, 3, 9, 1, 8, 4, 10, 2, 7, 5)  # quantile ranks, alternating lengths so a time-out keeps a spread
PARITY = "parity/12648679/parity_vllm.json"
VLLM_CASES = ("26", "49")  # parity cases 1 and 5: 61 s and 106 s there
PILOT, FULL = 256, 6650


def tokenizer(root):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(root / MODEL, local_files_only=True)
    markers = ["<reason>", "</reason>"]
    tok.add_special_tokens({"additional_special_tokens": markers})
    return tok, {k: tok.convert_tokens_to_ids(k) for k in markers}


def freeze(root, out):
    from prune_parity_vllm import DEMO, build, load_cases
    tok, marker = tokenizer(root)
    pool = load_cases(root, 100)  # every train-split demonstration without U+FFFD, sorted by length
    picks = [pool[round((i + 0.5) * len(pool) / N_TRACES - 0.5)] for i in range(N_TRACES)]
    states = []
    for j in ORDER:
        case = picks[j]
        _, (pre, reason, post) = build(tok, marker, case)
        if not pre or not reason or not post:
            raise ValueError(f"invalid token boundaries for qid {case['qid']}")
        aligned = len(reason) == len(case["token_texts"]) and tok.decode(reason) == case["reasoning"]
        states.append(dict(key=f"q{case['qid']}", qid=str(case["qid"]), quantile_rank=j, pre=pre, reason=reason,
                           post=post, aligned=aligned, published_order=case["published_order"] if aligned else None))
    if len({s["key"] for s in states}) != len(states):
        raise ValueError("duplicate traces")
    # Projection weights: all 100 published traces, as the README's earlier estimate used.
    demos = [json.loads(line) for line in (root / DEMO).read_text(encoding="utf-8").splitlines() if line.strip()]
    lengths = sorted(len(d["reason_tokens_json"]) for d in demos)
    data = dict(states=states, projection_lengths=lengths)
    data["sha256"] = fingerprint(data)
    save(out / "states.json", data)
    print("FROZEN", data["sha256"], [(s["key"], len(s["reason"]), s["aligned"]) for s in states],
          f"projection lengths: {len(lengths)}, mean {statistics.mean(lengths):.1f}", flush=True)


def load_states(out):
    data = read(out / "states.json")
    sha = data.pop("sha256")
    if fingerprint(data) != sha:
        raise ValueError("states.json changed after freeze")
    return data


def vllm_loop(root, out):
    import prune_parity_vllm as pv
    import vllm
    from vllm import LLM, SamplingParams
    tok, marker = tokenizer(root)
    cases = pv.load_cases(root, pv.N_CASES)  # the parity job's 8 cases
    built = [pv.build(tok, marker, c) for c in cases]
    prior = {str(c["qid"]): c for c in read(root / PARITY)["cases"]}
    llm = LLM(model=str(root / MODEL), tensor_parallel_size=1, gpu_memory_utilization=0.85, dtype="bfloat16",
              max_model_len=max(len(ids) for ids, _ in built) + 1)  # parity job settings
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
    timer = dict(generate=0.0, post=0.0, calls=0)

    def score(seqs):  # the parity job's scorer, with two timers
        t = time.perf_counter()
        outs = llm.generate([{"prompt_token_ids": s} for s in seqs], sampling_params=[sp] * len(seqs), use_tqdm=False)
        t2 = time.perf_counter()
        res = []
        for s, o in zip(seqs, outs):
            pl = o.prompt_logprobs
            assert len(pl) == len(s)
            res.append([0.0] + [pl[i][s[i]].logprob for i in range(1, len(s))])
        timer["generate"] += t2 - t
        timer["post"] += time.perf_counter() - t2
        timer["calls"] += 1
        return res

    pre, reason, post = built[0][1]  # untimed warm-up step, as the parity job's case 0 ran first
    score(pv.candidates(pre, reason, post, [1] * len(reason))[1])
    rows = []
    for qid in VLLM_CASES:
        i = next(k for k, c in enumerate(cases) if str(c["qid"]) == qid)
        pre, reason, post = built[i][1]
        n_del = len(reason) - int(len(reason) * pv.KEEP_RATIO)
        timer.update(generate=0.0, post=0.0, calls=0)
        t = time.time()
        path, steps = pv.greedy(score, pre, reason, post, n_del)
        seconds = time.time() - t
        tokens = sum(len(s["cands"]) * (len(pre) + len(reason) - k - 1 + len(post)) for k, s in enumerate(steps))
        before = prior[qid]
        diff = next((k for k, (a, b) in enumerate(zip(path, before["path"])) if a != b), None)
        rows.append(dict(qid=qid, n=len(reason), steps=n_del, tokens=tokens, seconds=seconds, rate=tokens / seconds,
                         generate_s=timer["generate"], post_s=timer["post"],
                         other_s=seconds - timer["generate"] - timer["post"],
                         parity_seconds=before["seconds"], parity_rate=tokens / before["seconds"],
                         same_path_as_parity=path == before["path"], first_path_difference=diff))
        print("VLLM_LOOP", rows[-1], flush=True)
        save(out / "vllm_loop.json", dict(vllm=vllm.__version__, cases=rows))


def deadline():
    return float(os.environ.get("DEADLINE", "inf"))


def paths_dir(out):
    d = out / "paths"
    d.mkdir(exist_ok=True)
    return d


def prune(root, out):
    import torch
    import transformers
    import bench_torch
    from bench_prune import torch_model
    print("VERSIONS", torch.__version__, transformers.__version__, flush=True)
    states = load_states(out)["states"]
    model = torch_model(root, False)  # BF16, SDPA, TF32 off: the benchmark's settings
    warm = min(states, key=lambda s: len(s["reason"]))
    pg.step(model, warm, [])  # untimed: CUDA context, kernels, allocator
    d = paths_dir(out)
    stop = deadline()
    for ex in states:
        f = d / f"{ex['key']}.json"
        rec = read(f) if f.exists() else pg.new_record(ex, TARGET)
        if rec["done"]:
            continue
        t = time.time()
        complete = pg.run(model, ex, rec, deadline=stop, save_to=f)
        n70 = pg.n_deletions(rec["n"], CHECK)
        t70 = sum(rec["seconds"][:n70]) if len(rec["path"]) >= n70 else None
        print(f"TRACE {ex['key']} n={rec['n']} steps={len(rec['path'])}/{rec['n_del']} wall={time.time() - t:.0f}s "
              f"to70={t70 and round(t70, 1)}s to10={round(sum(rec['seconds']), 1) if complete else None}s "
              f"rate={sum(rec['logical_tokens']) / max(sum(rec['seconds']), 1e-9):.0f} logical tok/s "
              f"margins<0.5: {sum(m is not None and m < TAU for m in rec['margin'])}", flush=True)
        if not complete:
            print("DEADLINE reached; remaining traces left for a later run", flush=True)
            break

    done = [(ex, read(d / f"{ex['key']}.json")) for ex in states if (d / f"{ex['key']}.json").exists()]
    done = [(ex, rec) for ex, rec in done if rec["done"]]
    # Both checks take seconds, so they run even after the deadline (the job reserves time after it).
    if done:
        ex, rec = done[0]
        first = rec["n_del"] // 2
        same = pg.replay(model, ex, rec, first)
        save(out / "replay.json", dict(key=ex["key"], first_step=first, identical=same))
        print("REPLAY", ex["key"], first, same, flush=True)

    if done:
        by_len = sorted(done, key=lambda x: x[1]["n"])
        mid, longest = by_len[len(by_len) // 2], by_len[-1]
        plan = [(mid, f) for f in (1.0, 0.7, 0.3, 0.1)] + ([(longest, 1.0)] if longest is not mid else [])
        profile = []
        for (ex, rec), f in plan:
            k = pg.n_deletions(rec["n"], f)
            s = pg.state_after(ex, rec["path"][:k])
            stats = []
            t = time.perf_counter()
            bench_torch.score(model, s, candidates(s), shared=True, stats=stats)
            total = time.perf_counter() - t
            tiles = [x for x in stats if x["part"] == "tile"]
            profile.append(dict(key=ex["key"], kept_fraction=f, kept=len(s["reason"]), seconds=total,
                                prefix_s=sum(x["seconds"] for x in stats if x["part"] == "prefix"),
                                body_s=sum(x["body_s"] for x in tiles), head_s=sum(x["head_s"] for x in tiles),
                                forwards=stats))
            p = profile[-1]
            print(f"PROFILE {ex['key']} kept {f:.0%} ({p['kept']} tokens): total {total:.3f}s, prefix {p['prefix_s']:.3f}, "
                  f"body {p['body_s']:.3f}, head {p['head_s']:.3f}; smallest tile input "
                  f"{min(x['input_tokens'] for x in tiles)} tokens", flush=True)
        save(out / "profile.json", profile)


def fp32check(root, out):
    import bench_torch
    from bench_prune import torch_model
    states = load_states(out)["states"]
    d = out / "paths"
    recs = [(ex, read(d / f"{ex['key']}.json")) for ex in states if (d / f"{ex['key']}.json").exists()]
    recs = [(ex, rec) for ex, rec in recs if len(rec["path"]) >= 1]
    model = torch_model(root, True)
    rows = []
    stop = deadline()
    for i, (ex, rec) in enumerate(recs):
        if time.time() >= stop:
            print("DEADLINE reached in fp32check", flush=True)
            break
        k = min(int((i + 0.5) / len(recs) * len(rec["path"])), len(rec["path"]) - 1)
        s = pg.state_after(ex, rec["path"][:k])
        t = time.perf_counter()
        scores = bench_torch.reference(model, s, candidates(s))
        ref = rank(s, scores)
        pos = {idx: j for j, idx in enumerate(s["indices"])}
        ours = rec["path"][k]
        rows.append(dict(key=ex["key"], step=k, kept=len(s["reason"]), ours=ours, fp32_winner=ref["winner"],
                         fp32_margin=ref["margin"], agree=ours == ref["winner"], clear=ref["margin"] > TAU,
                         ours_rank_in_fp32=1 + sum(x > scores[pos[ours]] for x in scores),
                         bf16_margin=rec["margin"][k],
                         top3_abs_diff=[abs(scores[pos[idx]] - v) for idx, v in rec["top"][k]],
                         seconds=time.perf_counter() - t))
        print("FP32", rows[-1], flush=True)
        save(out / "fp32check.json", dict(tau=TAU, rows=rows))


def fit(points):
    """Least-squares power law seconds = c * n**b; None with fewer than three points."""
    if len(points) < 3:
        return None
    xs = [math.log(n) for n, _ in points]
    ys = [math.log(t) for _, t in points]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return math.exp(my - b * mx), b


def telemetry(out):
    f = out / "gpu_ext.csv"
    if not f.exists():
        return None
    try:
        rows = list(csv.reader(f.read_text().splitlines()[1:]))
        num = lambda v: float(v.strip().split()[0])
        busy = [r for r in rows if len(r) >= 8 and num(r[7]) >= 50]
        if not busy:
            return dict(samples=len(rows), busy_samples=0)
        sm = sorted(num(r[1]) for r in busy)
        reasons = {}
        for r in busy:
            reasons[r[6].strip()] = reasons.get(r[6].strip(), 0) + 1
        return dict(samples=len(rows), busy_samples=len(busy), sm_mhz_median=statistics.median(sm), sm_mhz_min=sm[0],
                    power_w_median=statistics.median(num(r[3]) for r in busy), power_limit_w=num(busy[0][4]),
                    temp_c_max=max(num(r[5]) for r in busy), throttle_reasons=reasons)
    except (ValueError, IndexError) as e:
        return dict(error=str(e))


def summary(root, out):
    data = load_states(out)
    states, lengths = data["states"], data["projection_lengths"]
    d = out / "paths"
    traces, all_s, all_t, s70, t70s = [], 0.0, 0, 0.0, 0
    for ex in states:
        f = d / f"{ex['key']}.json"
        if not f.exists():
            traces.append(dict(key=ex["key"], n=len(ex["reason"]), steps=0))
            continue
        rec = read(f)
        n70 = pg.n_deletions(rec["n"], CHECK)
        row = dict(key=ex["key"], n=rec["n"], steps=len(rec["path"]), n_del=rec["n_del"], done=rec["done"],
                   to70_s=sum(rec["seconds"][:n70]) if len(rec["path"]) >= n70 else None,
                   to10_s=sum(rec["seconds"]) if rec["done"] else None,
                   near_ties=sum(m is not None and m < TAU for m in rec["margin"]))
        if ex["aligned"] and len(rec["path"]) >= n70:
            pub = ex["published_order"][:n70]
            ours = rec["path"][:n70]
            row["published_prefix_agreement"] = next((k for k, (a, b) in enumerate(zip(ours, pub)) if a != b), n70)
            row["published_70_overlap"] = len(set(ours) & set(pub)) / n70
        traces.append(row)
        all_s += sum(rec["seconds"])
        all_t += sum(rec["logical_tokens"])
        s70 += sum(rec["seconds"][:n70])
        t70s += sum(rec["logical_tokens"][:n70])

    proj = {}
    for name, key in (("to70", "to70_s"), ("to10", "to10_s")):
        f = fit([(t["n"], t[key]) for t in traces if t.get(key)])
        if f:
            c, b = f
            per = statistics.mean(c * n ** b for n in lengths)
            proj[name] = dict(c=c, exponent=b, mean_seconds_per_trace=per,
                              pilot_h200_hours=PILOT * per / 3600, full_h200_hours=FULL * per / 3600)
    result = dict(traces=traces, logical_rate=all_t / all_s if all_s else None,
                  logical_rate_to70=t70s / s70 if s70 else None, projection=proj,
                  projection_basis=f"power law fit over traces, averaged over the {len(lengths)} published lengths")
    for name in ("vllm_loop", "replay", "fp32check"):
        f = out / f"{name}.json"
        result[name] = read(f) if f.exists() else None
    prof = out / "profile.json"
    if prof.exists():
        result["profile"] = [{k: v for k, v in p.items() if k != "forwards"} for p in read(prof)]
    result["gpu"] = telemetry(out)
    fp = result["fp32check"]["rows"] if result["fp32check"] else []
    result["fp32_clear_misses"] = [r for r in fp if r["clear"] and not r["agree"]]
    result["fp32_close_misses"] = [r for r in fp if not r["clear"] and not r["agree"]]
    save(out / "summary.json", result)

    for t in traces:
        print("TRACE", t, flush=True)
    print(f"RATE {result['logical_rate']} logical tok/s overall, {result['logical_rate_to70']} to 70%", flush=True)
    for name, p in proj.items():
        print(f"PROJECTION {name}: {p['mean_seconds_per_trace']:.0f} s per trace, pilot {p['pilot_h200_hours']:.1f} "
              f"H200-h, full {p['full_h200_hours']:.0f} H200-h (exponent {p['exponent']:.2f})", flush=True)
    print(f"FP32 {len(fp)} states, clear misses {len(result['fp32_clear_misses'])}, "
          f"close misses {len(result['fp32_close_misses'])}", flush=True)
    print("REPLAY", result["replay"], flush=True)
    print("GPU", result["gpu"], flush=True)
    if result["fp32_clear_misses"] or (result["replay"] and not all(result["replay"]["identical"])):
        raise SystemExit("clear-cut FP32 disagreement or inexact replay: inspect summary.json")


if __name__ == "__main__":
    phase, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    dict(freeze=freeze, vllm_loop=vllm_loop, prune=prune, fp32check=fp32check, summary=summary)[phase](root, out)
