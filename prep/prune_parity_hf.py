"""Pruning-correctness check, FP32 side: vllm-extras venv (container transformers 5.5.4), one GPU, `apptainer exec --nv`.

For steps on the vLLM greedy paths saved by prune_parity_vllm.py, scores every candidate deletion with Transformers in
FP32 (TF32 off) and compares the winners. Steps are visited in priority order (the first 8 deletions of every case,
then every 5th step and the last one) until the time budget runs out.

A winner is unambiguous when its FP32 margin over the runner-up exceeds TAU = 0.5 nats of summed log-probability over
the scoring region. TAU was fixed before this run: in job 12643960, whole-response summed log-probabilities differed
between vLLM bf16 and FP32 by up to 0.44 nats. Required: vLLM and FP32 pick the same token at every unambiguous step.
Exit 1 otherwise.

usage: python -I prune_parity_hf.py <root> <parity_vllm.json> <budget_minutes> <out.json>
"""
import json, sys, time
from pathlib import Path

import numpy as np

TAU, FIRST_STEPS, EVERY, BATCH = 0.5, 8, 5, 32


def keep_after(path_prefix, n):
    keep = [1] * n
    for d in path_prefix:
        keep[d] = 0
    return keep


def schedule(cases):
    """(case, step) pairs: steps 0..FIRST_STEPS-1 of every case first, then every EVERY-th step and each case's last."""
    order = []
    for k in range(max(len(c["steps"]) for c in cases)):
        for ci, c in enumerate(cases):
            n = len(c["steps"])
            if k < n and (k < FIRST_STEPS or k % EVERY == 0 or k == n - 1):
                order.append((ci, k))
    return order


def compare(cands, s_v, s_f, vllm_winner):
    """Winner agreement and margins for one step. s_v, s_f: summed log-probs per candidate (vLLM, FP32)."""
    s_v, s_f = np.asarray(s_v, dtype=np.float64), np.asarray(s_f, dtype=np.float64)
    order_f = sorted(range(len(cands)), key=lambda i: (-s_f[i], i))  # best first, lowest index on ties
    order_v = sorted(range(len(cands)), key=lambda i: (-s_v[i], i))
    w_f, v = order_f[0], cands.index(vllm_winner)
    d = s_v - s_f  # a shared offset does not change rankings; differences relative to the FP32 winner do
    return {"agree": cands[w_f] == vllm_winner, "fp32_winner": cands[w_f], "vllm_winner": vllm_winner,
            "margin_fp32": float(s_f[order_f[0]] - s_f[order_f[1]]) if len(cands) > 1 else float("inf"),
            "margin_vllm": float(s_v[order_v[0]] - s_v[order_v[1]]) if len(cands) > 1 else float("inf"),
            "fp32_regret_of_vllm_choice": float(s_f[w_f] - s_f[v]),
            "vllm_choice_rank_in_fp32": 1 + int(np.sum(s_f > s_f[v])),
            "max_relative_error": float(np.max(np.abs(d - d[w_f]))), "offset_median": float(np.median(d))}


def main():
    root, src, budget, out = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]) * 60, Path(sys.argv[4])
    import torch, transformers
    from transformers import AutoModelForCausalLM
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    data = json.loads(src.read_text())
    cases = data["cases"]
    print(f"transformers {transformers.__version__} torch {torch.__version__}; {len(cases)} cases from vLLM {data['vllm']}; "
          f"TF32 matmul allowed: {torch.backends.cuda.matmul.allow_tf32}", flush=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(root / "models/Qwen2.5-7B-Instruct", dtype=torch.float32,
                                                 device_map="cuda", attn_implementation="sdpa").eval()
    print(f"Qwen loaded in fp32 in {time.time() - t0:.0f}s", flush=True)

    def fp32_sums(seqs, T):
        sums = []
        for i in range(0, len(seqs), BATCH):
            ids = torch.tensor(seqs[i:i + BATCH], device="cuda")  # one step's candidates all have the same length
            with torch.no_grad():
                logits = model(input_ids=ids, logits_to_keep=T + 1).logits[:, :-1].float()  # predict the last T tokens
            lp = torch.log_softmax(logits, -1).gather(2, ids[:, -T:, None])[..., 0]
            sums += lp.double().sum(1).tolist()
        return sums

    t0, rows = time.time(), []
    order = schedule(cases)
    print(f"{len(order)} steps scheduled; budget {budget / 60:.0f} min\n"
          "case step cands agree margin_fp32 margin_vllm regret rank max_rel_err  sec", flush=True)
    for ci, k in order:
        if time.time() - t0 > budget:
            print(f"time budget reached after {len(rows)} of {len(order)} steps", flush=True)
            break
        c = cases[ci]
        st, path, n = c["steps"][k], c["path"], c["n_reason"]
        keep = keep_after(path[:k], n)
        cands = [d for d in range(n) if keep[d]]
        assert cands == st["cands"], (ci, k)
        seqs = [c["pre"] + [r for j, r in enumerate(c["reason"]) if keep[j] and j != d] + c["post"] for d in cands]
        T = len(cands) - 1 + c["n_post"]
        ts = time.time()
        s_f = fp32_sums(seqs, T)
        r = {"case": ci, "qid": c["qid"], "step": k, "n_cands": len(cands), **compare(cands, st["sum"], s_f, path[k]),
             "seconds": time.time() - ts}
        rows.append(r)
        print(f"{ci:4d} {k:4d} {len(cands):5d} {str(r['agree']):5s} {r['margin_fp32']:11.4f} {r['margin_vllm']:11.4f} "
              f"{r['fp32_regret_of_vllm_choice']:6.3f} {r['vllm_choice_rank_in_fp32']:4d} {r['max_relative_error']:11.4f} "
              f"{r['seconds']:4.0f}", flush=True)
        out.write_text(json.dumps({"tau": TAU, "rows": rows}))

    if not rows:
        sys.exit("no steps compared")
    m = np.array([r["margin_fp32"] for r in rows])
    unamb = [r for r in rows if r["margin_fp32"] > TAU]
    bad = [r for r in unamb if not r["agree"]]
    dis = [r for r in rows if not r["agree"]]
    err = np.array([r["max_relative_error"] for r in rows])
    print(f"\n{len(rows)} steps compared in {(time.time() - t0) / 60:.1f} min; winners agree at {len(rows) - len(dis)}")
    print(f"FP32 margin quantiles (nats) p10/p50/p90: {np.percentile(m, 10):.3f}/{np.percentile(m, 50):.3f}/"
          f"{np.percentile(m, 90):.3f}; below 0.05: {int(np.sum(m < 0.05))}, below 0.1: {int(np.sum(m < 0.1))}, "
          f"below TAU={TAU}: {int(np.sum(m <= TAU))}")
    print(f"vLLM-vs-FP32 ranking error per step (max over candidates, relative to the FP32 winner) p50/p90/max: "
          f"{np.percentile(err, 50):.3f}/{np.percentile(err, 90):.3f}/{err.max():.3f}")
    for r in dis:
        print(f"  disagreement: case {r['case']} step {r['step']}: FP32 margin {r['margin_fp32']:.4f}, vLLM choice is "
              f"FP32 rank {r['vllm_choice_rank_in_fp32']}, {r['fp32_regret_of_vllm_choice']:.4f} nats below the FP32 winner")
    print(f"unambiguous steps (FP32 margin > {TAU}): {len(unamb)}; disagreements among them: {len(bad)}")
    print("PARITY PASS" if not bad else "PARITY FAIL")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
