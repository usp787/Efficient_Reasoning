"""Pruning-correctness check, vLLM side: vllm-extras venv (vLLM 0.19.1 container), one GPU, `apptainer exec --nv`.

Plan section 3: before scaling, compare JOINT deletion winners between vLLM and FP32 Transformers on 8 short training
cases. This script produces the vLLM half; prune_parity_hf.py rescoring in FP32 is the other half.

Cases: the 8 shortest train-split traces without U+FFFD among the authors' 100 published Qwen->Qwen JOINT demos. The demo
file has the reasoning tokens and the authors' deletion order but not the answer text, so the answer is rebuilt as
{"answer": "<gold>"}.
1. Builds each sequence as the authors' prune_with_greedy.py does: chat template with <reason>...</reason> markers, then
   the marker IDs removed. The scoring region is the remaining reasoning + answer + end of turn.
2. Greedy JOINT pruning to 70% retention with vLLM prompt_logprobs (bf16), mirroring the authors' loop: one generate
   call per step with every single-token deletion in index order; the winner has the lowest perplexity of the scoring
   region, the lowest index on ties. Every candidate's summed log-probability is saved at every step.
3. Fidelity: the authors' own get_greedy_pruned_question_reason_answer must give the same deletion order on the first
   two cases. Agreement with the published deletion order (deleted_step) is reported for every case.
4. Batch composition (job 12643960 saw a 0.979 change in one per-token log-probability): at the first and the middle
   step, the candidates are rescored in reverse order and one at a time. Reports where the largest per-token changes
   fall (prompt or scoring region), how much candidate scores move and whether the winner changes.

usage: python -I prune_parity_vllm.py <root> <out.json>
"""
import json, re, sys, time, types, unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir; chat_format.py lives here
from chat_format import GSM8K_SYSTEM

N_CASES, KEEP_RATIO, N_FIDELITY = 8, 0.7, 2
DEMO = "repos/greedy-token-pruner/docs/data/category-prompt-response-qwen-2.5-7b-qwen-2.5-7b-reason-answer-gsm8k-train.jsonl"


def norm(q):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", q)).strip()


def perplexity(lps):
    """The authors' perplexity_from_logprobs."""
    a = np.asarray(lps, dtype=np.float64)
    return 1e32 if a.size == 0 else min(float(np.exp(-a.mean())), 1e32)


def load_cases(root, n_cases):
    import pyarrow.parquet as pq
    gold, split_of = {}, {}
    for s in ("train", "dev"):
        for r in pq.read_table(root / f"data/raw/greedy-token-pruner__gsm8k/data/{s}-00000-of-00001.parquet").to_pylist():
            gold[norm(r["question"])] = r["answer"].split("####")[1].strip()  # as the authors' get_user_prompt_and_answer
            split_of[norm(r["question"])] = s
    pool = []
    for r in (json.loads(l) for l in (root / DEMO).read_text(encoding="utf-8").splitlines() if l.strip()):
        toks = sorted(r["reason_tokens_json"], key=lambda t: t["token_position"])
        reasoning = "".join(t["token_text"] for t in toks)
        if split_of.get(norm(r["question"])) != "train" or "\ufffd" in reasoning:
            continue
        published = [t["token_position"] for t in sorted(toks, key=lambda t: t["deleted_step"])]
        pool.append({"qid": r["question_id"], "question": r["question"], "reasoning": reasoning,
                     "token_texts": [t["token_text"] for t in toks], "published_order": published,
                     "answer": '{"answer": "%s"}' % gold[norm(r["question"])].replace(",", "")})
    pool.sort(key=lambda c: (len(c["token_texts"]), int(c["qid"])))
    return pool[:n_cases]


def build(tok, marker, case):
    """pre / reason / post token IDs exactly as prune_with_greedy.py splits chat_template_token_ids."""
    msgs = [{"role": "system", "content": GSM8K_SYSTEM}, {"role": "user", "content": case["question"]},
            {"role": "assistant", "content": "<reason>" + case["reasoning"] + "</reason>" + case["answer"]}]
    # tokenize=False + encode: transformers 5 returns a dict from apply_chat_template(tokenize=True); same IDs.
    ids = tok.encode(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False), add_special_tokens=False)
    parts, cur = ([], [], []), 0
    for i in ids:
        if i == marker["<reason>"]:
            cur = 1
        elif i == marker["</reason>"]:
            cur = 2
        else:
            parts[cur].append(i)
    return ids, parts


def candidates(pre, reason, post, keep):
    """Every single-token deletion of the kept reasoning, in index order (the authors' candidate order)."""
    idxs, seqs = [], []
    for d in range(len(reason)):
        if keep[d]:
            idxs.append(d)
            seqs.append(pre + [r for j, (k, r) in enumerate(zip(keep, reason)) if k and j != d] + post)
    return idxs, seqs


def greedy(score, pre, reason, post, n_del):
    """score(seqs) -> per-token log-probs (position 0 = 0.0). Returns the deletion order and per-step candidate scores."""
    keep, path, steps = [1] * len(reason), [], []
    for step in range(n_del):
        idxs, seqs = candidates(pre, reason, post, keep)
        T = len(idxs) - 1 + len(post)  # kept reasoning after this deletion + post-reasoning tokens
        lps = score(seqs)
        ppl = [perplexity(lp[-T:]) for lp in lps]
        sums = [float(np.sum(np.asarray(lp[-T:], dtype=np.float64))) for lp in lps]
        best = min(range(len(idxs)), key=lambda i: ppl[i])  # first minimum = lowest index, as the authors' min()
        path.append(idxs[best])
        keep[idxs[best]] = 0
        steps.append({"cands": idxs, "sum": sums, "ppl": ppl})
    return path, steps


def keep_after(path_prefix, n):
    keep = [1] * n
    for d in path_prefix:
        keep[d] = 0
    return keep


def batch_check(score, pre, reason, post, path, step, stored_sums):
    """Rescore one step's candidates in index order, reversed and one at a time; locate the largest changes."""
    idxs, seqs = candidates(pre, reason, post, keep_after(path[:step], len(reason)))
    L, T = len(seqs[0]), len(idxs) - 1 + len(post)
    base = score(seqs)
    variants = {"reversed": score(seqs[::-1])[::-1], "one at a time": [score([s])[0] for s in seqs]}
    sums = lambda lps: [float(np.sum(np.asarray(lp[-T:], dtype=np.float64))) for lp in lps]
    s_base = sums(base)
    out = {"step": step, "n_cands": len(idxs), "len": L, "scoring_tokens": T,
           "repeat_vs_stored_max_abs": max(abs(a - b) for a, b in zip(s_base, stored_sums))}
    w_base = max(range(len(idxs)), key=lambda i: (s_base[i], -i))
    for name, lps in variants.items():
        diffs = np.abs(np.asarray(lps, dtype=np.float64)[:, 1:] - np.asarray(base, dtype=np.float64)[:, 1:])
        prompt_d, region_d = diffs[:, : L - 1 - T], diffs[:, L - 1 - T:]
        c, p = np.unravel_index(int(np.argmax(diffs)), diffs.shape)
        s_var = sums(lps)
        w_var = max(range(len(idxs)), key=lambda i: (s_var[i], -i))
        out[name] = {"max_token_diff_prompt": float(prompt_d.max()) if prompt_d.size else 0.0,
                     "max_token_diff_scoring": float(region_d.max()),
                     "mean_token_diff_scoring": float(region_d.mean()),
                     "largest_at": {"candidate": int(c), "position": int(p) + 1,
                                    "region": "prompt" if p + 1 < L - T else "scoring"},
                     "max_abs_candidate_sum_change": max(abs(a - b) for a, b in zip(s_var, s_base)),
                     "winner_changed": idxs[w_var] != idxs[w_base],
                     "base_winner_rank_in_variant": 1 + sum(v > s_var[w_base] for v in s_var)}
    return out


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    import torch, transformers, vllm
    from vllm import LLM, SamplingParams
    sys.modules.setdefault("termcolor", types.ModuleType("termcolor"))  # only used by the authors' verbose rendering
    sys.modules["termcolor"].colored = lambda s, *a, **k: s
    sys.path.append(str(root / "repos/greedy-token-pruner/code"))  # appended, so it cannot shadow other modules
    import prune_with_greedy as authors
    print(f"vllm {vllm.__version__} torch {torch.__version__} transformers {transformers.__version__}", flush=True)

    model = str(root / "models/Qwen2.5-7B-Instruct")
    tok, marker = authors.build_tokenizer_with_markers(model)
    cases = load_cases(root, N_CASES)
    built = [build(tok, marker, c) for c in cases]
    llm = LLM(model=model, tensor_parallel_size=1, gpu_memory_utilization=0.85, dtype="bfloat16",
              max_model_len=max(len(ids) for ids, _ in built) + 1)  # the authors' settings
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)

    def score(seqs):  # the authors' get_logprobs_vllm, log-probs only
        outs = llm.generate([{"prompt_token_ids": s} for s in seqs], sampling_params=[sp] * len(seqs), use_tqdm=False)
        res = []
        for s, o in zip(seqs, outs):
            pl = o.prompt_logprobs
            assert len(pl) == len(s)
            res.append([0.0] + [pl[i][s[i]].logprob for i in range(1, len(s))])
        return res

    results = {"vllm": vllm.__version__, "keep_ratio": KEEP_RATIO, "cases": []}
    for ci, (case, (ids, (pre, reason, post))) in enumerate(zip(cases, built)):
        n = len(reason)
        aligned = n == len(case["token_texts"]) and tok.decode(reason) == case["reasoning"]
        n_del = n - int(n * KEEP_RATIO)
        t = time.time()
        path, steps = greedy(score, pre, reason, post, n_del)
        dt = time.time() - t
        ncand = sum(len(s["cands"]) for s in steps)
        ntok = sum(len(s["cands"]) * (len(pre) + n - k - 1 + len(post)) for k, s in enumerate(steps))
        pub = case["published_order"][:n_del] if aligned else []
        agree_prefix = next((k for k, (a, b) in enumerate(zip(path, pub)) if a != b), len(pub))
        rec = {"qid": case["qid"], "n_reason": n, "n_pre": len(pre), "n_post": len(post), "n_del": n_del,
               "aligned_with_demo": aligned, "pre": pre, "reason": reason, "post": post, "path": path,
               "published_order": case["published_order"], "steps": steps, "seconds": dt,
               "published_prefix_agreement": agree_prefix if aligned else None,
               "published_set_overlap": len(set(path) & set(pub)) / n_del if aligned else None}
        line = (f"case {ci} qid {case['qid']}: {n} reasoning tokens, pre {len(pre)}, post {len(post)}, {n_del} deletions, "
                f"{ncand} candidates ({ntok} tokens) in {dt:.0f}s = {ntok / dt:.0f} tok/s; aligned with demo: {aligned}")
        if aligned:
            line += f"; published order: first {agree_prefix} deletions identical, 70%-set overlap {rec['published_set_overlap']:.2f}"
        print(line, flush=True)
        if ci < N_FIDELITY:
            item = authors.get_greedy_pruned_question_reason_answer(
                tok, marker, llm, {"chat_template_token_ids": ids}, best_cand_criteria="reason-answer",
                target_keep_ratio=KEEP_RATIO, start_del_step=0, verbose=False, args=types.SimpleNamespace(verbose=False))
            theirs = item["greedy_prunings"]["del_pos_rank"]
            first_diff = next((k for k, (a, b) in enumerate(zip(path, theirs)) if a != b), None)
            rec["fidelity_identical"] = theirs == path
            print(f"  fidelity: authors' function gives the {'same' if theirs == path else 'DIFFERENT'} deletion order"
                  + ("" if first_diff is None else f" (first difference at step {first_diff})"), flush=True)
        rec["batch_checks"] = []
        for step in sorted({0, n_del // 2}):
            bc = batch_check(score, pre, reason, post, path, step, steps[step]["sum"])
            rec["batch_checks"].append(bc)
            for name in ("reversed", "one at a time"):
                v = bc[name]
                print(f"  step {step} {name:13s}: max token diff prompt {v['max_token_diff_prompt']:.3f}, scoring region "
                      f"{v['max_token_diff_scoring']:.3f} (mean {v['mean_token_diff_scoring']:.4f}); largest in "
                      f"{v['largest_at']['region']}; candidate sums move up to {v['max_abs_candidate_sum_change']:.3f}; "
                      f"winner changed: {v['winner_changed']} (rank {v['base_winner_rank_in_variant']}); "
                      f"repeat vs stored {bc['repeat_vs_stored_max_abs']:.3g}", flush=True)
        results["cases"].append(rec)
        out.write_text(json.dumps(results))  # after every case, so a time-out keeps what is done

    fid = [c.get("fidelity_identical") for c in results["cases"][:N_FIDELITY]]
    assert all(fid), f"authors' function disagrees with this implementation: {fid}"
    print("PARITY VLLM DONE")


if __name__ == "__main__":  # vLLM may start its engine with spawn, which re-imports this file
    main()
