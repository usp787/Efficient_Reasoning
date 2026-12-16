"""Matched, single-step JOINT benchmark. See bench_prune.slurm for invocation.

Each phase replays the same states. A winner never determines the next input.
All variants score every deletion. Timing includes candidate construction, model
execution and reduction to CPU scores, but excludes startup, warmup and file I/O.
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODEL = "models/Qwen2.5-7B-Instruct"
TAU = 0.5
STEPS = (0, 2, 10, 3, 10, 20, 20, 0)  # four clear and four close FP32 choices
REPEATS = 2
PHASES = {
    "v16": ["base", "no_decode", "observed", "flat", "packed"],
    "v32": ["flat32"],
    "v64": ["flat64"],
    "torch": ["dense", "shared"],
}
# Each edge is a separate comparison. Dense vs base is a whole-backend change.
PARENT = {"base": None, "no_decode": "base", "observed": "no_decode", "flat": "observed",
          "packed": "flat", "flat32": "flat", "flat64": "flat32",
          "dense": "base", "shared": "dense"}


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def snapshot(case, step):
    deleted = set(case["path"][:step])
    keep = [i for i in range(len(case["reason"])) if i not in deleted]
    if len(deleted) != step or ("steps" in case and keep != case["steps"][step]["cands"]):
        raise ValueError("saved pruning path does not match candidate indices")
    return dict(key=f"q{case['qid']}-s{step}", pre=case["pre"], post=case["post"],
                reason=[case["reason"][i] for i in keep], indices=keep)


def freeze(root, out):
    from prune_parity_vllm import build, load_cases
    from transformers import AutoTokenizer
    prior = root / "parity/12648679"
    cases = read(prior / "parity_vllm.json")["cases"]
    fp32 = read(prior / "parity_hf.json")
    if fp32["tau"] != TAU or len(cases) != len(STEPS):
        raise ValueError("unexpected parity run")
    refs = {(row["case"], row["step"]): row for row in fp32["rows"]}
    states = []
    for i, step in enumerate(STEPS):
        s = snapshot(cases[i], step)
        ref = refs[i, step]
        if ref["qid"] != cases[i]["qid"] or ref["n_cands"] != len(s["indices"]):
            raise ValueError("FP32 reference is for a different example")
        s.update(winner=ref["fp32_winner"], margin=ref["margin_fp32"])
        states.append(s)

    # Same marker split as the pinned authors' tokenizer. Only train, no U+FFFD.
    tok = AutoTokenizer.from_pretrained(root / MODEL, local_files_only=True)
    markers = ["<reason>", "</reason>"]
    tok.add_special_tokens({"additional_special_tokens": markers})
    marker = {k: tok.convert_tokens_to_ids(k) for k in markers}
    pool = load_cases(root, 100)
    for length in (250, 400):
        case = min(pool, key=lambda c: abs(len(c["token_texts"]) - length))
        _, (pre, reason, post) = build(tok, marker, case)
        if not pre or not post or tok.decode(reason) != case["reasoning"]:
            raise ValueError("invalid demo token boundaries")
        states.append(snapshot(dict(qid=case["qid"], pre=pre, reason=reason, post=post, path=[]), 0))
    if len({s["key"] for s in states}) != len(states):
        raise ValueError("duplicate benchmark cases")
    if fingerprint(states) != "9924f529638e926b80524060b78299ae195e9ea24086ad201a4e25acb15a0c19":
        raise ValueError("states differ from the verified CPU replay of parity job 12648679 and the two demos")
    save(out / "states.json", states)
    print("FROZEN", fingerprint(states), [(s["key"], len(s["reason"])) for s in states])


def candidates(s):
    r = s["reason"]
    return [s["pre"] + r[:d] + r[d + 1:] + s["post"] for d in range(len(r))]


def rank(s, scores):
    if len(scores) != len(s["indices"]) or not all(map(math.isfinite, scores)):
        raise ValueError(f"missing or nonfinite scores for {s['key']}")
    a, b = sorted(range(len(scores)), key=lambda i: (-scores[i], s["indices"][i]))[:2]
    return {"winner": s["indices"][a], "margin": scores[a] - scores[b]}


def torch_model(root, fp32):
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    return AutoModelForCausalLM.from_pretrained(
        root / MODEL, device_map="cuda", attn_implementation="sdpa",
        dtype=torch.float32 if fp32 else torch.bfloat16, local_files_only=True).eval()


def reference(root, out, states):
    import bench_torch
    model = torch_model(root, True)
    refs = {}
    for s in states:
        if "winner" in s:
            refs[s["key"]] = {k: s[k] for k in ("winner", "margin")}
        else:
            scores = bench_torch.reference(model, s, candidates(s))
            refs[s["key"]] = dict(**rank(s, scores), scores=scores)
            print("FP32", s["key"], rank(s, scores), flush=True)
        save(out / "reference.json", refs)


def vllm_totals(seq, pl, p, flat):
    if len(pl) != len(seq):
        raise ValueError("incomplete prompt logprobs")
    if flat:
        # k=0 gives one observed id per position, except the unscored first id.
        if pl.token_ids != seq[1:] or len(pl.logprobs) != len(seq) - 1:
            raise ValueError("flat logprob token alignment failed")
        return math.fsum(pl.logprobs[p - 1:])
    return math.fsum(pl[i][seq[i]].logprob for i in range(p, len(seq)))


def vllm_scorer(root, states, cap):
    from vllm import LLM, SamplingParams
    limit = max(len(s["pre"]) + len(s["reason"]) + len(s["post"]) for s in states)
    llm = LLM(model=str(root / MODEL), tensor_parallel_size=1, gpu_memory_utilization=0.85,
              dtype="bfloat16", max_model_len=limit, max_num_batched_tokens=cap)

    def run(name, group):
        flat = name.startswith("flat") or name == "packed"
        sp = SamplingParams(temperature=0.0, max_tokens=1, detokenize=name == "base",
                            prompt_logprobs=1 if name in ("base", "no_decode") else 0,
                            flat_logprobs=flat)
        seqs = [seq for s in group for seq in candidates(s)]
        outs = llm.generate([{"prompt_token_ids": seq} for seq in seqs],
                            sampling_params=[sp] * len(seqs), use_tqdm=False)
        if len(outs) != len(seqs):
            raise ValueError("incomplete vLLM output")
        result, i = [], 0
        for s in group:
            totals = []
            for _ in s["indices"]:
                if outs[i].prompt_token_ids != seqs[i]:
                    raise ValueError("vLLM returned the wrong candidate")
                totals.append(vllm_totals(seqs[i], outs[i].prompt_logprobs, len(s["pre"]), flat))
                i += 1
            result.append(totals)
        return result
    return run


def benchmark(phase, root, out, states):
    import torch
    import transformers
    import vllm
    print("VERSIONS", torch.__version__, transformers.__version__, vllm.__version__, flush=True)
    names = PHASES[phase]
    if phase == "torch":
        import bench_torch
        model = torch_model(root, False)

        def run(name, group):
            return [bench_torch.score(model, s, candidates(s), shared=name == "shared") for s in group]
    else:
        run = vllm_scorer(root, states, int(phase[1:]) * 1024)

    # Same untimed short example per configuration, then reverse order for pass 2.
    for name in names:
        rank(states[0], run(name, states[:1])[0])
    data = {"states_sha256": fingerprint(states), "measurements": []}
    for rep in range(REPEATS):
        for name in (names if rep % 2 == 0 else names[::-1]):
            groups = [states] if name == "packed" else [[s] for s in states]
            for group in groups:
                if phase == "torch":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                started = time.time()
                t = time.perf_counter()
                scores = run(name, group)
                if phase == "torch":
                    torch.cuda.synchronize()
                seconds = time.perf_counter() - t
                rows = {s["key"]: dict(**rank(s, ss), scores=ss) for s, ss in zip(group, scores, strict=True)}
                tokens = sum(len(s["reason"]) * (len(s["pre"]) + len(s["reason"]) - 1 + len(s["post"]))
                             for s in group)
                item = dict(name=name, rep=rep, started_unix=started, seconds=seconds, logical_tokens=tokens, cases=rows)
                if phase == "torch":
                    item["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                data["measurements"].append(item)
                save(out / f"{phase}.json", data)
                print(name, rep, list(rows), f"{seconds:.3f}s {tokens / seconds:.0f} logical tok/s", flush=True)


def summarize(out, states):
    refs = read(out / "reference.json")
    keys = {s["key"] for s in states}
    if set(refs) != keys:
        raise ValueError("incomplete reference")
    summary, results = {}, {}
    for phase, names in PHASES.items():
        data = read(out / f"{phase}.json")
        if data["states_sha256"] != fingerprint(states):
            raise ValueError("unmatched inputs")
        for name in names:
            seconds, runs, clear_misses, close_misses = [], [], [], []
            for rep in range(REPEATS):
                chunks = [m for m in data["measurements"] if m["name"] == name and m["rep"] == rep]
                rows = {k: v for m in chunks for k, v in m["cases"].items()}
                if set(rows) != keys or sum(len(m["cases"]) for m in chunks) != len(keys):
                    raise ValueError(f"incomplete or duplicate {name} pass {rep}")
                seconds.append(sum(m["seconds"] for m in chunks))
                runs.append(rows)
                for key, row in rows.items():
                    ref = refs[key]
                    if row["winner"] != ref["winner"]:
                        misses = clear_misses if ref["margin"] > TAU else close_misses
                        misses.append([rep, key])
            parent = PARENT[name]
            total = sum(seconds)
            results[name] = runs
            shifts = [abs(x - y) for r, base in zip(runs, results["base"], strict=True) for k in keys
                      for x, y in zip(r[k]["scores"], base[k]["scores"], strict=True)]
            summary[name] = dict(seconds=seconds, parent=parent,
                                 speedup_vs_parent=sum(summary[parent]["seconds"]) / total if parent else 1,
                                 speedup_vs_base=sum(summary["base"]["seconds"]) / total if parent else 1,
                                 max_abs_score_change_vs_base=max(shifts),
                                 clear_misses=clear_misses, close_misses=close_misses,
                                 repeat_flips=sorted(k for k in keys if runs[0][k]["winner"] != runs[1][k]["winner"]))
            print(name, summary[name], flush=True)
    save(out / "summary.json", summary)
    if any(v["clear_misses"] for v in summary.values()):
        raise SystemExit("FP32 clear-winner disagreement, inspect summary before using any affected variant")


if __name__ == "__main__":
    phase, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if phase == "freeze":
        freeze(root, out)
    else:
        states = read(out / "states.json")
        if phase == "reference":
            reference(root, out, states)
        elif phase == "summary":
            summarize(out, states)
        else:
            benchmark(phase, root, out, states)
