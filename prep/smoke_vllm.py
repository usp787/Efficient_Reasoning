"""GPU smoke test, inference side: vllm-extras venv (vLLM 0.19.1 container), one GPU, `apptainer exec --nv`.

1. Loads the pinned Qwen2.5-7B-Instruct teacher with the authors' settings (bf16, max_model_len = 1536 + 2048) and
   answers 8 GSM8K *train* questions with the paper's prompt: greedily, and n=10 at temperature 0.7 / top-p 1.0
   (plan step 2). Grades with the authors' own parser and matcher. Reports throughput, parse rate, truncation, accuracy.
2. Scores up to 4 greedy prompt+response sequences with prompt_logprobs=1, as the authors' pruner does: as one batch,
   the same batch again (prefix cache now warm), and one sequence at a time. Writes the token IDs and per-token
   log-probabilities to <out.json> for smoke_parity.py.

usage: python -I smoke_vllm.py <root> <out.json>
"""
import json, math, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir; chat_format.py lives here
from chat_format import GSM8K_SYSTEM, build_messages
import pyarrow.parquet as pq

N_Q, N_SCORE, MAX_TOKENS = 8, 4, 1536
DATASET = "iamjanvijay/gsm8k"  # the name the authors' parse_response expects for GSM8K


def prompt_logprobs(llm, SamplingParams, seqs):
    """Per-token log P(token | prefix) for each sequence; position 0 has none."""
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
    outs = llm.generate([{"prompt_token_ids": s} for s in seqs], sp, use_tqdm=False)
    res = []
    for s, o in zip(seqs, outs):
        pl = o.prompt_logprobs
        assert len(pl) == len(s) and pl[0] is None, (len(pl), len(s))
        res.append([None] + [pl[i][s[i]].logprob for i in range(1, len(s))])
    return res


def max_diff(a, b, starts=None):
    """Largest per-token difference; with starts, only from each sequence's start index (its response)."""
    starts = starts or [1] * len(a)
    return max(abs(x - y) for u, v, s in zip(a, b, starts) for x, y in zip(u[s:], v[s:]))


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path.append(str(root / "repos/greedy-token-pruner/code"))  # appended, so it cannot shadow other modules
    from sample_teacher import match_responses, parse_response  # authors' grader: json_repair + math_verify
    import torch, transformers, vllm
    from vllm import LLM, SamplingParams
    print(f"vllm {vllm.__version__} torch {torch.__version__} cuda {torch.version.cuda} transformers {transformers.__version__}", flush=True)

    rows = pq.read_table(root / "data/raw/greedy-token-pruner__gsm8k/data/train-00000-of-00001.parquet").to_pylist()[:N_Q]
    golds = [r["answer"].split("####")[1].strip() for r in rows]  # as the authors' get_user_prompt_and_answer
    t = time.time()
    llm = LLM(model=str(root / "models/Qwen2.5-7B-Instruct"), dtype="bfloat16", gpu_memory_utilization=0.80,
              max_model_len=MAX_TOKENS + 2048, seed=0)
    print(f"LLM ready in {time.time() - t:.0f}s (load + compile + CUDA graphs)", flush=True)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(build_messages("qwen", GSM8K_SYSTEM, r["question"]), tokenize=False,
                                       add_generation_prompt=True) for r in rows]

    def run(label, sp):
        print(f"{label}: {sp}", flush=True)
        t = time.time()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        dt = time.time() - t
        comps = [c for o in outs for c in o.outputs]
        ntok = sum(len(c.token_ids) for c in comps)
        parsed = correct = trunc = 0
        per_q = []
        for o, g in zip(outs, golds):
            k = 0
            for c in o.outputs:
                ans, _, _, ok = parse_response(DATASET, c.text)
                good = bool(ok and match_responses(DATASET, ans, g))
                parsed += ok; correct += good; k += good; trunc += c.finish_reason == "length"
            per_q.append(k)
        print(f"{label}: {len(comps)} completions, {ntok} output tokens in {dt:.1f}s ({ntok / dt:.0f} tok/s); "
              f"parsed {parsed}, correct {correct}, truncated {trunc}; correct per question {per_q}", flush=True)
        return outs

    greedy = run("greedy", SamplingParams(n=1, temperature=0.0, max_tokens=MAX_TOKENS))
    run("sampled", SamplingParams(n=10, temperature=0.7, top_p=1.0, max_tokens=MAX_TOKENS, seed=0))

    # Sequences as the pruner scores them: the chat template applied to system, user and the finished response.
    seqs, meta = [], []
    for i, o in enumerate(greedy):
        c = o.outputs[0]
        if c.finish_reason != "stop" or len(seqs) == N_SCORE:
            continue
        msgs = build_messages("qwen", GSM8K_SYSTEM, rows[i]["question"], c.text)
        seqs.append(tok.encode(tok.apply_chat_template(msgs, tokenize=False), add_special_tokens=False))
        meta.append({"question_index": i, "prompt_len": len(tok.encode(prompts[i], add_special_tokens=False))})
    t = time.time()
    batch = prompt_logprobs(llm, SamplingParams, seqs)
    t_batch = time.time() - t
    again = prompt_logprobs(llm, SamplingParams, seqs)
    single = [prompt_logprobs(llm, SamplingParams, [s])[0] for s in seqs]
    finite = all(math.isfinite(x) for r in batch for x in r[1:])
    print(f"prompt_logprobs: {len(seqs)} sequences, {sum(map(len, seqs))} tokens in {t_batch:.2f}s; all finite: {finite}")
    resp = [m["prompt_len"] for m in meta]
    print(f"max |diff| batch vs repeat with warm prefix cache: {max_diff(batch, again):.3g}; batch vs one at a time: "
          f"{max_diff(batch, single):.3g} (response tokens only: {max_diff(batch, single, resp):.3g})", flush=True)
    out.write_text(json.dumps({"model": "Qwen2.5-7B-Instruct", "vllm": vllm.__version__, "meta": meta,
                               "seqs": seqs, "vllm_logprobs": batch}))
    assert seqs and finite, "no scorable sequences or non-finite log-probabilities"
    print("VLLM SMOKE OK")


if __name__ == "__main__":  # vLLM may start its engine with spawn, which re-imports this file
    main()
