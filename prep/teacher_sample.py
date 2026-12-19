"""Teacher sampling on the frozen train split (plan step 2). See teacher_sample.slurm.

generate  Qwen2.5-7B-Instruct with the Appendix B.2 prompt in its native chat template: 10 samples per train
          question at temperature 0.7 and top-p 1.0, at most 1,536 new tokens, with the authors' engine settings
          (bf16, max_model_len 1,536 + 2,048, gpu_memory_utilization 0.80). Questions run in fixed chunks. Each
          finished chunk is written atomically with every raw sample, its finish reason and the authors' parse
          and correctness flags (code/sample_teacher.py), so a later job resumes at the first missing chunk.
select    One sample per question, uniformly at random among the correct ones, seeded by question hash.
          Questions without a correct sample are dropped. Then the authors' filters from prune_with_greedy.py,
          each counted: reasoning of at least 100 characters, and 99th-percentile caps on reasoning, answer and
          question tokens. Then a 256-example pilot subset stratified by reasoning length.

Deviation from the authors' sampler, as the plan requires: it keeps every raw sample, picks uniformly among the
correct ones rather than the first, and never writes an incorrect fallback.

usage: python -I teacher_sample.py generate|select <root> <run dir>
"""
import hashlib
import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_format import GSM8K_SYSTEM, build_messages

MODEL = "models/Qwen2.5-7B-Instruct"
TRAIN = "data/raw/greedy-token-pruner__gsm8k/data/train-00000-of-00001.parquet"
AUTHORS = "repos/greedy-token-pruner/code"
DATASET = "iamjanvijay/gsm8k"  # the name the authors' parse_response expects for GSM8K
N_TRAIN, CHUNK, SELECT_SEED = 6973, 1000, 20261216
MIN_REASON_CHARS, PERCENTILE = 100, 99
PILOT, PILOT_BINS = 256, 8
REPORTED = 6650
CONFIG = dict(model=MODEL, data=TRAIN, system=GSM8K_SYSTEM, n=10, temperature=0.7, top_p=1.0, max_tokens=1536,
              llm_seed=0, dtype="bfloat16", gpu_memory_utilization=0.80, max_model_len=1536 + 2048, chunk=CHUNK)


def norm(q):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", q)).strip()


def qhash(q):
    """Same normalization as check_data.py."""
    return hashlib.sha256(norm(q).encode()).hexdigest()[:16]


def write_atomic(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def load_train(root):
    import pyarrow.parquet as pq
    rows = pq.read_table(root / TRAIN).to_pylist()
    if len(rows) != N_TRAIN:
        raise ValueError(f"{len(rows)} train rows, expected {N_TRAIN}")
    out = [dict(idx=i, qhash=qhash(r["question"]), question=r["question"],
                gold=r["answer"].split("####")[1].strip())  # as the authors' get_user_prompt_and_answer
           for i, r in enumerate(rows)]
    if len({r["qhash"] for r in out}) != len(out):
        raise ValueError("question hash collision")
    return out


def grade(texts, gold, parse_response, match_responses):
    """The authors' parse and match for each sample. Identical answer strings are matched once per question."""
    cache, out = {}, []
    for text in texts:
        answer, reason, answer_text, ok = parse_response(DATASET, text)
        row = dict(parsed=bool(ok), answer=answer, reason_end=None, correct=False, error=None)
        if ok:
            if not text.startswith(reason) or text[len(reason):] != answer_text:
                raise ValueError("parsed reasoning and answer do not partition the response")
            row["reason_end"] = len(reason)
            if answer not in cache:
                try:
                    cache[answer] = (bool(match_responses(DATASET, answer, gold)), None)
                except Exception as e:  # counted; the authors' code would have stopped here
                    cache[answer] = (False, f"{type(e).__name__}: {e}")
            row["correct"], row["error"] = cache[answer]
        out.append(row)
    return out


def chunk_path(run, k):
    return run / "raw" / f"chunk_{k:03d}.jsonl"


def check_config(run):
    f = run / "config.json"
    if f.exists():
        if json.loads(f.read_text()) != CONFIG:
            raise SystemExit(f"{f} differs from this script's settings; use a new run directory")
    else:
        write_atomic(f, json.dumps(CONFIG, indent=1) + "\n")


def generate(root, run):
    (run / "raw").mkdir(parents=True, exist_ok=True)
    check_config(run)
    rows = load_train(root)
    chunks = [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)]
    todo = [k for k in range(len(chunks)) if not chunk_path(run, k).exists()]
    print(f"{len(chunks)} chunks, {len(chunks) - len(todo)} already done", flush=True)
    if not todo:
        return
    sys.path.append(str(root / AUTHORS))  # appended, so it cannot shadow other modules
    from sample_teacher import match_responses, parse_response
    import vllm
    from vllm import LLM, SamplingParams
    print("VERSIONS vllm", vllm.__version__, flush=True)
    t = time.time()
    llm = LLM(model=str(root / MODEL), dtype=CONFIG["dtype"], gpu_memory_utilization=CONFIG["gpu_memory_utilization"],
              max_model_len=CONFIG["max_model_len"], seed=CONFIG["llm_seed"])
    print(f"LLM ready in {time.time() - t:.0f}s", flush=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(n=CONFIG["n"], temperature=CONFIG["temperature"], top_p=CONFIG["top_p"],
                        max_tokens=CONFIG["max_tokens"])
    for k in todo:
        chunk = chunks[k]
        prompts = [tok.apply_chat_template(build_messages("qwen", GSM8K_SYSTEM, r["question"]), tokenize=False,
                                           add_generation_prompt=True) for r in chunk]
        t = time.time()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        gen_s = time.time() - t
        if len(outs) != len(chunk):
            raise ValueError("incomplete generation")
        t = time.time()
        lines, stats = [], dict(samples=0, tokens=0, parsed=0, correct=0, truncated=0, errors=0, any_correct=0)
        for r, o in zip(chunk, outs):
            comps = sorted(o.outputs, key=lambda c: c.index)
            if len(comps) != CONFIG["n"]:
                raise ValueError(f"{len(comps)} samples for question {r['idx']}")
            graded = grade([c.text for c in comps], r["gold"], parse_response, match_responses)
            samples = [dict(text=c.text, n_tokens=len(c.token_ids), finish=c.finish_reason, **g)
                       for c, g in zip(comps, graded)]
            lines.append(json.dumps(dict(r, prompt_tokens=len(o.prompt_token_ids), samples=samples)))
            stats["samples"] += len(samples)
            stats["tokens"] += sum(s["n_tokens"] for s in samples)
            stats["parsed"] += sum(s["parsed"] for s in samples)
            stats["correct"] += sum(s["correct"] for s in samples)
            stats["truncated"] += sum(s["finish"] == "length" for s in samples)
            stats["errors"] += sum(s["error"] is not None for s in samples)
            stats["any_correct"] += any(s["correct"] for s in samples)
        write_atomic(chunk_path(run, k), "\n".join(lines) + "\n")
        stats.update(chunk=k, questions=len(chunk), generate_s=gen_s, grade_s=time.time() - t,
                     output_tok_per_s=stats["tokens"] / gen_s, finished_unix=time.time())
        with open(run / "generate_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(stats) + "\n")
        print("CHUNK", stats, flush=True)


def choose(q):
    """Index of one correct sample, uniform and fixed by the question hash; None if no sample is correct."""
    good = [i for i, s in enumerate(q["samples"]) if s["correct"]]
    return good[random.Random(f"{SELECT_SEED}:{q['qhash']}").randrange(len(good))] if good else None


def percentile(values, p):
    """numpy.percentile's default (linear) rule, which the authors' filter uses."""
    v = sorted(values)
    x = (len(v) - 1) * p / 100
    lo = int(x)
    return float(v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (x - lo))


def pilot_subset(pool, size=PILOT, bins=PILOT_BINS):
    """Equal-count bins over reasoning length, the same number drawn from each with fixed seeds."""
    if size % bins or len(pool) < size:
        raise ValueError("pilot size must divide into bins and fit in the pool")
    ordered = sorted(pool, key=lambda x: (x["reason_tokens"], x["idx"]))
    edges = [round(b * len(ordered) / bins) for b in range(bins + 1)]
    picked = []
    for b in range(bins):
        members = ordered[edges[b]:edges[b + 1]]
        picked += random.Random(SELECT_SEED + b).sample(members, size // bins)
    return sorted(x["idx"] for x in picked)


def select_pool(questions, count_tokens):
    """Selection and the authors' filters. Returns (pool, counts, caps)."""
    counts = dict(questions=len(questions), samples=sum(len(q["samples"]) for q in questions))
    for key in ("parsed", "correct"):
        counts[key] = sum(s[key] for q in questions for s in q["samples"])
    counts["truncated"] = sum(s["finish"] == "length" for q in questions for s in q["samples"])
    counts["grader_errors"] = sum(s["error"] is not None for q in questions for s in q["samples"])
    chosen = []
    for q in questions:
        i = choose(q)
        if i is None:
            continue
        s = q["samples"][i]
        chosen.append(dict(idx=q["idx"], qhash=q["qhash"], question=q["question"], gold=q["gold"], sample=i,
                           n_correct=sum(x["correct"] for x in q["samples"]), response=s["text"],
                           response_reason=s["text"][:s["reason_end"]], response_answer=s["text"][s["reason_end"]:],
                           parsed_answer=s["answer"], response_tokens=s["n_tokens"]))
    counts["with_correct_sample"] = len(chosen)
    kept = [x for x in chosen if len(x["response_reason"]) >= MIN_REASON_CHARS]
    counts[f"reasoning_at_least_{MIN_REASON_CHARS}_chars"] = len(kept)
    for x in kept:
        x["reason_tokens"] = count_tokens(x["response_reason"])
        x["answer_tokens"] = count_tokens(x["response_answer"])
        x["question_tokens"] = count_tokens(x["question"])
    fields = ("reason_tokens", "answer_tokens", "question_tokens")
    caps = {k: percentile([x[k] for x in kept], PERCENTILE) for k in fields}
    pool = [x for x in kept if all(x[k] <= caps[k] for k in fields)]
    counts[f"within_{PERCENTILE}th_percentile_caps"] = len(pool)
    return pool, counts, caps


def select(root, run):
    check_config(run)
    n_chunks = -(-N_TRAIN // CHUNK)
    missing = [k for k in range(n_chunks) if not chunk_path(run, k).exists()]
    if missing:
        raise SystemExit(f"chunks {missing} missing; run generate first")
    questions = []
    for k in range(n_chunks):
        with open(chunk_path(run, k), encoding="utf-8") as f:
            questions.extend(json.loads(line) for line in f if line.strip())
    if sorted(q["idx"] for q in questions) != list(range(N_TRAIN)):
        raise ValueError("chunks do not cover the train split exactly once")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(root / MODEL, local_files_only=True)
    tok.add_special_tokens({"additional_special_tokens": ["<reason>", "</reason>"]})  # the pruner's tokenizer
    pool, counts, caps = select_pool(questions, lambda text: len(tok.encode(text, add_special_tokens=False)))
    pilot = pilot_subset(pool)
    write_atomic(run / "pool.jsonl", "".join(json.dumps(x) + "\n" for x in pool))
    lengths = sorted(x["reason_tokens"] for x in pool)
    summary = dict(counts=counts, caps=caps, reported_accepted=REPORTED, select_seed=SELECT_SEED,
                   reason_tokens=dict(mean=sum(lengths) / len(lengths),
                                      **{f"p{p}": percentile(lengths, p) for p in (10, 25, 50, 75, 90, 99, 100)}),
                   pilot=dict(size=len(pilot), bins=PILOT_BINS, idx=pilot))
    write_atomic(run / "select_summary.json", json.dumps(summary, indent=1) + "\n")
    print("COUNTS", counts, flush=True)
    print("CAPS", caps, flush=True)
    print(f"POOL {len(pool)} accepted (paper reports {REPORTED}); reasoning tokens {summary['reason_tokens']}", flush=True)


if __name__ == "__main__":  # vLLM may start its engine with spawn, which re-imports this file
    phase, root, run = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    dict(generate=generate, select=select)[phase](root, run)
