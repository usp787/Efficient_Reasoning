"""Question-only evaluation of the Mistral student on the 500 dev questions (plan step 6), and the paired comparison
of evaluated models. See stage_a.slurm.

generate  vLLM 0.19.1 in bf16 with greedy decoding: temperature 0, top-p 1.0, one answer per question, at most 1,536
          new tokens and max_model_len 1,536 + 2,048, as in the authors' sampler. The prompt is the Appendix B.2
          instruction and the question in the Mistral chat template, with the instruction folded into the user turn
          exactly as in training (chat_format.py). It goes to vLLM as token IDs, so no second BOS is added. vLLM is
          told to use the Hugging Face tokenizer, config and safetensors. The base model folder also holds Mistral's
          own format files (params.json, tokenizer.model.v3), which vLLM's "auto" setting would choose instead.
          Each output is graded with the authors' parse_response and match_responses (sample_teacher.py).
          Unparsed and truncated outputs count as wrong. Each output also records its finish reason, its length in
          tokens and whether some 16-token sequence occurs 3 or more times (a repetition flag). A lenient check
          (the last number in the output equals the gold answer) audits formatting failures. One model per
          process; an existing output is skipped.
compare   An accuracy table for every model evaluated in a folder, and paired bootstrap intervals (10,000 resamples
          of dev questions, fixed seed) for the requested pairs. With --gate, prints GATE PASS if every gate pair's
          95% interval lies above zero, and GATE FAIL otherwise. That is a report, not an exit code.

usage: python -I eval_student.py generate <root> <model dir> <out .jsonl>
       python -I eval_student.py compare <eval dir> <out .json> --pairs a:b [a:b ...] [--gate a:b ...]
"""
import argparse
import json
import os
import platform
import random
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
from chat_format import GSM8K_SYSTEM, build_messages, reference_prompt
from teacher_sample import qhash

DEV = "data/raw/greedy-token-pruner__gsm8k/data/dev-00000-of-00001.parquet"
N_DEV = 500
AUTHORS = "repos/greedy-token-pruner/code"
DATASET = "iamjanvijay/gsm8k"  # the name the authors' parse_response expects for GSM8K
CONFIG = dict(temperature=0.0, top_p=1.0, n=1, max_tokens=1536, sampling_seed=0, llm_seed=0, dtype="bfloat16",
              gpu_memory_utilization=0.80, max_model_len=1536 + 2048, tokenizer_mode="hf", config_format="hf",
              load_format="safetensors", prompt="Appendix B.2 instruction folded into the Mistral user turn")
REPEAT_N, REPEAT_K = 16, 3
BOOT, BOOT_SEED = 10000, 20261220
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def load_dev(root):
    import pyarrow.parquet as pq
    rows = pq.read_table(root / DEV).to_pylist()
    if len(rows) != N_DEV:
        raise ValueError(f"{len(rows)} dev rows, expected {N_DEV}")
    return [dict(idx=i, qhash=qhash(r["question"]), question=r["question"],
                 gold=r["answer"].split("####")[1].strip())  # as the authors' get_user_prompt_and_answer
            for i, r in enumerate(rows)]


def prompt_ids(tok, question):
    """Token IDs of the inference prompt; the same text and IDs that training masks as the prompt."""
    text = tok.apply_chat_template(build_messages("mistral", GSM8K_SYSTEM, question), tokenize=False,
                                   add_generation_prompt=True)
    if text != reference_prompt(tok, GSM8K_SYSTEM, question):
        raise ValueError("prompt differs from the template's own system + user prompt")
    ids = tok.encode(text, add_special_tokens=False)
    if ids[0] != tok.bos_token_id or ids.count(tok.bos_token_id) != 1:
        raise ValueError("expected exactly one BOS, at the start")
    return ids


def last_number(text):
    m = NUM.findall(text)
    return m[-1].replace(",", "") if m else None


def lenient_correct(text, gold):
    x = last_number(text)
    try:
        return x is not None and abs(float(x) - float(gold.replace(",", ""))) < 1e-6
    except ValueError:
        return False


def repeated(ids, n=REPEAT_N, k=REPEAT_K):
    counts = Counter(tuple(ids[i:i + n]) for i in range(len(ids) - n + 1))
    return bool(counts) and max(counts.values()) >= k


def decode_mismatch(decoded, text):
    """True if the tokenizer's decoding of the output IDs differs from vLLM's text. Mistral's tokenizer drops the
    space that the first output token's word-start marker stands for, while vLLM keeps it, so that one leading
    space is allowed. (Before 18 December 2026 the space was not allowed and every output was flagged.)"""
    return decoded != text and " " + decoded != text


def grade(text, finish, gold, parse_response, match_responses):
    """The authors' parse and match; a truncated output is wrong even when its answer matches."""
    answer, _, _, ok = parse_response(DATASET, text)
    matched, error = False, None
    if ok:
        try:
            matched = bool(match_responses(DATASET, answer, gold))
        except Exception as e:  # counted as wrong and reported
            error = f"{type(e).__name__}: {e}"
    truncated = finish == "length"
    return dict(parsed=bool(ok), answer=answer if ok else None, matched=matched, truncated=truncated,
                correct=matched and not truncated, lenient=lenient_correct(text, gold), error=error)


def summarize(rows):
    n = len(rows)
    toks = [r["n_tokens"] for r in rows]
    count = lambda key: sum(bool(r[key]) for r in rows)
    return dict(n=n, correct=count("correct"), accuracy=count("correct") / n, parsed=count("parsed"),
                parse_rate=count("parsed") / n, truncated=count("truncated"),
                matched_but_truncated=sum(r["matched"] and r["truncated"] for r in rows),
                repeated=count("repeated"), lenient_correct=count("lenient"),
                lenient_not_strict=sum(r["lenient"] and not r["correct"] for r in rows),
                strict_not_lenient=sum(r["correct"] and not r["lenient"] for r in rows),
                grader_errors=sum(r["error"] is not None for r in rows),
                decode_mismatches=count("decode_mismatch"),
                output_tokens=dict(mean=sum(toks) / n, median=statistics.median(toks), max=max(toks)))


def write_atomic(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def load_grader(root):
    sys.path.append(str(root / AUTHORS))  # appended, so it cannot shadow other modules
    from sample_teacher import match_responses, parse_response
    return parse_response, match_responses


def generate(root, model_dir, out):
    summary_path = out.with_name(out.name.removesuffix(".jsonl") + ".summary.json")
    if out.exists() and summary_path.exists():
        print(f"SKIP {out} exists", flush=True)
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    parse_response, match_responses = load_grader(root)
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    dev = load_dev(root)
    tok = AutoTokenizer.from_pretrained(model_dir)
    prompts = [prompt_ids(tok, r["question"]) for r in dev]
    t = time.time()
    llm = LLM(model=str(model_dir), tokenizer=str(model_dir), tokenizer_mode=CONFIG["tokenizer_mode"],
              config_format=CONFIG["config_format"], load_format=CONFIG["load_format"], dtype=CONFIG["dtype"],
              gpu_memory_utilization=CONFIG["gpu_memory_utilization"], max_model_len=CONFIG["max_model_len"],
              seed=CONFIG["llm_seed"])
    load_s = time.time() - t
    sp = SamplingParams(n=CONFIG["n"], temperature=CONFIG["temperature"], top_p=CONFIG["top_p"],
                        max_tokens=CONFIG["max_tokens"], seed=CONFIG["sampling_seed"])
    t = time.time()
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)
    gen_s = time.time() - t
    if len(outs) != len(dev):
        raise ValueError("incomplete generation")
    rows = []
    for r, p, o in zip(dev, prompts, outs):
        if list(o.prompt_token_ids) != p:
            raise ValueError(f"dev {r['idx']}: vLLM changed the prompt token IDs")
        c = o.outputs[0]
        ids = list(c.token_ids)
        g = grade(c.text, c.finish_reason, r["gold"], parse_response, match_responses)
        rows.append(dict(idx=r["idx"], qhash=r["qhash"], gold=r["gold"], text=c.text, n_tokens=len(ids),
                         finish=c.finish_reason, repeated=repeated(ids),
                         decode_mismatch=decode_mismatch(tok.decode(ids, skip_special_tokens=True), c.text), **g))
    summary = dict(model=str(model_dir), label=out.name.removesuffix(".jsonl"), **summarize(rows), config=CONFIG,
                   load_seconds=load_s, generate_seconds=gen_s,
                   output_tok_per_s=sum(r["n_tokens"] for r in rows) / gen_s,
                   versions=dict(python=platform.python_version(), vllm=vllm.__version__,
                                 transformers=transformers.__version__),
                   node=platform.node(), job=os.environ.get("SLURM_JOB_ID"))
    write_atomic(out, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    write_atomic(summary_path, json.dumps(summary, indent=1) + "\n")
    print("EVAL", json.dumps({k: v for k, v in summary.items() if k != "config"}), flush=True)
    return 0


def bootstrap(a, b, label, boot=BOOT):
    """Paired difference in accuracy (a - b) over the same questions, with a percentile 95% interval."""
    if a.keys() != b.keys():
        raise ValueError(f"{label}: the two evaluations cover different questions")
    d = [int(a[i]) - int(b[i]) for i in sorted(a)]
    n = len(d)
    rng = random.Random(f"{BOOT_SEED}:{label}")
    stats = sorted(sum(rng.choices(d, k=n)) / n for _ in range(boot))
    return dict(diff=sum(d) / n, lo=stats[int(0.025 * boot)], hi=stats[int(0.975 * boot) - 1],
                a_only=d.count(1), b_only=d.count(-1), n=n, resamples=boot, seed=BOOT_SEED)


def compare(eval_dir, out, pairs, gate):
    summaries = {p.name.removesuffix(".summary.json"): json.loads(p.read_text())
                 for p in sorted(eval_dir.glob("*.summary.json"))}
    correct = {}
    for label in summaries:
        rows = [json.loads(line) for line in (eval_dir / f"{label}.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
        correct[label] = {r["idx"]: r["correct"] for r in rows}
    print(f"{'model':>16} {'acc':>6} {'parsed':>6} {'trunc':>5} {'rep':>4} {'lenient':>7} {'len>str':>7} "
          f"{'tokens':>6}")
    for label, s in summaries.items():
        print(f"{label:>16} {100 * s['accuracy']:6.1f} {100 * s['parse_rate']:6.1f} {s['truncated']:5d} "
              f"{s['repeated']:4d} {100 * s['lenient_correct'] / s['n']:7.1f} {s['lenient_not_strict']:7d} "
              f"{s['output_tokens']['mean']:6.0f}")
    results = {}
    for pair in list(pairs) + [g for g in gate if g not in pairs]:
        a, b = pair.split(":")
        if a not in correct or b not in correct:
            raise SystemExit(f"{pair}: missing evaluation")
        results[pair] = r = bootstrap(correct[a], correct[b], pair)
        print(f"PAIR {a} - {b}: {100 * r['diff']:+.1f} pp, 95% CI [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]; "
              f"right only in {a}: {r['a_only']}, only in {b}: {r['b_only']}", flush=True)
    verdict = None
    if gate:
        verdict = "PASS" if all(results[g]["lo"] > 0 for g in gate) else "FAIL"
        print(f"GATE {verdict}: requires the 95% interval above zero for {', '.join(gate)}", flush=True)
    write_atomic(out, json.dumps(dict(summaries=summaries, pairs=results, gate=gate, verdict=verdict), indent=1)
                 + "\n")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("root", type=Path)
    g.add_argument("model_dir", type=Path)
    g.add_argument("out", type=Path)
    c = sub.add_parser("compare")
    c.add_argument("eval_dir", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--pairs", nargs="+", required=True)
    c.add_argument("--gate", nargs="*", default=[])
    args = ap.parse_args(argv)
    if args.cmd == "generate":
        return generate(args.root, args.model_dir, args.out)
    return compare(args.eval_dir, args.out, args.pairs, args.gate)


if __name__ == "__main__":  # vLLM may start its engine with spawn, which re-imports this file
    sys.exit(main())
