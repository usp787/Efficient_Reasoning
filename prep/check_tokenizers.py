"""Tokenizer / chat-template checks for plan steps 2, 4 and 5 (CPU only). Exits 1 if a check fails.
usage: python -I check_tokenizers.py <dl_data root> <tok root with Qwen2.5-7B-Instruct/ and Mistral-7B-Instruct-v0.3/>
Run once per transformers version in use (inference container 5.5.4, training env 5.20.1)."""
import json, re, statistics, sys, unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir; chat_format.py lives here
from chat_format import GSM8K_SYSTEM, boundary_problems, reference_prompt
import pyarrow.parquet as pq
import tokenizers, transformers
from transformers import AutoTokenizer

root, tokroot = Path(sys.argv[1]), Path(sys.argv[2])
print("transformers", transformers.__version__, "tokenizers", tokenizers.__version__)
failures = []

qwen = AutoTokenizer.from_pretrained(tokroot / "Qwen2.5-7B-Instruct")
mis = AutoTokenizer.from_pretrained(tokroot / "Mistral-7B-Instruct-v0.3")
for name, tok in (("qwen", qwen), ("mistral", mis)):
    print(f"{name}: vocab={len(tok)} bos={tok.bos_token!r} eos={tok.eos_token!r} pad={tok.pad_token!r} "
          f"generation-markers={'{% generation %}' in (tok.chat_template or '')}")
print("mistral inference prompt:", repr(reference_prompt(mis, GSM8K_SYSTEM, "<question>")))

# The 100 published demo questions, with gold final answers from the frozen split (train + dev).
norm = lambda q: re.sub(r"\s+", " ", unicodedata.normalize("NFKC", q)).strip()
gold = {}
for s in ("train", "dev"):
    for r in pq.read_table(root / f"data/raw/greedy-token-pruner__gsm8k/data/{s}-00000-of-00001.parquet").to_pylist():
        gold[norm(r["question"])] = r["answer"].split("####")[-1].strip().replace(",", "")
path = root / "repos/greedy-token-pruner/docs/data/category-prompt-response-qwen-2.5-7b-qwen-2.5-7b-reason-answer-gsm8k-train.jsonl"
rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
examples = []
for r in rows:
    toks = sorted(r["reason_tokens_json"], key=lambda t: t["token_position"])
    reasoning = "".join(t["token_text"] for t in toks)
    answer = '{"answer": "%s"}' % gold[norm(r["question"])]
    examples.append((r["question"], reasoning, answer, len(toks)))

def naive(family, system, question, response=None):  # system + user for every model: the template's default use
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    return msgs + ([{"role": "assistant", "content": response}] if response is not None else [])

print("\n== chat boundaries on the 100 demo questions (examples with any problem)")
for label, tok, family, fn, must_pass in (("qwen", qwen, "qwen", None, True),
                                          ("mistral, system folded into user", mis, "mistral", None, True),
                                          ("mistral, naive system+user", mis, "mistral", naive, False)):
    for kind in ("full-trace", "answer-only"):
        bad, kinds, zero = 0, set(), 0
        for q, reasoning, answer, _ in examples:
            target = reasoning.rstrip() + "\n\n" + answer if kind == "full-trace" else answer
            probs = boundary_problems(tok, family, GSM8K_SYSTEM, q, target, **({"messages_fn": fn} if fn else {}))
            bad += bool(probs); kinds.update(probs); zero += "zero supervised tokens after the prompt" in probs
        print(f"{label:34s} {kind:11s} {bad:3d}/100  zero-supervised={zero:3d}  {sorted(kinds)}")
        if must_pass and bad:
            failures.append(f"{label} {kind}: {bad}/100 examples fail boundary checks")

same_len = round_trip = repl = 0
ratios, nq = [], []
for q, reasoning, _, n in examples:
    repl += "�" in reasoning
    ids = qwen.encode(reasoning, add_special_tokens=False)
    same_len += len(ids) == n
    round_trip += qwen.decode(ids) == reasoning
    ratios.append(len(mis.encode(reasoning, add_special_tokens=False)) / n); nq.append(n)
print(f"\n== 100 demo rationales: Qwen tokens median={statistics.median(nq)} range={min(nq)}-{max(nq)}")
print(f"re-encoding joined token_text with Qwen gives the same token count: {same_len}/100; decode round-trip exact: {round_trip}/100; traces with U+FFFD: {repl}")
print(f"Mistral/Qwen token ratio: median={statistics.median(ratios):.3f} min={min(ratios):.3f} max={max(ratios):.3f}")

print("\nFAILURES:" if failures else "\nALL REQUIRED CHECKS PASSED")
for f in failures:
    print("  " + f)
sys.exit(1 if failures else 0)
