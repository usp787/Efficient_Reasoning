"""Tokenizer / chat-template checks for plan steps 2 and 4 (CPU only).
usage: python -I check_tokenizers.py <dl_data root> <tok root with Qwen2.5-7B-Instruct/ and Mistral-7B-Instruct-v0.3/>"""
import json, statistics, sys
from pathlib import Path
from transformers import AutoTokenizer
import transformers, tokenizers

root, tokroot = Path(sys.argv[1]), Path(sys.argv[2])
print("transformers", transformers.__version__, "tokenizers", tokenizers.__version__)
SYS = '''You are a helpful assistant. Please solve the following problem step by step. At the end, output the final **answer only in the JSON format**:\n\n{"answer": "[numeric answer only]"}'''
Q = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"

qwen = AutoTokenizer.from_pretrained(tokroot / "Qwen2.5-7B-Instruct")
mis = AutoTokenizer.from_pretrained(tokroot / "Mistral-7B-Instruct-v0.3")
for name, tok in (("qwen", qwen), ("mistral", mis)):
    print(f"\n== {name}: class={type(tok).__name__} vocab={len(tok)} bos={tok.bos_token!r} eos={tok.eos_token!r} pad={tok.pad_token!r}")
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": Q}]
    try:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        print("system+user prompt:", repr(s))
    except Exception as e:
        print("system role FAILED:", type(e).__name__, str(e)[:200])
    full = msgs + [{"role": "assistant", "content": "Step... \n{\"answer\": \"72\"}"}]
    s2 = tok.apply_chat_template(full, tokenize=False)
    print("with assistant turn (tail):", repr(s2[-80:]))
    has_gen = "{% generation %}" in (tok.chat_template or "")
    print("template has {% generation %} markers (assistant-only masks):", has_gen)

path = root / "repos/greedy-token-pruner/docs/data/category-prompt-response-qwen-2.5-7b-qwen-2.5-7b-reason-answer-gsm8k-train.jsonl"
rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
same_len = round_trip = repl = 0
ratios, nq = [], []
for r in rows:
    toks = sorted(r["reason_tokens_json"], key=lambda t: t["token_position"])
    text = "".join(t["token_text"] for t in toks)
    repl += "�" in text
    ids = qwen.encode(text, add_special_tokens=False)
    same_len += len(ids) == len(toks)
    round_trip += qwen.decode(ids) == text
    m = mis.encode(text, add_special_tokens=False)
    ratios.append(len(m) / len(toks)); nq.append(len(toks))
print(f"\n== 100 demo rationales: Qwen tokens median={statistics.median(nq)} range={min(nq)}-{max(nq)}")
print(f"re-encoding joined token_text with Qwen gives the same token count: {same_len}/100; decode round-trip exact: {round_trip}/100; traces with U+FFFD: {repl}")
print(f"Mistral/Qwen token ratio: median={statistics.median(ratios):.3f} min={min(ratios):.3f} max={max(ratios):.3f}")
