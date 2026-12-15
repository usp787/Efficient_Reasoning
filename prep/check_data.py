"""Freeze-the-split checks (plan step 1) and the Section 1 replay. usage: python -I check_data.py <dl_data root>"""
import hashlib, json, re, sys, unicodedata
from collections import Counter
from math import comb
from pathlib import Path
import pyarrow.parquet as pq

root = Path(sys.argv[1])
raw = root / "data" / "raw"
releases = {
    "gtp": {s: raw / "greedy-token-pruner__gsm8k" / "data" / f"{s}-00000-of-00001.parquet" for s in ("train", "dev", "test")},
    "ij": {s: raw / "iamjanvijay__gsm8k" / "main" / f"{s}-00000-of-00001.parquet" for s in ("train", "dev", "test")},
    "openai": {s: raw / "openai__gsm8k" / "main" / f"{s}-00000-of-00001.parquet" for s in ("train", "test")},
}

def norm(q):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", q)).strip()

def h(q):
    return hashlib.sha256(norm(q).encode()).hexdigest()

def final(ans):
    m = re.search(r"####\s*(.+?)\s*$", ans.strip())
    return m.group(1).replace(",", "").strip() if m else None

tables = {}
print("== schemas and counts")
for rel, splits in releases.items():
    for s, p in splits.items():
        t = pq.read_table(p).to_pylist()
        tables[rel, s] = t
        cols = list(t[0].keys())
        qs = [h(r["question"]) for r in t]
        dup = sum(c - 1 for c in Counter(qs).values() if c > 1)
        print(f"{rel:6s} {s:5s} rows={len(t):5d} unique_q={len(set(qs)):5d} dup_q={dup} cols={cols}")

def qmap(rel, s):
    return {h(r["question"]): r for r in tables[rel, s]}

print("\n== within-release split overlap (normalized question hash)")
for rel in ("gtp", "ij"):
    S = {s: set(qmap(rel, s)) for s in ("train", "dev", "test")}
    print(rel, "train&dev", len(S["train"] & S["dev"]), "train&test", len(S["train"] & S["test"]), "dev&test", len(S["dev"] & S["test"]))

print("\n== gtp vs ij, per split")
for s in ("train", "dev", "test"):
    a, b = qmap("gtp", s), qmap("ij", s)
    common = set(a) & set(b)
    ans_diff = sum(final(a[k]["answer"]) != final(b[k]["answer"]) for k in common if "answer" in a[k] and "answer" in b[k])
    full_diff = sum(a[k].get("answer") != b[k].get("answer") for k in common)
    raw_q_diff = sum(a[k]["question"] != b[k]["question"] for k in common)
    print(f"{s:5s} gtp={len(a)} ij={len(b)} common={len(common)} only_gtp={len(set(a)-set(b))} only_ij={len(set(b)-set(a))} "
          f"final_answer_diff={ans_diff} full_answer_text_diff={full_diff} raw_question_text_diff={raw_q_diff}")
    # show what differs, briefly
    for k in list(common)[:2000]:
        if a[k] != b[k]:
            diffcols = [c for c in set(a[k]) | set(b[k]) if a[k].get(c) != b[k].get(c)]
            print("   example differing columns:", diffcols)
            for c in diffcols[:2]:
                print(f"     gtp.{c}: {str(a[k].get(c))[:160]!r}")
                print(f"     ij.{c}:  {str(b[k].get(c))[:160]!r}")
            break

print("\n== mapping onto openai/gsm8k main")
oa_tr, oa_te = qmap("openai", "train"), qmap("openai", "test")
for rel in ("gtp", "ij"):
    for s in ("train", "dev", "test"):
        m = qmap(rel, s)
        in_tr, in_te = len(set(m) & set(oa_tr)), len(set(m) & set(oa_te))
        ref = oa_te if s == "test" else oa_tr
        fa = sum(final(m[k]["answer"]) != final(ref[k]["answer"]) for k in set(m) & set(ref) if "answer" in m[k])
        print(f"{rel:4s} {s:5s} in_openai_train={in_tr:5d} in_openai_test={in_te:5d} neither={len(m)-in_tr-in_te:4d} final_answer_diff_vs_openai={fa}")

print("\n== Section 1 replay (plan code, verbatim logic)")
path = root / "repos/greedy-token-pruner/docs/data/category-prompt-response-qwen-2.5-7b-qwen-2.5-7b-reason-answer-gsm8k-train.jsonl"
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
assert len(rows) == len({x["question_id"] for x in rows}) == 100
ntok = sum(len(r["reason_tokens_json"]) for r in rows)
nmath = sum(t["category"] == "SYMBOLIC_MATH" for r in rows for t in r["reason_tokens_json"])
print("traces", len(rows), "annotated tokens", ntok, "SYMBOLIC_MATH", nmath)
for pct in (70, 50, 30, 20, 10, 5):
    total = kept = empty = 0
    expected = 0.0
    for row in rows:
        tokens = row["reason_tokens_json"]
        n = len(tokens)
        k = n * pct // 100
        assert sorted(t["deleted_step"] for t in tokens) == list(range(1, n + 1))
        math = [t for t in tokens if t["category"] == "SYMBOLIC_MATH"]
        survivors = sum(t["deleted_step"] > n - k for t in math)
        total += len(math)
        kept += survivors
        empty += survivors == 0
        expected += comb(n - len(math), k) / comb(n, k)
    print(pct, round(100 * kept / total, 1), empty, round(expected, 2))

# Do the 100 demo traces come from train (not dev/test) of the frozen split?
gtp_sets = {s: set(qmap("gtp", s)) for s in ("train", "dev", "test")}
where = Counter(next((s for s in ("train", "dev", "test") if h(r["question"]) in gtp_sets[s]), "none") for r in rows)
print("demo traces by gtp split:", dict(where))
