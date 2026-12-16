"""Freeze-the-split checks (plan step 1) and the Section 1 replay. Exits 1 if any check fails.
Prints counts and hashes only, never question or answer text (test labels stay sealed).
usage: python -I check_data.py <dl_data root>"""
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
EXPECTED_ROWS = {"train": 6973, "dev": 500, "test": 1319}
EXPECTED_ROWS_OPENAI = {"train": 7473, "test": 1319}
# Plan Section 1 table: retention % -> (pooled SYMBOLIC_MATH survival %, traces with none left)
EXPECTED_REPLAY = {70: (91.7, 0), 50: (73.9, 0), 30: (45.7, 1), 20: (30.5, 1), 10: (13.4, 5), 5: (5.4, 21)}
failures = []

def check(ok, msg):
    if not ok:
        failures.append(msg)
        print("  FAIL:", msg)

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
        qs = [h(r["question"]) for r in t]
        dup = sum(c - 1 for c in Counter(qs).values() if c > 1)
        no_final = sum(final(r["answer"]) is None for r in t)
        print(f"{rel:6s} {s:5s} rows={len(t):5d} unique_q={len(set(qs)):5d} dup_q={dup} no_final_answer={no_final} cols={sorted(t[0])}")
        want = (EXPECTED_ROWS_OPENAI if rel == "openai" else EXPECTED_ROWS)[s]
        check(len(t) == want, f"{rel} {s}: {len(t)} rows, expected {want}")
        check(dup == 0, f"{rel} {s}: {dup} duplicate questions")
        check(no_final == 0, f"{rel} {s}: {no_final} answers without a '#### <final>' line")

def qmap(rel, s):
    return {h(r["question"]): r for r in tables[rel, s]}

print("\n== within-release split overlap (normalized question hash)")
for rel in ("gtp", "ij"):
    S = {s: set(qmap(rel, s)) for s in ("train", "dev", "test")}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        n = len(S[a] & S[b])
        print(f"{rel} {a}&{b} {n}")
        check(n == 0, f"{rel}: {n} questions in both {a} and {b}")

print("\n== gtp vs ij, per split (text-level identity)")
for s in ("train", "dev", "test"):
    a, b = qmap("gtp", s), qmap("ij", s)
    common = set(a) & set(b)
    differing = sorted(k for k in common if a[k] != b[k])
    print(f"{s:5s} gtp={len(a)} ij={len(b)} common={len(common)} only_gtp={len(set(a)-set(b))} only_ij={len(set(b)-set(a))} differing_rows={len(differing)}")
    check(set(a) == set(b), f"{s}: releases contain different questions")
    check(not differing, f"{s}: {len(differing)} rows differ; first question hashes {[k[:12] for k in differing[:3]]}")

print("\n== mapping onto openai/gsm8k main")
oa_tr, oa_te = qmap("openai", "train"), qmap("openai", "test")
for rel in ("gtp", "ij"):
    for s in ("train", "dev", "test"):
        m = qmap(rel, s)
        ref = oa_te if s == "test" else oa_tr
        other = oa_tr if s == "test" else oa_te
        in_ref, in_other = len(set(m) & set(ref)), len(set(m) & set(other))
        fa = sum(final(m[k]["answer"]) != final(ref[k]["answer"]) for k in set(m) & set(ref))
        print(f"{rel:4s} {s:5s} in_expected_openai_split={in_ref:5d} in_other_openai_split={in_other:5d} final_answer_diff={fa}")
        check(in_ref == len(m) and in_other == 0, f"{rel} {s}: does not map onto the expected openai split")
        check(fa == 0, f"{rel} {s}: {fa} final answers differ from openai")

print("\n== Section 1 replay (plan code logic)")
path = root / "repos/greedy-token-pruner/docs/data/category-prompt-response-qwen-2.5-7b-qwen-2.5-7b-reason-answer-gsm8k-train.jsonl"
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
check(len(rows) == len({x["question_id"] for x in rows}) == 100, "demo file: expected 100 unique question_ids")
ntok = sum(len(r["reason_tokens_json"]) for r in rows)
nmath = sum(t["category"] == "SYMBOLIC_MATH" for r in rows for t in r["reason_tokens_json"])
print("traces", len(rows), "annotated tokens", ntok, "SYMBOLIC_MATH", nmath)
check((ntok, nmath) == (24492, 6044), f"demo file: {ntok} tokens / {nmath} SYMBOLIC_MATH, plan says 24492 / 6044")
for pct in (70, 50, 30, 20, 10, 5):
    total = kept = empty = 0
    expected = 0.0
    for row in rows:
        tokens = row["reason_tokens_json"]
        n = len(tokens)
        k = n * pct // 100
        if sorted(t["deleted_step"] for t in tokens) != list(range(1, n + 1)):
            check(False, f"question_id {row['question_id']}: deleted_step is not a permutation of 1..{n}")
        math = [t for t in tokens if t["category"] == "SYMBOLIC_MATH"]
        survivors = sum(t["deleted_step"] > n - k for t in math)
        total += len(math)
        kept += survivors
        empty += survivors == 0
        expected += comb(n - len(math), k) / comb(n, k)
    got = (round(100 * kept / total, 1), empty)
    print(pct, *got, round(expected, 2))
    check(got == EXPECTED_REPLAY[pct], f"replay at {pct}%: {got}, plan table says {EXPECTED_REPLAY[pct]}")

# Informational: which frozen split the demo questions belong to (keep demo traces out of training data).
gtp_sets = {s: set(qmap("gtp", s)) for s in ("train", "dev", "test")}
where = Counter(next((s for s in ("train", "dev", "test") if h(r["question"]) in gtp_sets[s]), "none") for r in rows)
print("demo traces by gtp split:", dict(where))
check(where.get("test", 0) == 0 and where.get("none", 0) == 0, f"demo traces outside train/dev: {dict(where)}")

print("\nFAILURES: %d" % len(failures) if failures else "\nALL CHECKS PASSED")
sys.exit(1 if failures else 0)
