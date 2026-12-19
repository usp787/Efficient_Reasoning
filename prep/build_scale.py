"""Nested training subsets of the accepted teacher pool, with full-trace and answer-only SFT targets, for the
data-scaling check after Stage A. At 256 examples full-trace SFT did not beat the untouched student (job 12710306);
this asks how many examples it needs. CPU only. See scale_sft.slurm.

Subsets. The pool is cut into the 8 equal-count reasoning-length bins that drew the 256-example pilot
(teacher_sample.pilot_subset), and the pilot must hold the same number of examples in every bin. Each bin's other
members are shuffled once, with a seed fixed by the bin. The subset of size N holds the pilot plus the first
N / 8 - 32 shuffled members of every bin. So every subset contains the pilot and every smaller subset, and has the
pilot's length profile. The largest subset is the whole pool.

Rows. For each example, the rows build_snapshots.py writes for its `full` and `answer` conditions, field for field:
  full    the teacher's reasoning followed by its answer text, as sampled
  answer  the answer text alone
The pilot's rows must equal sft_data/pilot256_v1/conditions/{full,answer}.jsonl line for line. qwen_kept and
qwen_deleted use the pool's reason_tokens, the pruner tokenizer's count, which equals the pruned token count on every
pilot example. Every target must pass chat_format.boundary_problems; the script exits 1 otherwise.

Outputs: conditions/{full,answer}_n<N>.jsonl for every size, subsets.json and summary.json. As in
build_snapshots.py, the output directory must not exist yet; when it does, the script rebuilds in memory and
requires every output file to match byte for byte, so a second environment can verify a build. Each run also writes
env_<transformers version>.json, which is not compared.

usage: python -I build_scale.py <root> <output dir>
"""
import hashlib
import json
import platform
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
from build_snapshots import render_stats
from chat_format import GSM8K_SYSTEM, boundary_problems

TEACHER = "teacher/qwen2.5-7b-instruct_train_n10_t0.7"
PILOT_DATA = "sft_data/pilot256_v1/conditions"
MISTRAL = "models/Mistral-7B-Instruct-v0.3"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json")
SIZES = (1024, 2048, 4096)  # and the whole pool
BINS, PILOT = 8, 256
SUBSET_SEED = 20261221
CONDITIONS = ("full", "answer")


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def length_bins(pool, bins=BINS):
    """Pool indices in teacher_sample.pilot_subset's bins: equal-count slices ordered by (reason_tokens, idx)."""
    ordered = sorted(pool, key=lambda x: (x["reason_tokens"], x["idx"]))
    edges = [round(b * len(ordered) / bins) for b in range(bins + 1)]
    return [[x["idx"] for x in ordered[edges[b]:edges[b + 1]]] for b in range(bins)]


def nested_subsets(pool, pilot, sizes, seed=SUBSET_SEED, bins=BINS):
    """{size: sorted pool indices} for each size, plus the whole pool. Raises if the pilot is not evenly stratified
    or a size cannot be drawn evenly from every bin."""
    groups = length_bins(pool, bins)
    pilot = set(pilot)
    if not pilot <= {x["idx"] for x in pool}:
        raise ValueError("the pilot is not part of the pool")
    per_bin = {sum(i in pilot for i in g) for g in groups}
    if len(per_bin) != 1:
        raise ValueError(f"the pilot is not evenly spread over the length bins: {sorted(per_bin)}")
    per_bin = per_bin.pop()
    rest = []
    for b, g in enumerate(groups):
        r = [i for i in g if i not in pilot]
        random.Random(f"{seed}:bin{b}").shuffle(r)
        rest.append(r)
    out = {}
    for n in sorted(sizes):
        k = n // bins - per_bin
        if n % bins or k < 0 or k > min(map(len, rest)) or n >= len(pool):
            raise ValueError(f"size {n} cannot be drawn evenly from {bins} bins of this pool")
        out[n] = sorted(pilot | {i for r in rest for i in r[:k]})
    out[len(pool)] = sorted(x["idx"] for x in pool)
    return out


def example_rows(ex, count, stats_fn, problems_fn):
    """{condition: row} for one pool example, with the fields and values build_snapshots.build gives `full` (no
    deletions) and `answer` (every reasoning token deleted)."""
    n = ex["reason_tokens"]
    full_count = count(ex["response_reason"])
    rows = {}
    for cond, reasoning, deleted in (("full", ex["response_reason"], 0), ("answer", "", n)):
        target = reasoning + ex["response_answer"]
        row = dict(key=f"i{ex['idx']}", idx=ex["idx"], condition=cond, question=ex["question"], gold=ex["gold"],
                   target=target, reasoning_chars=len(reasoning), qwen_deleted=deleted, qwen_kept=n - deleted,
                   mistral_reasoning_tokens=count(reasoning), mistral_full_tokens=full_count,
                   matched_to=None, count_error=None, new_replacement_chars=0,
                   boundary_problems=problems_fn(ex["question"], target))
        row.update(stats_fn(ex["question"], reasoning, ex["response_answer"]))
        rows[cond] = row
    return rows


def read_lines(path):
    """Lines of a UTF-8 file, keeping line endings and not splitting on Unicode line separators."""
    with open(path, encoding="utf-8") as f:
        return list(f)


def line(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"  # build_snapshots.outputs' format


def build(pool, pilot, pilot_lines, count, stats_fn, problems_fn, sizes=SIZES):
    """(files: name -> text, subsets, per-file summary). pilot_lines: {condition: the pilot file's lines}."""
    subsets = nested_subsets(pool, pilot, sizes)
    by_idx = {x["idx"]: x for x in pool}
    rows = {i: example_rows(by_idx[i], count, stats_fn, problems_fn) for i in sorted(by_idx)}
    for cond in CONDITIONS:
        mine = [line(rows[i][cond]) for i in sorted(pilot)]
        if mine != pilot_lines[cond]:
            bad = next(k for k, (a, b) in enumerate(zip(mine, pilot_lines[cond])) if a != b) \
                if len(mine) == len(pilot_lines[cond]) else "count"
            raise ValueError(f"{cond}: rows differ from the pilot's build (first difference at {bad})")
    files, summary = {}, {}
    for n, idx in subsets.items():
        for cond in CONDITIONS:
            rs = [rows[i][cond] for i in idx]
            name = f"conditions/{cond}_n{n}.jsonl"
            files[name] = "".join(map(line, rs))
            summary[name] = dict(
                examples=len(rs),
                supervised_tokens_total=sum(r["supervised_tokens"] for r in rs),
                supervised_tokens_mean=sum(r["supervised_tokens"] for r in rs) / len(rs),
                mistral_reasoning_tokens_mean=sum(r["mistral_reasoning_tokens"] for r in rs) / len(rs),
                qwen_reason_tokens_mean=sum(by_idx[i]["reason_tokens"] for i in idx) / len(idx),
                straddles=sum(r["straddle"] for r in rs), trimmed_leading=sum(r["trimmed_leading"] for r in rs),
                boundary_problems=sum(bool(r["boundary_problems"]) for r in rs))
    return files, subsets, summary


def main(root, out):
    import tokenizers
    import transformers
    from transformers import AutoTokenizer
    tdir, pdir = root / TEACHER, root / PILOT_DATA
    pool = [json.loads(x) for x in read_lines(tdir / "pool.jsonl") if x.strip()]
    pilot = json.loads((tdir / "select_summary.json").read_text())["pilot"]["idx"]
    if len(pilot) != PILOT or len(set(pilot)) != PILOT:
        raise ValueError("select_summary.json does not list 256 distinct pilot examples")
    pilot_lines = {c: read_lines(pdir / f"{c}.jsonl") for c in CONDITIONS}
    mtok = AutoTokenizer.from_pretrained(root / MISTRAL)
    count = lambda text: len(mtok(text, add_special_tokens=False)["input_ids"])
    files, subsets, summary = build(pool, pilot, pilot_lines, count,
                                    lambda q, r, a: render_stats(mtok, q, r, a),
                                    lambda q, t: boundary_problems(mtok, "mistral", GSM8K_SYSTEM, q, t))
    inputs = dict(pool_sha256=file_sha256(tdir / "pool.jsonl"),
                  select_summary_sha256=file_sha256(tdir / "select_summary.json"),
                  pilot_conditions_sha256={c: file_sha256(pdir / f"{c}.jsonl") for c in CONDITIONS},
                  tokenizer={f: file_sha256(root / MISTRAL / f) for f in TOKENIZER_FILES})
    files["subsets.json"] = json.dumps(dict(seed=SUBSET_SEED, bins=BINS, pilot=sorted(pilot),
                                            subsets={str(n): idx for n, idx in subsets.items()}),
                                       sort_keys=True) + "\n"
    files["summary.json"] = json.dumps(dict(inputs=inputs, sizes=list(subsets), pilot_rows_identical=True,
                                            files=summary), indent=1, sort_keys=True) + "\n"
    data = {k: v.encode("utf-8") for k, v in files.items()}
    for name, s in summary.items():
        print(f"{name:32} {s['examples']:5d} sup.tok {s['supervised_tokens_mean']:6.1f} "
              f"qwen {s['qwen_reason_tokens_mean']:6.1f} strad {s['straddles']:3d} bad {s['boundary_problems']}")
    bad = sum(s["boundary_problems"] for s in summary.values())
    env = dict(python=platform.python_version(), transformers=transformers.__version__,
               tokenizers=tokenizers.__version__)
    if out.exists():
        diff = [k for k, v in data.items() if not (out / k).exists() or (out / k).read_bytes() != v]
        extra = sorted(str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*") if p.is_file()
                       and not p.name.startswith("env_") and str(p.relative_to(out)).replace("\\", "/") not in data)
        env["verified_against_existing"] = not diff and not extra
        (out / f"env_{transformers.__version__}.json").write_text(json.dumps(env, indent=1) + "\n", encoding="utf-8")
        print("VERIFY", "identical" if not diff and not extra else f"differs: {diff} extra: {extra}", env, flush=True)
        return 1 if diff or extra or bad else 0
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        raise SystemExit(f"{tmp} exists; remove it after checking why")
    for k, v in data.items():
        (tmp / k).parent.mkdir(parents=True, exist_ok=True)
        (tmp / k).write_bytes(v)
    (tmp / f"env_{transformers.__version__}.json").write_text(json.dumps(env, indent=1) + "\n", encoding="utf-8")
    tmp.rename(out)
    print("WROTE", out, env, f"boundary problems: {bad}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
