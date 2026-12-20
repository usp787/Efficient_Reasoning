"""Build the pilot's student SFT conditions with retention measured in Mistral tokens (plan step 4). CPU only.

Inputs: the pilot run directory, the pinned tokenizers and an output directory.
  - states.json holds the exact Qwen reasoning token IDs that were pruned; its fingerprint is checked.
  - snapshots.jsonl holds each example's full deletion order (run down to one kept token, the last deletion forced),
    plus the question, gold answer and teacher text.

Every condition uses the same 256 questions. Each target is the kept reasoning followed by the teacher's answer text,
unchanged:
  full        the teacher's response as sampled
  answer      the answer text alone, which is also the 0% end of every deletion order
  greedy_XX   the greedy JOINT snapshot whose Mistral reasoning length is nearest floor(XX% of the full Mistral
              reasoning length). Every prefix of the deletion order is a candidate. Ties go to fewer deletions.
  random_XX   uniform random deletion over the same Qwen reasoning tokens: one random order per example, seeded by
              its index, so like the greedy path it is nested across levels. It is cut where its Mistral length is
              nearest the realized length of greedy_XX for that example. Ties go to fewer deletions.

Mistral reasoning length is len(tokenizer(text, add_special_tokens=False).input_ids), the measure the authors'
compute_compression_ratios uses (prune_with_lingua.py). Targets use integer arithmetic, floor(L * XX / 100), because
int(90 * 0.7) gives 62.

Every target must pass chat_format.boundary_problems under the Mistral template, with the system instruction
folded into the user turn. The script exits 1 if any target fails or an input check fails. For each target it
logs the count error, new U+FFFD characters, and whether a Mistral token straddles the reasoning/answer boundary
in the rendered training text. It also logs whether the template's trim removed leading whitespace: Mistral
renders the assistant turn as " " + content|trim + eos.

The output directory must not exist yet. To check a build under a second environment (for example, transformers
5.5.4 against 5.20.1), run the script again with the same arguments: when the output directory already exists, the
script rebuilds in memory and requires every output file to match byte for byte. Each run also writes
env_<transformers version>.json, which is not compared.

usage: python -I build_snapshots.py <pilot run dir> <tokenizer root holding Qwen2.5-7B-Instruct/ and
       Mistral-7B-Instruct-v0.3/> <output dir>
"""
import hashlib
import json
import platform
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
from bench_prune import fingerprint, read
from chat_format import GSM8K_SYSTEM, boundary_problems, build_messages

PCTS = (90, 80, 70, 60, 50, 40, 30, 20, 10)
PILOT_LEVELS = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)  # the pilot export's keep ratios, as floats
RANDOM_SEED = 20261218
N_EXAMPLES = 256
QWEN, MISTRAL = "Qwen2.5-7B-Instruct", "Mistral-7B-Instruct-v0.3"
TOKENIZER_FILES = {QWEN: ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"),
                   MISTRAL: ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json")}
CONDITIONS = ("full", "answer") + tuple(f"{kind}_{p}" for kind in ("greedy", "random") for p in PCTS)


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def floor_pct(length, pct):
    """floor(length * pct / 100) without floating point: int(90 * 0.7) is 62, not 63."""
    return length * pct // 100


def nearest(counts, target):
    """Index m (deletions) whose count is nearest target; ties go to the smaller m (fewer deletions)."""
    return min(range(len(counts)), key=lambda m: (abs(counts[m] - target), m))


def random_order(idx, n, seed=RANDOM_SEED):
    """A uniformly random deletion order over n positions, fixed by the example index alone."""
    order = list(range(n))
    random.Random(f"{seed}:{idx}").shuffle(order)
    return order


def kept_ids(reason, order, m):
    """Reasoning token IDs left after the first m deletions of order, in original order."""
    gone = set(order[:m])
    return [t for i, t in enumerate(reason) if i not in gone]


def count_curve(reason, order, decode_many, count_many):
    """Mistral reasoning length for every prefix of the supplied deletion order."""
    texts = decode_many([kept_ids(reason, order, m) for m in range(len(order) + 1)])
    return count_many(texts)


def load_examples(run, decode):
    """The pilot examples with their Qwen reasoning IDs and deletion orders. Raises on any inconsistency."""
    data = read(run / "states.json")
    sha = data.pop("sha256")
    if fingerprint(data) != sha:
        raise ValueError("states.json changed after freeze")
    states = {s["key"]: s for s in data["states"]}
    with open(run / "snapshots.jsonl", encoding="utf-8") as f:
        snaps = [json.loads(line) for line in f if line.strip()]
    if len(snaps) != N_EXAMPLES or len({s["key"] for s in snaps}) != N_EXAMPLES or set(states) != {s["key"] for s in snaps}:
        raise ValueError("snapshots.jsonl does not hold exactly the frozen pilot examples")
    examples = []
    for s in sorted(snaps, key=lambda s: s["idx"]):
        st = states[s["key"]]
        reason, order, n = st["reason"], s["deletion_order"], s["n"]
        if len(reason) != n or sorted(order) != list(range(n)):
            raise ValueError(f"{s['key']}: deletion order is not a permutation of the reasoning tokens")
        if decode(reason) != s["response_reason"]:
            raise ValueError(f"{s['key']}: reasoning IDs do not decode to the teacher's reasoning")
        for lv, k in zip(s["levels"], PILOT_LEVELS):  # the pilot export's own snapshots must come out the same
            m = n - int(n * k)
            if decode(kept_ids(reason, order, m)) != lv["reasoning"]:
                raise ValueError(f"{s['key']}: decoding differs from the pilot export at keep ratio {k}")
        examples.append(dict(key=s["key"], idx=s["idx"], shard=s["shard"], question=s["question"], gold=s["gold"],
                             n=n, reason=reason, order=order, response_reason=s["response_reason"],
                             response_answer=s["response_answer"]))
    return examples, sha


def select(ex, decode_many, count_many):
    """Greedy and random cuts for every level of one example."""
    reason, n = ex["reason"], ex["n"]
    g_curve = count_curve(reason, ex["order"], decode_many, count_many)
    r_order = random_order(ex["idx"], n)
    r_curve = count_curve(reason, r_order, decode_many, count_many)
    full = g_curve[0]
    if r_curve[0] != full:
        raise ValueError(f"{ex['key']}: the two curves disagree on the full length")
    levels = {}
    for p in PCTS:
        target = floor_pct(full, p)
        mg = nearest(g_curve, target)
        mr = nearest(r_curve, g_curve[mg])
        levels[p] = dict(target=target, greedy_m=mg, greedy_count=g_curve[mg], random_m=mr, random_count=r_curve[mr])
    return dict(full_count=full, random_order=r_order, levels=levels,
                greedy_rises=sum(b > a for a, b in zip(g_curve, g_curve[1:])),
                random_rises=sum(b > a for a, b in zip(r_curve, r_curve[1:])))


def render_stats(tok, question, reasoning, answer):
    """Supervised tokens in the rendered Mistral training text, straddle and trim flags."""
    target = reasoning + answer
    prompt = tok.apply_chat_template(build_messages("mistral", GSM8K_SYSTEM, question), tokenize=False,
                                     add_generation_prompt=True)
    full = tok.apply_chat_template(build_messages("mistral", GSM8K_SYSTEM, question, target), tokenize=False)
    stripped = target.strip()
    if full != prompt + " " + stripped + tok.eos_token:
        raise ValueError("the Mistral template no longer renders the assistant turn as ' ' + trim(content) + eos")
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    supervised = len(enc["input_ids"]) - len(tok(prompt, add_special_tokens=False)["input_ids"])
    lead = len(target) - len(target.lstrip())
    straddle = False
    if reasoning.strip():  # otherwise the rendered target holds the answer alone
        cut = len(prompt) + 1 + len(reasoning) - lead
        straddle = any(s < cut < e for s, e in enc["offset_mapping"])
    return dict(supervised_tokens=supervised, straddle=straddle, trimmed_leading=lead > 0)


def make_row(ex, cond, order, m, matched_to, expected, full_count, decode, count_many, stats_fn, problems_fn):
    """Render and check a selected cut, shared by the pilot and the scaled conditions."""
    fffd0 = ex["response_reason"].count("\ufffd")
    reasoning = decode(kept_ids(ex["reason"], order, m))
    if cond == "full" and reasoning != ex["response_reason"]:
        raise ValueError(f"{ex['key']}: full reasoning does not round-trip")
    count = count_many([reasoning])[0]
    if expected is not None and count != expected:
        raise ValueError(f"{ex['key']} {cond}: count {count} differs from the curve's {expected}")
    target = reasoning + ex["response_answer"]
    problems = problems_fn(ex["question"], target)
    row = dict(key=ex["key"], idx=ex["idx"], condition=cond, question=ex["question"], gold=ex["gold"],
               target=target, reasoning_chars=len(reasoning), qwen_deleted=m, qwen_kept=ex["n"] - m,
               mistral_reasoning_tokens=count, mistral_full_tokens=full_count,
               matched_to=matched_to, count_error=None if matched_to is None else count - matched_to,
               new_replacement_chars=max(0, reasoning.count("\ufffd") - fffd0),
               boundary_problems=problems)
    row.update(stats_fn(ex["question"], reasoning, ex["response_answer"]))
    return row


def build(examples, decode, decode_many, count_many, stats_fn, problems_fn):
    """Returns (rows by condition, per-example selection records)."""
    rows = {c: [] for c in CONDITIONS}
    selection = []
    for ex in examples:
        sel = select(ex, decode_many, count_many)
        full_count = sel["full_count"]
        # condition -> (order, deletions, count it is matched to, count the curve predicted)
        cuts = {"full": (ex["order"], 0, None, full_count), "answer": (ex["order"], ex["n"], None, None)}
        for p, lv in sel["levels"].items():
            cuts[f"greedy_{p}"] = (ex["order"], lv["greedy_m"], lv["target"], lv["greedy_count"])
            cuts[f"random_{p}"] = (sel["random_order"], lv["random_m"], lv["greedy_count"], lv["random_count"])
        for cond in CONDITIONS:
            order, m, matched_to, expected = cuts[cond]
            row = make_row(ex, cond, order, m, matched_to, expected, full_count, decode, count_many, stats_fn, problems_fn)
            rows[cond].append(row)
        selection.append(dict(key=ex["key"], idx=ex["idx"], shard=ex["shard"], n=ex["n"], full_count=full_count,
                              greedy_rises=sel["greedy_rises"], random_rises=sel["random_rises"],
                              levels={str(p): lv for p, lv in sel["levels"].items()},
                              random_order=sel["random_order"]))
    return rows, selection


def summarize(rows, selection):
    out = {}
    for cond, rs in rows.items():
        full = sum(r["mistral_full_tokens"] for r in rs)
        kept = sum(r["mistral_reasoning_tokens"] for r in rs)
        errs = [r["count_error"] for r in rs if r["count_error"] is not None]
        out[cond] = dict(
            examples=len(rs),
            retained_pooled=kept / full,
            retained_mean=sum(r["mistral_reasoning_tokens"] / r["mistral_full_tokens"] for r in rs) / len(rs),
            qwen_retained_mean=sum(r["qwen_kept"] / (r["qwen_kept"] + r["qwen_deleted"]) for r in rs) / len(rs),
            exact_count=sum(e == 0 for e in errs) if errs else None,
            abs_error_mean=sum(map(abs, errs)) / len(errs) if errs else None,
            abs_error_max=max(map(abs, errs)) if errs else None,
            supervised_tokens_total=sum(r["supervised_tokens"] for r in rs),
            supervised_tokens_mean=sum(r["supervised_tokens"] for r in rs) / len(rs),
            examples_with_new_replacement_chars=sum(r["new_replacement_chars"] > 0 for r in rs),
            straddles=sum(r["straddle"] for r in rs),
            trimmed_leading=sum(r["trimmed_leading"] for r in rs),
            boundary_problems=sum(bool(r["boundary_problems"]) for r in rs))
    out["_curves"] = dict(examples_with_greedy_rises=sum(s["greedy_rises"] > 0 for s in selection),
                          examples_with_random_rises=sum(s["random_rises"] > 0 for s in selection))
    return out


def outputs(rows, selection, summary, inputs):
    """File name -> exact bytes."""
    files = {f"conditions/{c}.jsonl": "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rs)
             for c, rs in rows.items()}
    files["selection.jsonl"] = "".join(json.dumps(s, sort_keys=True) + "\n" for s in selection)
    files["summary.json"] = json.dumps(dict(inputs=inputs, conditions=summary), indent=1, sort_keys=True) + "\n"
    return {k: v.encode("utf-8") for k, v in files.items()}


def print_summary(summary):
    print(f"{'condition':>10} {'retained':>9} {'qwen':>6} {'exact':>6} {'|err|':>6} {'max':>4} {'sup.tok':>8} "
          f"{'FFFD':>5} {'strad':>5} {'trim':>5} {'bad':>4}")
    for cond in CONDITIONS:
        s = summary[cond]
        fmt = lambda v, w, f: f"{v:>{w}{f}}" if v is not None else f"{'-':>{w}}"
        print(f"{cond:>10} {s['retained_pooled']:>9.3f} {s['qwen_retained_mean']:>6.3f} {fmt(s['exact_count'], 6, '')} "
              f"{fmt(s['abs_error_mean'], 6, '.2f')} {fmt(s['abs_error_max'], 4, '')} "
              f"{s['supervised_tokens_mean']:>8.1f} {s['examples_with_new_replacement_chars']:>5} {s['straddles']:>5} "
              f"{s['trimmed_leading']:>5} {s['boundary_problems']:>4}")
    print("curves", summary["_curves"], flush=True)


def main(run, tokroot, out):
    import tokenizers
    import transformers
    from transformers import AutoTokenizer
    qtok = AutoTokenizer.from_pretrained(tokroot / QWEN)
    mtok = AutoTokenizer.from_pretrained(tokroot / MISTRAL)
    decode = qtok.decode
    decode_many = qtok.batch_decode
    count_many = lambda texts: [len(ids) for ids in mtok(texts, add_special_tokens=False)["input_ids"]]
    examples, states_sha = load_examples(run, decode)
    print(f"LOADED {len(examples)} examples; states fingerprint {states_sha}; pilot snapshots reproduced", flush=True)
    rows, selection = build(examples, decode, decode_many, count_many,
                            lambda q, r, a: render_stats(mtok, q, r, a),
                            lambda q, t: boundary_problems(mtok, "mistral", GSM8K_SYSTEM, q, t))
    summary = summarize(rows, selection)
    inputs = dict(run=str(run), states_fingerprint=states_sha,
                  snapshots_sha256=file_sha256(run / "snapshots.jsonl"),
                  tokenizers={m: {f: file_sha256(tokroot / m / f) for f in fs} for m, fs in TOKENIZER_FILES.items()},
                  random_seed=RANDOM_SEED, levels=list(PCTS), conditions=list(CONDITIONS))
    files = outputs(rows, selection, summary, inputs)
    print_summary(summary)
    env = dict(python=platform.python_version(), transformers=transformers.__version__,
               tokenizers=tokenizers.__version__)
    bad = sum(summary[c]["boundary_problems"] for c in CONDITIONS)
    if out.exists():
        diff = [k for k, v in files.items() if not (out / k).exists() or (out / k).read_bytes() != v]
        extra = sorted(str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*") if p.is_file()
                       and not p.name.startswith("env_") and str(p.relative_to(out)).replace("\\", "/") not in files)
        env["verified_against_existing"] = not diff and not extra
        (out / f"env_{transformers.__version__}.json").write_text(json.dumps(env, indent=1) + "\n", encoding="utf-8")
        print("VERIFY", "identical" if not diff and not extra else f"differs: {diff} extra: {extra}", env, flush=True)
        return 1 if diff or extra or bad else 0
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        raise SystemExit(f"{tmp} exists; remove it after checking why")
    for k, v in files.items():
        (tmp / k).parent.mkdir(parents=True, exist_ok=True)
        (tmp / k).write_bytes(v)
    (tmp / f"env_{transformers.__version__}.json").write_text(json.dumps(env, indent=1) + "\n", encoding="utf-8")
    tmp.rename(out)
    print("WROTE", out, env, f"boundary problems: {bad}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])))
