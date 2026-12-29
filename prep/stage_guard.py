"""Frozen guarded random at 50%. Build three datasets and compare dev predictions only."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_student as es
import stage_b1 as b
from stage_b1 import bs, require, read, fingerprint, train_sft
from math_guard import COMMAND, FRACTION, NUMBER, protected_positions

ARM = "guarded_random_50"
REFS = ("math_random_50", "greedy_50")
CONF = "stage_confirm_12919122"
PRIOR = "stage_confirm_recovery_13037498"
SEEDS = (0, 1, 2)
# Hash of [train index, deletions, length target, length achieved, reasoning] in index order.
AUDIT = (
    "b999e96a5103ec0ae728d96f7c4644bdffa819d7143f19bda3633a35763c869f",
    "1f378a7938baf8025b10c7fe206eb30e54cac3d7966e8d2ae7fe182eff3a668c",
    "9241f842926ffc1159e3ea636a4a68039e479aadc4ff5b639cd04d3075630c3d",
)


def name(seed, arm=ARM):
    return f"{arm}_n1024_s{seed}"


def build(root, run, verify):
    from tokenizers import Tokenizer
    mt = b.student(root)
    qt = Tokenizer.from_file(str(root / "models" / bs.QWEN / "tokenizer.json"))
    states, sha = b.load(root / "stage_b1_12735355")
    src = read(root / CONF / "states.json")
    saved = src.pop("sha")
    require(fingerprint(src) == saved and src["source_sha"] == sha, "trace source drift")
    folder = run / "data"
    if not verify:
        folder.mkdir()

    def lengths(texts):
        return [len(x.ids) for x in mt.backend_tokenizer.encode_batch(texts, add_special_tokens=False)]

    for seed in SEEDS:
        choices = {x["idx"]: x["trace"] for x in src["choices"].get(str(seed), [])}
        ref = root / CONF / f"s{seed}"
        greedy = ref if seed else root / "stage_c_12819251"
        old = ref if seed else root / "stage_c2_12919117"
        targets = b.indexed(greedy / "data/conditions/greedy_50.jsonl", b.N)
        baseline = b.indexed(old / "data/conditions/math_random_50.jsonl", b.N)
        rows, audit = [], []
        for original in sorted(states, key=lambda x: x["idx"]):
            i = original["idx"]
            key = choices[i] if seed else original["key"]
            ex = original if key == original["key"] else dict(src["work"][key], key=original["key"])
            text, ids = ex["response_reason"], ex["reason"]
            q = qt.encode(text, add_special_tokens=False)
            require(ex["idx"] == i and q.ids == ids, f"wrong trace {seed}/{i}")
            target = targets[i]["mistral_reasoning_tokens"]
            for r in (targets[i], baseline[i]):
                require(all(r[k] == ex[k] for k in ("key", "question", "gold")) and
                        r["target"][r["reasoning_chars"]:] == ex["response_answer"] and
                        r["mistral_full_tokens"] == ex["full_count"], f"pair mismatch {seed}/{i}")
            require(baseline[i]["matched_to"] == target, "baseline target mismatch")
            perm = bs.random_order(i, len(ids), bs.RANDOM_SEED + seed)
            locked = protected_positions(text, q.offsets, perm)
            order = [j for j in perm if j not in locked]
            curve = bs.count_curve(ids, order, qt.decode_batch, lengths)
            require(curve[0] == ex["full_count"], "original length mismatch")
            n = bs.nearest(curve, target)
            row = bs.make_row(ex, ARM, order, n, target, curve[n], curve[0], qt.decode, lengths,
                              lambda q, r, a: bs.render_stats(mt, q, r, a),
                              lambda q, t: b.boundary_problems(mt, "mistral", b.GSM8K_SYSTEM, q, t))
            kept = row["target"][:row["reasoning_chars"]]
            require(not row["boundary_problems"] and not row["new_replacement_chars"] and
                    all(p.findall(kept) == p.findall(text) for p in (NUMBER, COMMAND, FRACTION)),
                    f"guard mismatch {seed}/{i}")
            train_sft.encode(mt, row)
            row.update(locked=len(locked), minimum=min(curve), trace=key)
            rows.append(row)
            audit.append([i, n, target, curve[n], kept])
        require(fingerprint(audit) == AUDIT[seed], f"audited mask changed for seed {seed}")
        plan, _ = train_sft.update_plan([r["key"] for r in rows], 5, 28, seed)
        require(len(plan) == 183, "wrong update count")
        result = dict(n=len(rows), fingerprint=AUDIT[seed], kept=sum(r["mistral_reasoning_tokens"] for r in rows),
                      full=sum(r["mistral_full_tokens"] for r in rows),
                      exact=sum(r["count_error"] == 0 for r in rows),
                      above_minimum_ids=[r["idx"] for r in rows if r["minimum"] > r["matched_to"]],
                      max_error=max(abs(r["count_error"]) for r in rows))
        files = {name(seed) + ".jsonl": "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
                 f"plan{seed}.json": json.dumps(plan) + "\n", f"summary{seed}.json": json.dumps(result) + "\n"}
        for filename, content in files.items():
            path = folder / filename
            if verify:
                require(path.read_bytes() == content.encode(), f"environment mismatch {filename}")
            else:
                path.write_bytes(content.encode())
        print("verified" if verify else "built", seed, result, flush=True)


def contrasts(outcomes, draws=10000):
    import numpy as np
    rng_seed = 20261229
    size = len(outcomes[ARM][0])
    idx = np.random.default_rng(rng_seed).integers(0, size, (draws, size))

    def interval(x):
        lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
        return dict(mean=float(x.mean()), ci95=[float(lo), float(hi)])

    series = {}
    for arm in (ARM, *REFS):
        correct, tokens = np.array(outcomes[arm], dtype=int).transpose(2, 0, 1)
        require(correct.shape == (3, size), "missing seed or question")
        series[arm] = dict(accuracy_pp=100 * correct, tokens=tokens,
                           correct_by_192_pp=100 * correct * (tokens <= 192),
                           finished_by_192_pp=100 * (tokens <= 192), tokens_at_192=np.minimum(tokens, 192))
    stats = {a: {k: v.mean(axis=1).tolist() for k, v in m.items()} for a, m in series.items()}
    gaps = {}
    for ref in REFS:
        gaps[ref] = {}
        for k, value in series[ARM].items():
            diff = value - series[ref][k]
            gaps[ref][k] = dict(paired=interval(diff.mean(axis=0)), seeds=[interval(x) for x in diff])
    return dict(primary="guarded_random_50 minus math_random_50, accuracy_pp at epoch 5",
                per_seed=stats, guarded_minus=gaps, draws=draws, rng_seed=rng_seed, n=size)


def compare(root, run):
    dev = es.load_dev(root)
    stats, outcomes = {}, {}
    for arm in (ARM, *REFS):
        folder = (run if arm == ARM else root / PRIOR) / "eval"
        outcomes[arm] = []
        for seed in SEEDS:
            model = name(seed, arm)
            if arm == ARM:
                cfg = read(run / "train" / model / "config.json")
                require((cfg["condition"], cfg["seed"], cfg["updates"], cfg["examples"]) == (ARM, seed, 183, b.N)
                        and cfg["hyperparameters"] == train_sft.HP
                        and cfg["input_sha256"] == bs.file_sha256(run / "data" / (model + ".jsonl")),
                        f"wrong fit {model}")
            for epoch in range(1, 6):
                tag = f"{model}_e{epoch}"
                s = read(folder / (tag + ".summary.json"))
                rows = b.indexed(folder / (tag + ".jsonl"), es.N_DEV)
                ordered = [rows[r["idx"]] for r in dev]
                require(s["config"] == es.CONFIG and s["label"] == tag and
                        all(s[k] == v for k, v in es.summarize(ordered).items()) and
                        not s["grader_errors"] and not s["decode_mismatches"], f"summary mismatch {tag}")
                for r, q in zip(ordered, dev):
                    require(r["qhash"] == q["qhash"] and r["gold"] == q["gold"] and
                            r["finish"] in ("length", "stop") and r["truncated"] == (r["finish"] == "length")
                            and r["correct"] == (r["parsed"] and r["matched"] and not r["truncated"]),
                            f"unpaired or invalid score {tag}")
                stats[tag] = s
                if epoch == 5:
                    outcomes[arm].append([(r["correct"], r["n_tokens"]) for r in ordered])
    result = contrasts(outcomes)
    result.update(summaries=stats, build=[read(run / "data" / f"summary{s}.json") for s in SEEDS])
    es.write_atomic(run / "guard_dev.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Paired dev accuracy differences", {k: v["accuracy_pp"] for k, v in result["guarded_minus"].items()})


if __name__ == "__main__":
    action, root, run = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if action in ("build", "verify"):
        build(root, run, action == "verify")
    elif action == "compare":
        compare(root, run)
    else:
        raise SystemExit("Expected build, verify or compare")
