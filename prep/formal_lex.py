"""Independent Formal Lex v1. Build from frozen teacher text before reading any control."""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import formal_lex_gemini as old
from formal_lex_gemini import b, bs, es, sc, read, require, save, LEVELS, SEEDS
from stage_guard import name, train_sft

PRIOR = "formal_lex_gemini_v1"
GUARD = "math_guard_v1"
BOOT_SEED = 20261230
CAP = 192


def examples_for(states, info, seed):
    choices = {r["idx"]: r["trace"] for r in info["choices"].get(str(seed), [])}
    require(len(states) == len({r["idx"] for r in states}) == b.N, "wrong question set")
    if seed:
        require(set(choices) == {r["idx"] for r in states}, "trace choices missing")
    for ref in sorted(states, key=lambda x: x["idx"]):
        key = choices[ref["idx"]] if seed else ref["key"]
        ex = ref if key == ref["key"] else info["work"][key]
        require(all(ex[k] == ref[k] for k in ("idx", "question", "gold")), "unpaired trace")
        yield dict(ex, key=ref["key"])


def independent_cuts(curve):
    """All prefix counts are measured. Retokenization can make the curve nonmonotone."""
    last = 0
    for pct in LEVELS:
        target = bs.floor_pct(curve[0], pct)
        m = bs.nearest(curve, target)
        require(m >= last, "cuts are not nested")
        last = m
        yield pct, target, m


def build(root, run, verify):
    start = time.perf_counter()
    from tokenizers import Tokenizer
    qt = Tokenizer.from_file(str(root / "models" / bs.QWEN / "tokenizer.json"))
    mt = b.student(root)
    states, sha = b.load(root / old.B1)
    info, _ = sc.load(root / old.CONF)
    require(info["source_sha"] == sha, "teacher source changed")
    folder = run / "data"
    if not verify:
        folder.mkdir()
    timing = {"load_seconds": time.perf_counter() - start}
    def counts(texts):
        return [len(x.ids) for x in mt.backend_tokenizer.encode_batch(texts, add_special_tokens=False)]

    def emit(filename, content):
        blob = content.encode("utf-8")
        path = folder / filename
        if verify:
            require(path.read_bytes() == blob, f"tokenizer drift {filename}")
        else:
            with path.open("xb") as f:
                f.write(blob)

    for seed in SEEDS:
        t = time.perf_counter()
        seconds = Counter()
        rows = {p: [] for p in LEVELS}
        audits = {p: Counter() for p in LEVELS}
        for ex in examples_for(states, info, seed):
            tick = time.perf_counter()
            ids = qt.encode(ex["response_reason"], add_special_tokens=False).ids
            require(ids == ex["reason"] and qt.decode(ids) == ex["response_reason"], "teacher token drift")
            order, tiers = old.formal_lex_order(ex, qt.decode, seed)
            seconds["encode_and_order"] += time.perf_counter() - tick
            tick = time.perf_counter()
            curve = bs.count_curve(ids, order, qt.decode_batch, counts)
            require(curve[0] == ex["full_count"], "student token drift")
            cuts = list(independent_cuts(curve))
            seconds["length_matching"] += time.perf_counter() - tick
            for p, target, m in cuts:
                row = bs.make_row(
                    ex, f"formal_lex_{p}", order, m, target, curve[m], curve[0], qt.decode, counts,
                    lambda q, r, a: bs.render_stats(mt, q, r, a),
                    lambda q, text: b.boundary_problems(mt, "mistral", b.GSM8K_SYSTEM, q, text))
                text = row["target"][:row["reasoning_chars"]]
                require(not row["boundary_problems"] and not row["new_replacement_chars"]
                        and row["target"][len(text):] == ex["response_answer"], "invalid training target")
                train_sft.encode(mt, row)
                audits[p].update(old.audit_pruned_text(ex["response_reason"], text))
                audits[p]["touched_tier3"] += any(tiers[j] == 3 for j in order[:m])
                rows[p].append(row)
            if len(rows[50]) % 256 == 0:
                print("processed", seed, len(rows[50]), flush=True)
        plan, _ = train_sft.update_plan([r["key"] for r in rows[50]], 5, 28, seed)
        require(len(plan) == 183, "update plan changed")
        emit(f"plan{seed}.json", json.dumps(plan) + "\n")
        summary = bs.summarize(rows, [])
        summary.pop("_curves")
        for p, group in rows.items():
            summary[p]["lexical_audit"] = audits[p]
            emit(name(seed, f"formal_lex_{p}") + ".jsonl",
                 "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in group))
        emit(f"summary{seed}.json", json.dumps(summary, sort_keys=True) + "\n")
        timing[f"s{seed}"] = dict(seconds, total=time.perf_counter() - t)
        print("verified" if verify else "built", seed, summary, timing[f"s{seed}"], flush=True)
    timing.update(total_seconds=time.perf_counter() - start, node=os.uname().nodename if hasattr(os, "uname")
                  else "local", threads=os.getenv("RAYON_NUM_THREADS"))
    save(run / ("verify_seconds.json" if verify else "build_seconds.json"), timing)


def changes(current, previous):
    require(current.keys() == previous.keys(), "unpaired training IDs")
    changed, targets, delta, lengths = [], 0, [], []
    for idx, row in current.items():
        ref = previous[idx]
        require(all(row[k] == ref[k] for k in ("key", "gold", "question", "mistral_full_tokens"))
                and row["target"][row["reasoning_chars"]:] == ref["target"][ref["reasoning_chars"]:],
                f"changed source or answer {idx}")
        targets += row["matched_to"] != ref["matched_to"]
        if row["target"] != ref["target"]:
            require(row["matched_to"] != ref["matched_to"], f"changed cut at fixed target {idx}")
            changed.append(idx)
        delta.append(abs(row["matched_to"] - ref["matched_to"]))
        lengths.append(abs(row["mistral_reasoning_tokens"] - ref["mistral_reasoning_tokens"]))
    return dict(changed_ids=changed, changed_texts=len(changed), changed_targets=targets,
                target_mae=sum(delta)/len(delta), max_target_gap=max(delta),
                length_mae=sum(lengths)/len(lengths), max_length_gap=max(lengths))


def audit(root, run):
    result = {}
    for seed in SEEDS:
        for p in LEVELS:
            model = name(seed, f"formal_lex_{p}")
            current = b.indexed(run / "data" / (model + ".jsonl"), b.N)
            prev = root / PRIOR / f"s{seed}/data/conditions/{old.ARM_PREFIX}_{p}.jsonl"
            result[model] = changes(current, b.indexed(prev, b.N))
            print(model, "changed texts", result[model]["changed_texts"])
            require(result[model]["changed_texts"] > 0, f"duplicate fit {model}")
    save(run / "changes.json", result)


def verified_eval(folder, tag, dev):
    stats = read(folder / f"{tag}.summary.json")
    by_id = b.indexed(folder / f"{tag}.jsonl", len(dev))
    rows = [by_id[q["idx"]] for q in dev]
    require(stats["label"] == tag and stats["config"] == es.CONFIG
            and all(stats[k] == v for k, v in es.summarize(rows).items())
            and not stats["grader_errors"] and not stats["decode_mismatches"], f"invalid summary {tag}")
    for q, r in zip(dev, rows):
        require(q["qhash"] == r["qhash"] and q["gold"] == r["gold"]
                and r["finish"] in ("stop", "length") and r["truncated"] == (r["finish"] == "length")
                and r["correct"] == (r["parsed"] and r["matched"] and not r["truncated"])
                and 0 < r["n_tokens"] <= es.CONFIG["max_tokens"], f"invalid prediction {tag}/{q['idx']}")
    return stats, [(int(r["correct"]), r["n_tokens"]) for r in rows]


def contrasts(outcomes, draws=10000):
    import numpy as np
    series, means, gaps = {}, {}, {}
    n = len(next(iter(outcomes.values()))[0])
    idx = np.random.default_rng(BOOT_SEED).integers(0, n, (draws, n))
    for arm, records in outcomes.items():
        c, t = np.array(records, dtype=int).transpose(2, 0, 1)
        require(c.shape == (3, n), f"unpaired {arm}")
        series[arm] = dict(accuracy_pp=100*c, tokens=t, correct_by_192_pp=100*c*(t <= CAP),
                           finished_by_192_pp=100*(t <= CAP), charged_192=np.minimum(t, CAP))
        means[arm] = {key: v.mean(axis=1).tolist() for key, v in series[arm].items()}
    for p in LEVELS:
        arm = f"formal_lex_{p}"
        for ref in series:
            if ref == arm or not ref.endswith(f"_{p}"):
                continue
            diff = {}
            for k, v in series[arm].items():
                d = v - series[ref][k]
                x = d.mean(axis=0)
                diff[k] = dict(mean=float(x.mean()), seeds=d.mean(axis=1).tolist(),
                               ci95=np.percentile(x[idx].mean(axis=1), [2.5, 97.5]).tolist())
            gaps[f"{arm}:{ref}"] = diff
    return dict(n=n, draws=draws, bootstrap_seed=BOOT_SEED, per_seed=means, gaps=gaps)


def compare(root, run):
    dev = es.load_dev(root)
    summaries, outcomes = {}, {}
    for p in LEVELS:
        new = f"formal_lex_{p}"
        sources = {new: run, f"greedy_{p}": root / old.REC, f"math_random_{p}": root / old.REC,
                   f"{old.ARM_PREFIX}_{p}": root / PRIOR}
        if p == 50:
            sources["guarded_random_50"] = root / GUARD
        for arm, source in sources.items():
            outcomes[arm] = []
            for seed in SEEDS:
                model = name(seed, arm)
                if arm == new:
                    cfg = read(run / "train" / model / "config.json")
                    require((cfg["condition"], cfg["seed"], cfg["updates"], cfg["examples"]) == (arm, seed, 183, b.N)
                            and cfg["hyperparameters"] == train_sft.HP
                            and cfg["input_sha256"] == bs.file_sha256(run / "data" / f"{model}.jsonl"),
                            f"wrong fit {model}")
                for epoch in range(1, 6):
                    tag = f"{model}_e{epoch}"
                    stats, pairs = verified_eval(source / "eval", tag, dev)
                    if arm == new:
                        require(stats["job"] == cfg["job"] and stats["model"].endswith(f"/{model}/ckpt_e{epoch}"),
                                f"wrong checkpoint {tag}")
                    summaries[tag] = stats
                    if epoch == 5:
                        outcomes[arm].append(pairs)
    result = contrasts(outcomes)
    result.update(primary="formal_lex_50:greedy_50 correct_by_192_pp, epoch 5 dev replay",
                  summaries=summaries, changes=read(run / "changes.json"),
                  build_seconds=read(run / "build_seconds.json"),
                  build=[read(run / "data" / f"summary{s}.json") for s in SEEDS])
    save(run / "formal_lex_dev.json", result)
    print(result["primary"], result["gaps"]["formal_lex_50:greedy_50"]["correct_by_192_pp"])


if __name__ == "__main__":
    action, root, run = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if action in ("build", "verify"):
        build(root, run, action == "verify")
    elif action == "audit":
        audit(root, run)
    elif action == "compare":
        compare(root, run)
    else:
        raise SystemExit("Expected build, verify, audit or compare")
