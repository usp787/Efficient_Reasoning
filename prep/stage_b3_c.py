"""Mechanism controls at 70% and sparse JOINT continuation on the frozen B_1 subset."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage_b2 import SOURCE, PROTECTED, b, bs, checked, digits, es, label, read, require, save, BASE

B2 = "stage_b2_12769593"
MATH, SURP, MATCH = B3 = ("math_random_70", "number_surprisal_70", "matched_random_70")
LEVELS = (50, 30, 10)
C = tuple(f"{m}_{p}" for p in LEVELS for m in ("greedy", "random"))
ARMS = {"b3": B3, "c": C}
# Operators in individually decoded Qwen tokens. Decimal separators are deliberately unrestricted.
OPERATORS = "+-*/=%^×÷−"
SHARDS = 4


def source_record(root, ex, sha):
    rec = read(root / SOURCE / f"shard{ex['shard']}" / (ex["key"] + ".json"))
    require(rec["done"] and rec["key"] == ex["key"] and rec["states_sha"] == sha
            and rec["n"] == ex["n"] == len(ex["reason"]) == len(rec["logprobs"]), "bad B_1 state")
    return rec


def prepare(root, run):
    """Balance unfinished paths by remaining length. Keep the old paths immutable."""
    states, sha = b.load(root / SOURCE)
    pending, complete = [], []
    for ex in states:
        rec = source_record(root, ex, sha)
        order = b.greedy_order(ex, rec)
        if len(order) == ex["n"]:
            complete.append(ex["key"])
        else:
            n = ex["n"] - len(order)
            pending.append((n ** 2 * (n + len(ex["pre"]) + len(ex["post"])), ex["key"]))
    groups, costs = [[] for _ in range(SHARDS)], [0] * SHARDS
    for cost, key in sorted(pending, reverse=True):
        j = min(range(SHARDS), key=costs.__getitem__)
        groups[j].append(key)
        costs[j] += cost
    require(len(complete) == 352 and len(pending) == 672 and len(states) == b.N, "unexpected B_1 coverage")
    save(run / "shards.json", dict(states_sha=sha, complete=complete, groups=groups, costs=costs))
    print("Complete", len(complete), "to extend", list(map(len, groups)), "costs", costs)


def extend(ex, rec, job):
    require(len(b.greedy_order(ex, rec)) < ex["n"] and rec["done"], "expected partial B_1 path")
    return dict(rec, prefix_steps=len(rec["path"]), prefix_job=rec["job"], job=job,
                n_del=ex["n"] - 1, done=False)


def prune(root, run, shard):
    import prune_greedy as pg
    states, sha = b.load(root / SOURCE)
    lookup = {ex["key"]: ex for ex in states}
    plan = read(run / "shards.json")
    require(plan["states_sha"] == sha, "changed states")
    keys = plan["groups"][shard]
    dst = run / f"shard{shard}"
    dst.mkdir()
    model = b.torch_model(root, False)
    for j, key in enumerate(keys, 1):
        ex = lookup[key]
        rec = extend(ex, source_record(root, ex, sha), os.environ["SLURM_JOB_ID"])
        path = dst / (key + ".json")
        if not pg.run(model, ex, rec, deadline=float(os.environ["DEADLINE"]), save_to=path):
            raise SystemExit(f"deadline at {path}, saved {len(rec['path'])}/{rec['n_del']}")
        print("SAVED", j, len(keys), key, "new steps", len(rec["path"]) - rec["prefix_steps"],
              "seconds", round(sum(rec["seconds"][rec["prefix_steps"]:]), 2), flush=True)
    save(dst / "complete.json", dict(keys=keys, states_sha=sha))


def continued_order(ex, old, new):
    require(new["key"] == old["key"] and new["states_sha"] == old["states_sha"] and new["done"]
            and new["n"] == ex["n"] and new["n_del"] == ex["n"] - 1
            and new["path"][:len(old["path"])] == old["path"], f"invalid continuation {ex['key']}")
    return b.greedy_order(ex, new)


def digit_deletions(order, weights, count):
    """First subset in the fixed random order removing exactly count ASCII digit characters."""
    choices = {0: []}
    for i in order:
        if not weights[i]:
            continue
        for k, prefix in list(choices.items()):
            total = k + weights[i]
            if total <= count and total not in choices:
                choices[total] = prefix + [i]
        if count in choices:
            break
    require(count in choices, "unreachable digit count")
    return choices[count]


def select(stage, ex, rec, order, reference, qt, mt):
    full, reason = ex["full_count"], ex["reason"]
    rand = bs.random_order(ex["idx"], ex["n"])

    def count(texts):
        return [len(ids) for ids in mt(texts, add_special_tokens=False)["input_ids"]]

    def curve(indices):
        return bs.count_curve(reason, indices, qt.batch_decode, count)

    rows = {}
    sel = dict(key=ex["key"], idx=ex["idx"], cuts={}, greedy_rises=0, random_rises=0)

    def cut(name, indices, counts, target, minimum=0):
        m = minimum + bs.nearest(counts[minimum:], target)
        row = bs.make_row(ex, name, indices, m, target, counts[m], full, qt.decode, count,
                          lambda q, r, a: bs.render_stats(mt, q, r, a),
                          lambda q, t: b.boundary_problems(mt, "mistral", b.GSM8K_SYSTEM, q, t))
        require(not row["boundary_problems"], f"{name} {ex['key']} boundary")
        rows[name] = row
        text = row["target"][:row["reasoning_chars"]]
        sel["cuts"][name] = dict(deleted=m, kept=counts[m], matched_to=target, digits=len(digits(text)))
        return text

    target = reference["mistral_reasoning_tokens"]
    original = digits(ex["response_reason"])
    greason = reference["target"][:reference["reasoning_chars"]]
    require(qt.decode(bs.kept_ids(reason, order, reference["qwen_deleted"])) == greason, "B_1 replay")
    if stage == "b3":
        tokens = [qt.decode([t]) for t in reason]
        weights = [len(digits(t)) for t in tokens]
        require(sum(weights) == len(original), "digit tokenization mismatch")
        nd = [i for i in rand if not weights[i]]
        math = [i for i in nd if not any(ch in OPERATORS for ch in tokens[i])]
        surprisal = [i for i in b.surprisal_order(rec["logprobs"]) if not weights[i]]
        drop = digit_deletions(rand, weights, len(original) - len(digits(greason)))
        for name, indices, minimum in ((MATH, math, 0), (SURP, surprisal, 0), (MATCH, drop + nd, len(drop))):
            counts = curve(indices)
            require(counts[0] == full and min(counts[minimum:]) <= target <= max(counts[minimum:]),
                    f"{name} infeasible length {ex['key']}")
            text = cut(name, indices, counts, target, minimum)
            if name == MATCH:
                require(len(digits(text)) == len(digits(greason)), "digit count not matched")
            else:
                require(digits(text) == original, "digit loss")
            sel["cuts"][name]["order"] = indices
        sel.update(original_digits=len(original), greedy_digits=len(digits(greason)))
    else:
        require(sorted(order) == list(range(ex["n"])), "incomplete C path")
        g, r = curve(order), curve(rand)
        require(g[0] == r[0] == full and g[-1] == r[-1] == 0, "bad endpoints")
        rises = lambda c: sum(u < v for u, v in zip(c, c[1:]))
        sel.update(greedy_rises=rises(g), random_rises=rises(r))
        for p in (70,) + LEVELS:
            cut(f"greedy_{p}", order, g, bs.floor_pct(full, p))
            cut(f"random_{p}", rand, r, sel["cuts"][f"greedy_{p}"]["kept"])
        for m in ("greedy", "random"):
            cuts = [sel["cuts"][f"{m}_{p}"]["deleted"] for p in (70,) + LEVELS]
            require(cuts == sorted(cuts), "non-nested sparse levels")
    return rows, sel


def build(stage, root, run, verify):
    from transformers import AutoTokenizer
    states, sha = b.load(root / SOURCE)
    qt = AutoTokenizer.from_pretrained(root / "models" / bs.QWEN, local_files_only=True)
    mt = b.student(root)
    old = {c: b.indexed(root / SOURCE / f"data/conditions/{c}.jsonl", b.N)
           for c in ("greedy_70", "random_70")}
    states.sort(key=lambda x: x["idx"])
    plan, _ = b.train_sft.update_plan([x["key"] for x in states], 5, 28, 0)
    require(len(plan) == 183 and plan == read(root / b.PREVIOUS / "train/full_n1024_s0/plan.json"),
            "changed training plan")
    paths = {}
    if stage == "c":
        shards = read(run / "shards.json")
        for j, keys in enumerate(shards["groups"]):
            folder = run / f"shard{j}"
            require(read(folder / "complete.json") == dict(keys=keys, states_sha=sha), "invalid shard")
            paths.update({k: folder / f"{k}.json" for k in keys})
        require(len(paths) == 672, "missing continuation")
    rows, selection = {c: [] for c in ARMS[stage]}, []
    for ex in states:
        key, i = ex["key"], ex["idx"]
        rec = source_record(root, ex, sha)
        order = continued_order(ex, rec, read(paths[key])) if key in paths else b.greedy_order(ex, rec)
        data, sel = select(stage, ex, rec, order, old["greedy_70"][i], qt, mt)
        if stage == "c":
            for c in old:
                require(data[c] == old[c][i], f"changed 70% cut {key} {c}")
        for c in rows:
            rows[c].append(data[c])
        selection.append(sel)
        if len(selection) % 128 == 0:
            print("processed", len(selection), flush=True)
    require(len({s["idx"] for s in selection}) == len(selection) == b.N, "unexpected IDs")
    summary = bs.summarize(rows, selection)
    if stage == "b3":
        summary.pop("_curves")
    inputs = dict(source=SOURCE, states_sha=sha, stage=stage, random_seed=bs.RANDOM_SEED, conditions=ARMS[stage])
    files = bs.outputs(rows, selection, summary, inputs)
    out = run / "data"
    if verify:
        for name, blob in files.items():
            require((out / name).read_bytes() == blob, f"tokenizer mismatch {name}")
        print("VERIFIED both environments", stage)
    else:
        tmp = run / "data.partial"
        tmp.mkdir()
        (tmp / "conditions").mkdir()
        for name, blob in files.items():
            (tmp / name).write_bytes(blob)
        tmp.rename(out)
    print(json.dumps(summary, indent=1))


def pairs(stage):
    contrasts = [(c, x) for c in ARMS[stage] for x in ("full", "answer", BASE)]
    if stage == "b3":
        contrasts += [("greedy_70", c) for c in B3]
        contrasts += [(MATH, PROTECTED), (SURP, "surprisal_70"), (SURP, PROTECTED),
                      (MATCH, "random_70"), (PROTECTED, MATCH), (MATH, "random_70")]
    else:
        contrasts += [(f"greedy_{p}", f"random_{p}") for p in LEVELS]
        for m in ("greedy", "random"):
            contrasts += [(f"{m}_{hi}", f"{m}_{lo}") for hi, lo in zip((70,) + LEVELS, LEVELS)]
    return [f"{label(a)}:{label(x) if x != BASE else BASE}" for a, x in contrasts]


def compare(stage, root, run):
    old = read(root / B2 / "stage_b2.json")
    models = tuple(c for c in old["accuracy_e5"] if c != BASE) + ARMS[stage]
    labels = [BASE] + [label(c, e) for c in models for e in range(1, 6)]
    path = run / "eval"
    require(set(x.stem for x in path.glob("*.jsonl")) == set(labels), "unexpected dev files")
    checked(path, labels)
    out = run / f"stage_{stage}.json"
    es.compare(path, out, pairs(stage), [])
    report = read(out)
    acc = {k: s["accuracy"] for k, s in report["summaries"].items()}
    e5 = {c: acc[label(c)] for c in models}
    e5[BASE] = acc[BASE]
    require(all(e5[c] == v for c, v in old["accuracy_e5"].items()), "changed baseline")
    gap = e5["full"] - e5["answer"]
    require(gap > 0, "invalid reasoning gain")
    gain = {c: (e5[c] - e5["answer"]) / gap for c in models}
    best = {c: max(range(1, 6), key=lambda e: acc[label(c, e)]) for c in models}
    retention = dict(old["retention"])
    summary = read(run / "data/summary.json")["conditions"]
    retention.update({c: summary[c] for c in ARMS[stage]})
    report.update(design=old["design"], accuracy_e5=e5, gain_retained=gain, retention=retention,
                  best_dev_descriptive={c: dict(epoch=e, accuracy=acc[label(c, e)]) for c, e in best.items()})
    save(out, report)
    print("ACCURACY", e5, "GAIN", gain, "BEST DEV", report["best_dev_descriptive"])


if __name__ == "__main__":
    stage, phase, root, run = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    require(stage in ARMS, "invalid stage")
    if phase == "prepare" and stage == "c":
        prepare(root, run)
    elif phase == "prune" and stage == "c":
        prune(root, run, int(sys.argv[5]))
    elif phase == "compare":
        compare(stage, root, run)
    else:
        require(phase in ("build", "verify"), "invalid phase")
        build(stage, root, run, phase == "verify")
