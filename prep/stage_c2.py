"""Stage C midpoints, protected random at 50%, and the full-context loss control."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage_b3_c import (BASE, SOURCE, OPERATORS, b, bs, checked, continued_order,
                        digits, es, label, read, require, save, source_record)
import stage_mask

C = "stage_c_12819251"
B3 = "stage_b3_12819248"
LEVELS = (70, 60, 50, 30, 20, 10)
MATH = ("math_random_70", "math_random_50")
MASKS = ("masked_greedy_70", "masked_greedy_50")
ARMS = ("greedy_60", "random_60", MATH[1], "greedy_20", "random_20") + MASKS
REPLAY = {**{f"{m}_70": SOURCE for m in ("greedy", "random")}, MATH[0]: B3,
          **{f"{m}_{p}": C for p in (50, 30, 10) for m in ("greedy", "random")}}


def paths(root, sha):
    plan = read(root / C / "shards.json")
    require(plan["states_sha"] == sha, "wrong C source")
    files = {k: root / C / f"shard{j}/{k}.json" for j, keys in enumerate(plan["groups"]) for k in keys}
    require(len(files) == 672, "incomplete C continuations")
    return files


def old_order(root, files, ex, sha):
    rec = source_record(root, ex, sha)
    if ex["key"] in files:
        return continued_order(ex, rec, read(files[ex["key"]]))
    return b.greedy_order(ex, rec)


def select(ex, order, qt, mt, seed=0, levels=LEVELS, uniform=True):
    """Use the same random permutation for uniform and protected cuts at every level."""
    reason, full = ex["reason"], ex["full_count"]
    require(len(set(order)) == len(order) and set(order) <= set(range(ex["n"])), "invalid JOINT order")
    rand = bs.random_order(ex["idx"], ex["n"], bs.RANDOM_SEED + seed)
    tokens = [qt.decode([t]) for t in reason]
    math = [i for i in rand if not digits(tokens[i]) and not any(c in OPERATORS for c in tokens[i])]
    orders = dict(greedy=order, math_random=math)
    if uniform:
        orders["random"] = rand
    rows = {}
    selection = dict(key=ex["key"], idx=ex["idx"], cuts={})

    def count(texts):
        return [len(x) for x in mt(texts, add_special_tokens=False)["input_ids"]]

    for method, indices in orders.items():
        curve = bs.count_curve(reason, indices, qt.batch_decode, count)
        require(curve[0] == full, "different full length")
        if method == "greedy" and len(order) < ex["n"]:
            require(curve[-1] == bs.floor_pct(full, min(levels)), "incomplete early stop")
        prev = 0
        for p in levels:
            if method == "math_random" and p not in (70, 50):
                continue
            target = (bs.floor_pct(full, p) if method == "greedy"
                      else rows[f"greedy_{p}"]["mistral_reasoning_tokens"])
            m = bs.nearest(curve, target)
            require(m >= prev, "non-nested cut")
            prev = m
            name = f"{method}_{p}"
            row = bs.make_row(ex, name, indices, m, target, curve[m], full, qt.decode, count,
                              lambda q, r, a: bs.render_stats(mt, q, r, a),
                              lambda q, t: b.boundary_problems(mt, "mistral", b.GSM8K_SYSTEM, q, t))
            require(not row["boundary_problems"], f"boundary {name} {ex['key']}")
            text = row["target"][:row["reasoning_chars"]]
            if method == "math_random":
                require(digits(text) == digits(ex["response_reason"]), "lost digits")
            rows[name] = row
            selection["cuts"][name] = dict(deleted=m, kept=curve[m], matched_to=target,
                                            digits=len(digits(text)), below_minimum=target < min(curve))
    return rows, selection


def publish(run, rows, selection, inputs, verify):
    physical = {k: v for k, v in rows.items() if k not in MASKS}
    summary = bs.summarize(physical, [])
    summary.pop("_curves")
    for k in rows:
        if k in MASKS:
            summary[k] = stage_mask.stats(rows[k])
        else:
            summary[k]["below_minimum"] = sum(s["cuts"][k]["below_minimum"] for s in selection)
    files = bs.outputs(rows, selection, summary, inputs)
    out = run / "data"
    if verify:
        for name, blob in files.items():
            require((out / name).read_bytes() == blob, f"tokenizer mismatch {name}")
        print("VERIFIED both environments", run)
    else:
        tmp = run / "data.partial"
        tmp.mkdir()
        (tmp / "conditions").mkdir()
        for name, blob in files.items():
            (tmp / name).write_bytes(blob)
        tmp.rename(out)
    print(json.dumps(summary, indent=1))


def build(root, run, verify):
    from transformers import AutoTokenizer
    states, sha = b.load(root / SOURCE)
    files = paths(root, sha)
    qt = AutoTokenizer.from_pretrained(root / "models" / bs.QWEN, local_files_only=True)
    mt = b.student(root)
    old = {k: b.indexed(root / src / f"data/conditions/{k}.jsonl", b.N) for k, src in REPLAY.items()}
    full = b.indexed(root / b.SCALE / "conditions/full_n1024.jsonl", b.N)
    states.sort(key=lambda x: x["idx"])
    plan, _ = b.train_sft.update_plan([x["key"] for x in states], 5, 28, 0)
    require(len(plan) == 183 and plan == read(root / b.PREVIOUS / "train/full_n1024_s0/plan.json"),
            "changed training plan")
    rows, selections = {k: [] for k in ARMS}, []
    for ex in states:
        i = ex["idx"]
        order = old_order(root, files, ex, sha)
        require(len(order) == ex["n"], "incomplete Stage C path")
        data, sel = select(ex, order, qt, mt)
        for k in old:
            require(data[k] == old[k][i], f"replay failed {k} {i}")
        for p in (70, 50):
            data[f"masked_greedy_{p}"] = stage_mask.make_mask(ex, full[i], order, data[f"greedy_{p}"], qt, mt, p)
        for k in rows:
            rows[k].append(data[k])
        selections.append(sel)
        if len(selections) % 128 == 0:
            print("processed", len(selections), flush=True)
    require(len(set(s["idx"] for s in selections)) == len(selections) == b.N, "missing IDs")
    publish(run, rows, selections, dict(states_sha=sha, random_seed=bs.RANDOM_SEED,
                                       replay=list(REPLAY), conditions=ARMS), verify)


def contrasts():
    pairs = [(a, x) for a in ARMS for x in ("full", "answer", BASE)]
    pairs += [(f"greedy_{p}", f"random_{p}") for p in (60, 20)]
    for m in ("greedy", "random"):
        pairs.extend((f"{m}_{i}", f"{m}_{j}") for i, j in ((70, 60), (60, 50), (30, 20), (20, 10)))
    pairs.extend([("greedy_50", MATH[1]), (MATH[1], "random_50"), (MATH[0], MATH[1]),
                  (MASKS[0], "greedy_70"), (MASKS[1], "greedy_50"), MASKS])
    return [f"{label(a)}:{label(x) if x != BASE else BASE}" for a, x in pairs]


def compare(root, run):
    c, b3 = read(root / C / "stage_c.json"), read(root / B3 / "stage_b3.json")
    old = dict(c["accuracy_e5"], **{MATH[0]: b3["accuracy_e5"][MATH[0]]})
    models = tuple(k for k in old if k != BASE) + ARMS
    labels = [BASE] + [label(k, e) for k in models for e in range(1, 6)]
    ev, out = run / "eval", run / "stage_c2.json"
    require({f.stem for f in ev.glob("*.jsonl")} == set(labels), "unexpected eval set")
    checked(ev, labels)
    es.compare(ev, out, contrasts(), [])
    report = read(out)
    acc = {k: row["accuracy"] for k, row in report["summaries"].items()}
    e5 = {k: acc[label(k)] for k in models}
    e5[BASE] = acc[BASE]
    require(all(e5[k] == v for k, v in old.items()), "changed baseline")
    best = {k: max(range(1, 6), key=lambda e: acc[label(k, e)]) for k in models}
    gap = e5["full"] - e5["answer"]
    require(gap > 0, "invalid reasoning gain")
    ret = dict(c["retention"], **{MATH[0]: b3["retention"][MATH[0]]})
    ret.update(read(run / "data/summary.json")["conditions"])
    report.update(design=c["design"], accuracy_e5=e5, retention=ret,
                  gain_retained={k: (e5[k]-e5["answer"])/gap for k in models},
                  best_dev_descriptive={k: dict(epoch=e, accuracy=acc[label(k, e)]) for k, e in best.items()})
    save(out, report)
    print("ACCURACY", e5)


if __name__ == "__main__":
    phase, root, run = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if phase == "compare":
        compare(root, run)
    else:
        require(phase in ("build", "verify"), "invalid phase")
        build(root, run, phase == "verify")
