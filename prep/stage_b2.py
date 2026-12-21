"""Replay B_1, build 80/90% arms and the number-protected random control, compare dev only."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_b1 as b
from stage_b1 import bs, read, require, save
from stage_b1_compare import BASE, FULL, ANSWER, checked, es

SOURCE = "stage_b1_12735355"
METHODS = ("greedy", "random", "surprisal")
LEVELS = (70, 80, 90)
PROTECTED = "number_random_70"
NEW = tuple(f"{m}_{p}" for p in LEVELS[1:] for m in METHODS) + (PROTECTED,)


def digits(text):
    return "".join(re.findall("[0-9]", text))


def select(ex, rec, qtok, mtok):
    """Use the same deletion orders at every level. Only the 70% control filters the random order."""
    n, full = ex["n"], ex["full_count"]
    require(len(rec["logprobs"]) == n == len(ex["reason"]), "missing scores")
    orders = dict(greedy=b.greedy_order(ex, rec), random=bs.random_order(ex["idx"], n),
                  surprisal=b.surprisal_order(rec["logprobs"]))
    protected = {i for i, token in enumerate(ex["reason"]) if digits(qtok.decode([token]))}
    orders["number_random"] = [i for i in orders["random"] if i not in protected]

    def count(texts):
        return [len(ids) for ids in mtok(texts, add_special_tokens=False)["input_ids"]]

    curves = {m: bs.count_curve(ex["reason"], order, qtok.batch_decode, count)
              for m, order in orders.items()}
    g = curves["greedy"]
    require(all(c[0] == full for c in curves.values()) and
            (len(orders["greedy"]) == n or g[-1] == ex["target"] == bs.floor_pct(full, 70)),
            f"incomplete path {ex['key']}")
    rises = lambda c: sum(a < z for a, z in zip(c, c[1:]))
    sel = dict(idx=ex["idx"], key=ex["key"], cuts={}, protected_tokens=len(protected),
               greedy_rises=rises(g), random_rises=rises(curves["random"]))
    rows = {}
    for p in LEVELS:
        target = bs.floor_pct(full, p)
        realized = g[bs.nearest(g, target)]
        for method in orders:
            if method == "number_random" and p != 70:
                continue
            label = f"{method}_{p}"
            counts = curves[method]
            match = target if method == "greedy" else realized
            cut = bs.nearest(counts, match)
            if p > 70:
                require(cut <= sel["cuts"][f"{method}_{p-10}"]["deleted"], "non-nested cuts")
            row = bs.make_row(ex, label, orders[method], cut, match, counts[cut], full, qtok.decode, count,
                              lambda q, r, a: bs.render_stats(mtok, q, r, a),
                              lambda q, t: b.boundary_problems(mtok, "mistral", b.GSM8K_SYSTEM, q, t))
            require(not row["boundary_problems"], f"{label} {ex['key']} boundary")
            if label == PROTECTED:
                require(digits(row["target"][:row["reasoning_chars"]]) == digits(ex["response_reason"]),
                        f"lost digits {ex['key']}")
                require(min(counts) <= match, f"protected budget unreachable {ex['key']}")
            rows[label] = row
            sel["cuts"][label] = dict(deleted=cut, kept=counts[cut], matched_to=match)
    return rows, sel


def build(root, run, verify):
    from transformers import AutoTokenizer
    src = root / SOURCE
    states, sha = b.load(src)
    qtok = AutoTokenizer.from_pretrained(root / "models" / bs.QWEN, local_files_only=True)
    mtok = b.student(root)
    old = {c: b.indexed(src / f"data/conditions/{c}.jsonl", b.N) for c in b.CONDITIONS}
    states.sort(key=lambda x: x["idx"])
    plan, _ = b.train_sft.update_plan([x["key"] for x in states], 5, 28, 0)
    require(len(plan) == 183 and plan == read(root / b.PREVIOUS / "train/full_n1024_s0/plan.json"),
            "training order mismatch")
    rows, selection = {c: [] for c in NEW}, []
    for ex in states:
        rec = read(src / f"shard{ex['shard']}/{ex['key']}.json")
        require(rec["done"] and rec["states_sha"] == sha and rec["key"] == ex["key"] and rec["n"] == ex["n"],
                f"invalid record {ex['key']}")
        r, s = select(ex, rec, qtok, mtok)
        for c in b.CONDITIONS:
            require(r[c] == old[c][ex["idx"]], f"B_1 replay mismatch {c} {ex['key']}")
        for c in NEW:
            rows[c].append(r[c])
        selection.append(s)
        if len(selection) % 128 == 0:
            print("replayed", len(selection), flush=True)
    require(len({s["idx"] for s in selection}) == len(selection) == b.N, "invalid training IDs")
    summary = bs.summarize(rows, selection)
    files = bs.outputs(rows, selection, summary, dict(source=SOURCE, states_sha=sha, seed=bs.RANDOM_SEED,
                       conditions=NEW, protected="Qwen tokens containing ASCII digits in reasoning only"))
    out = run / "data"
    if verify:
        for name, blob in files.items():
            require((out / name).read_bytes() == blob, f"tokenizer environment mismatch {name}")
        print("VERIFIED both environments and all 70% controls")
    else:
        tmp = run / "data.partial"
        tmp.mkdir()
        (tmp / "conditions").mkdir()
        for name, blob in files.items():
            (tmp / name).write_bytes(blob)
        tmp.rename(out)
    print(json.dumps(summary, indent=1))


def label(c, e=5):
    return f"{c}_n1024_s0_e{e}"


def compare(root, run):
    arms = b.CONDITIONS + NEW
    models = ("full", "answer") + arms
    path = run / "eval"
    checked(path, [BASE] + [label(c, e) for c in models for e in range(1, 6)])
    pairs = [f"{FULL}:{ANSWER}", f"{FULL}:{BASE}"]
    for p in LEVELS:
        a = label(f"greedy_{p}")
        pairs += [f"{a}:{x}" for x in (label(f"random_{p}"), label(f"surprisal_{p}"), FULL, BASE, ANSWER)]
        if p > 70:
            pairs.extend(f"{label(f'{m}_{p}')}:{label(f'{m}_{p-10}')}" for m in METHODS)
    pairs += [f"{label('greedy_70')}:{label(PROTECTED)}", f"{label(PROTECTED)}:{label('random_70')}",
              f"{label(PROTECTED)}:{FULL}", f"{label(PROTECTED)}:{BASE}"]
    out = run / "stage_b2.json"
    es.compare(path, out, pairs, [])
    report = read(out)
    acc = {k: v["accuracy"] for k, v in report["summaries"].items()}
    require(report["pairs"][f"{FULL}:{ANSWER}"]["lo"] > 0, "Stage A gap lost")
    e5 = {c: acc[label(c)] for c in models}
    e5[BASE] = acc[BASE]
    gain = {c: (e5[c] - e5["answer"]) / (e5["full"] - e5["answer"]) for c in arms}
    best = {c: max(range(1, 6), key=lambda e: acc[label(c, e)]) for c in models}
    retention = {c: read(root / SOURCE / "data/summary.json")["conditions"][c] for c in b.CONDITIONS}
    retention.update({c: read(run / "data/summary.json")["conditions"][c] for c in NEW})
    report.update(design="1024 train, seed 0, 183 updates, paired dev only, epoch 5 primary",
                  accuracy_e5=e5, gain_retained=gain, retention=retention,
                  best_dev_descriptive={c: dict(epoch=e, accuracy=acc[label(c, e)]) for c, e in best.items()})
    save(out, report)
    print("ACCURACY", e5, "GAIN", gain, "BEST DEV", report["best_dev_descriptive"])


if __name__ == "__main__":
    phase, root, run = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if phase == "compare":
        compare(root, run)
    else:
        require(phase in ("build", "verify"), "unknown phase")
        build(root, run, phase == "verify")
