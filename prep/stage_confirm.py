"""Repeat teacher choice, protection mask and training order for two independent seeds."""
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage_c2 import (SOURCE, b, bs, checked, es, old_order, paths, publish, read, require, save, select)
from bench_prune import fingerprint
import teacher_sample as teacher

SEEDS = (1, 2)
ARMS = ("greedy_70", "math_random_70", "greedy_50", "math_random_50")
SHARDS = 8
TEACHER = "teacher/qwen2.5-7b-instruct_train_n10_t0.7"


def choose(q, eligible, seed):
    return random.Random(f"{teacher.SELECT_SEED + seed}:{q['qhash']}").choice(eligible)


def balance(work):
    groups, costs = [[] for _ in range(SHARDS)], [0.0] * SHARDS
    for key in sorted(work, key=lambda k: (-work[k]["n"], k)):
        j = min(range(SHARDS), key=costs.__getitem__)
        groups[j].append(key)
        costs[j] += work[key]["n"] ** 2.75
    return groups, costs


def prepare(root, run):
    from prune_calib import tokenizer
    from prune_parity_vllm import build as split
    qt, marker = tokenizer(root)
    mt = b.student(root)
    source = root / TEACHER
    caps = read(source / "select_summary.json")["caps"]
    states, sha = b.load(root / SOURCE)
    old = {ex["idx"]: ex for ex in states}
    choices, work = {str(s): [] for s in SEEDS}, {}
    counts = []
    for j in range(7):
        for i, q in b.indexed(teacher.chunk_path(source, j), min(1000, teacher.N_TRAIN-1000*j)).items():
            if i not in old:
                continue
            ref = old[i]
            require(q["question"] == ref["question"] and q["gold"] == ref["gold"] and
                    teacher.qhash(q["question"]) == q["qhash"], "training ID drift")
            eligible = []
            for k, sample in enumerate(q["samples"]):
                if not sample["correct"] or sample["finish"] == "length":
                    continue
                n = sample["reason_end"]
                reason, answer = sample["text"][:n], sample["text"][n:]
                if (n >= teacher.MIN_REASON_CHARS and
                    len(qt.encode(reason, add_special_tokens=False)) <= caps["reason_tokens"] and
                    len(qt.encode(answer, add_special_tokens=False)) <= caps["answer_tokens"]):
                    eligible.append(k)
            # Question length already passed the frozen cap for this exact set of IDs.
            require(eligible and teacher.choose(q) in eligible, f"seed 0 missing {i}")
            counts.append(len(eligible))
            for seed in SEEDS:
                k = choose(q, eligible, seed)
                sample = q["samples"][k]
                text, n = sample["text"], sample["reason_end"]
                key = fingerprint([i, text, n])
                if text == ref["response_reason"] + ref["response_answer"] and n == len(ref["response_reason"]):
                    key = ref["key"]
                elif key not in work:
                    reason, answer = text[:n], text[n:]
                    seq, (pre, tokens, post) = split(qt, marker, dict(question=q["question"], reasoning=reason,
                                                                     answer=answer))
                    require(pre and post and all(seq.count(t) == 1 for t in marker.values()) and
                            qt.decode(tokens) == reason, f"split {i}")
                    full = len(mt.encode(reason, add_special_tokens=False))
                    work[key] = dict(idx=i, key=key, pre=pre, reason=tokens, post=post, n=len(tokens),
                                     question=q["question"], gold=q["gold"], response_reason=reason,
                                     response_answer=answer, full_count=full, target=bs.floor_pct(full, 50))
                choices[str(seed)].append(dict(idx=i, sample=k, trace=key, eligible=len(eligible)))
    for seed, rows in choices.items():
        rows.sort(key=lambda r: r["idx"])
        require([r["idx"] for r in rows] == sorted(old) and len(rows) == b.N, "unpaired subset")
        plan, _ = b.train_sft.update_plan([old[r["idx"]]["key"] for r in rows], 5, 28, int(seed))
        require(len(plan) == 183, "update count")
        (run / f"plan{seed}.json").write_text(json.dumps(plan) + "\n")
    groups, costs = balance(work)
    require(all(groups), "empty shard")
    info = dict(source_sha=sha, choices=choices, work=work, groups=groups, costs=costs, caps=caps)
    info["sha"] = fingerprint(info)
    save(run / "states.json", info)
    print("UNIQUE NEW PATHS", len(work), "eligible range", min(counts), max(counts),
          "shards", list(map(len, groups)), "costs", costs)


def load(run):
    info = read(run / "states.json")
    sha = info.pop("sha")
    require(fingerprint(info) == sha, "confirmation states changed")
    return info, sha


def prune(root, run, j):
    import prune_greedy as pg
    from transformers import AutoTokenizer
    info, sha = load(run)
    qt = AutoTokenizer.from_pretrained(root / "models" / bs.QWEN, local_files_only=True)
    mt = b.student(root)
    model = b.torch_model(root, False)
    keys = info["groups"][j]
    dst = run / f"shard{j}"
    dst.mkdir()
    for count, key in enumerate(keys, 1):
        ex = info["work"][key]
        rec = pg.new_record(ex, None, n_del=ex["n"]-1)
        rec.update(states_sha=sha, job=os.environ["SLURM_JOB_ID"])

        def reached(path):
            text = qt.decode(bs.kept_ids(ex["reason"], path, len(path)))
            return len(mt.encode(text, add_special_tokens=False)) == ex["target"]

        if not pg.run(model, ex, rec, deadline=float(os.environ["DEADLINE"]),
                      save_to=dst / (key + ".json"), reached=reached):
            raise SystemExit(f"deadline {key}, saved {len(rec['path'])} steps")
        print("SAVED", count, len(keys), key, len(rec["path"]), round(sum(rec["seconds"]), 2), flush=True)
    save(dst / "complete.json", dict(sha=sha, keys=keys))


def build(root, run, verify):
    from transformers import AutoTokenizer
    info, sha = load(run)
    states, source_sha = b.load(root / SOURCE)
    require(source_sha == info["source_sha"], "source drift")
    source = {x["idx"]: x for x in states}
    files = paths(root, source_sha)
    qt = AutoTokenizer.from_pretrained(root / "models" / bs.QWEN, local_files_only=True)
    mt = b.student(root)
    records = {}
    for j, keys in enumerate(info["groups"]):
        folder = run / f"shard{j}"
        require(read(folder / "complete.json") == dict(sha=sha, keys=keys), "bad completion record")
        records.update({k: folder / (k + ".json") for k in keys})
    require(records.keys() == info["work"].keys(), "missing paths")
    for seed in SEEDS:
        selections, rows = [], {k: [] for k in ARMS}
        dest = run / f"s{seed}"
        if not verify:
            dest.mkdir()
        for choice in info["choices"][str(seed)]:
            key, i = choice["trace"], choice["idx"]
            ref = source[i]
            if key == ref["key"]:
                ex, order = ref, old_order(root, files, ref, source_sha)
            else:
                ex = info["work"][key]
                rec = read(records[key])
                require(rec["states_sha"] == sha and rec["done"] and rec["key"] == key and
                        rec["n"] == ex["n"] and ex["idx"] == i, "wrong trace")
                order = b.greedy_order(ex, rec)
                ex = dict(ex, key=ref["key"])
            data, sel = select(ex, order, qt, mt, seed=seed, levels=(70, 50), uniform=False)
            selections.append(dict(sel, choice=choice))
            for k in rows:
                rows[k].append(data[k])
        publish(dest, rows, selections, dict(states_sha=sha, seed=seed, random_seed=bs.RANDOM_SEED+seed,
                                            teacher_seed=teacher.SELECT_SEED+seed, conditions=ARMS), verify)


def label(arm, seed, epoch=5):
    return f"{arm}_n1024_s{seed}_e{epoch}"


def compare(run):
    ev, out = run / "eval", run / "stage_confirm.json"
    contrasts = (("greedy_70", "math_random_70"), ("greedy_50", "math_random_50"),
                 ("greedy_70", "greedy_50"), ("math_random_70", "math_random_50"))
    seeds = (0,) + SEEDS
    labels = [label(k, s, e) for s in seeds for k in ARMS for e in range(1, 6)]
    require({f.stem for f in ev.glob("*.jsonl")} == set(labels), "unexpected eval set")
    checked(ev, labels)
    pairs = [f"{label(a,s)}:{label(x,s)}" for s in seeds for a, x in contrasts]
    es.compare(ev, out, pairs, [])
    report = read(out)
    report["design"] = "paired dev by seed, epoch 5 primary, independently redrawn eligible traces and masks"
    report["by_seed"] = {str(s): {k: [report["summaries"][label(k, s, e)]["accuracy"] for e in range(1, 6)]
                                  for k in ARMS} for s in seeds}
    save(out, report)
    print("ACCURACY", report["by_seed"])


if __name__ == "__main__":
    task, root, run = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if task == "prepare":
        prepare(root, run)
    elif task == "prune":
        prune(root, run, int(sys.argv[4]))
    elif task == "compare":
        compare(run)
    else:
        require(task in ("build", "verify"), "unknown task")
        build(root, run, task == "verify")
