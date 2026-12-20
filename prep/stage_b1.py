"""Stage B_1. Freeze the scale-v1 1,024, extend JOINT to student 70%, and build matched controls.

The CPU freeze verifies the original 256 pilot paths against both saved 70% conditions.
The four GPU jobs have disjoint outputs. Every new trace stops at the first exact student
count or computes the full order when a count is skipped. Counts need not be monotone.
The merge runs independently in both pinned tokenizer environments. See stage_b1.slurm.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_snapshots as bs
import train_sft
from bench_prune import fingerprint, read, save, torch_model
from chat_format import GSM8K_SYSTEM, boundary_problems

N = 1024
SHARDS = 4
PILOT = 256
SCALE = "sft_data/scale_v1"
PREVIOUS = "sft_runs/scale_v1"
CONDITIONS = ("greedy_70", "random_70", "surprisal_70")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def indexed(path, size):
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    mapping = {r["idx"]: r for r in rows}
    require(len(rows) == len(mapping) == size, f"{path}: wrong count or duplicate ID")
    return mapping


def student(root):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(root / "models" / bs.MISTRAL, local_files_only=True)


def freeze(root, run):
    from prune_calib import tokenizer
    from prune_parity_vllm import build
    from prune_pilot import TEACHER, snake_shards
    qtok, marker = tokenizer(root)
    mtok = student(root)
    split = read(root / SCALE / "subsets.json")
    ids = split["subsets"][str(N)]
    pool = indexed(root / TEACHER / "pool.jsonl", 6659)
    old, sha = bs.load_examples(root / "pilot_prune/pilot256_joint", qtok.decode)
    pilot = {r["idx"]: r for r in old}
    require(set(pilot) == set(split["pilot"]) < set(ids), "pilot mismatch")
    full, answer = [indexed(root / SCALE / "conditions" / f"{c}_n{N}.jsonl", N) for c in ("full", "answer")]
    require(ids == sorted(full) == sorted(answer), "scale-v1 subset mismatch")
    updates, ends = train_sft.update_plan([full[i]["key"] for i in ids], 5, 28, 0)
    require(updates == read(root / PREVIOUS / "train/full_n1024_s0/plan.json") and len(updates) == 183,
            "training order differs from full baseline")
    new, reused = [], []
    for i in ids:
        r = pool[i]
        q, reason, ans = r["question"], r["response_reason"], r["response_answer"]
        require(full[i]["question"] == answer[i]["question"] == q and full[i]["gold"] == answer[i]["gold"] == r["gold"]
                and reason + ans == full[i]["target"] and ans == answer[i]["target"], f"scale targets {i}")
        seq, (pre, tokens, post) = build(qtok, marker, dict(question=q, reasoning=reason, answer=ans))
        n = len(tokens)
        require(pre and post and all(seq.count(t) == 1 for t in marker.values()) and n == r["reason_tokens"]
                and qtok.decode(tokens) == reason, f"Qwen split {i}")
        count = len(mtok.encode(reason, add_special_tokens=False))
        require(count == full[i]["mistral_full_tokens"] and count >= 2, f"Mistral count {i}")
        ex = dict(idx=i, key=f"i{i}", pre=pre, reason=tokens, post=post, n=n, question=q, gold=r["gold"],
                  response_reason=reason, response_answer=ans, full_count=count, target=bs.floor_pct(count, 70),
                  predicted_s=n ** 2.75)
        if i in pilot:
            require(tokens == pilot[i]["reason"] and ans == pilot[i]["response_answer"], f"pilot mismatch {i}")
            ex["pilot_order"] = pilot[i]["order"]
            reused.append(ex)
        else:
            new.append(ex)
    states = snake_shards(new, SHARDS) + snake_shards(reused, SHARDS)
    check_pilot(root, states, qtok, mtok)
    data = dict(states=states, pilot_fingerprint=sha, updates=len(updates), save_steps=list(ends.values()))
    data["sha256"] = fingerprint(data)
    require(not (run / "states.json").exists(), "frozen states already exist")
    save(run / "states.json", data)
    print("FROZEN", data["sha256"], "pilot", len(reused), "new", len(new), "updates", len(updates))
    for j in range(SHARDS):
        mine = [x for x in new if x["shard"] == j]
        print("SHARD", j, len(mine), "cost share", sum(x["predicted_s"] for x in mine) /
              sum(x["predicted_s"] for x in new))


def load(run):
    data = read(run / "states.json")
    sha = data.pop("sha256")
    require(sha == fingerprint(data), "modified states")
    return data["states"], sha


def surprisal_order(scores):
    """Decreasing log probability = increasing surprisal, hence most predictable deleted first."""
    require(all(math.isfinite(v) for v in scores), "non-finite surprisal")
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def logprobs(model, ex):
    import torch
    from bench_torch import target_logprobs
    with torch.inference_mode():
        seq = torch.tensor([ex["pre"] + ex["reason"]], device=model.device)
        p = len(ex["pre"])
        hidden = model.model(input_ids=seq[:, :-1], use_cache=False).last_hidden_state
        return target_logprobs(model, hidden[:, p - 1:], seq[:, p:])[0].tolist()


def prune(root, run, shard):
    import prune_greedy as pg
    from transformers import AutoTokenizer
    states, sha = load(run)
    mine = [x for x in states if x["shard"] == shard]
    require(len(mine) == N // SHARDS, "wrong shard size")
    d = run / f"shard{shard}"
    d.mkdir()
    mtok = student(root)
    qtok = AutoTokenizer.from_pretrained(root / "models" / bs.QWEN, local_files_only=True)
    model = torch_model(root, False)
    deadline = float(os.environ["DEADLINE"])
    for j, ex in enumerate(mine, 1):
        if time.time() >= deadline:
            raise SystemExit(f"deadline before {ex['key']}, saved {j - 1}/{len(mine)}")
        scores = logprobs(model, ex)
        require(len(scores) == ex["n"], "surprisal length")
        surprisal_order(scores)
        f = d / (ex["key"] + ".json")
        rec = pg.new_record(ex, None, n_del=ex["n"] - 1)
        rec.update(states_sha=sha, job=os.environ["SLURM_JOB_ID"], logprobs=scores)
        if "pilot_order" in ex:
            rec.update(done=True, pilot=True, n_del=0)
            save(f, rec)
        else:
            def reached(path):
                text = qtok.decode(bs.kept_ids(ex["reason"], path, len(path)))
                return len(mtok.encode(text, add_special_tokens=False)) == ex["target"]

            if not pg.run(model, ex, rec, deadline=deadline, save_to=f, reached=reached):
                raise SystemExit(f"deadline in {ex['key']}, saved {len(rec['path'])} steps at {f}")
        print("SAVED", j, len(mine), ex["key"], "steps", len(rec["path"]), "seconds", round(sum(rec["seconds"]), 2),
              flush=True)
    save(d / "complete.json", dict(states_sha=sha, examples=len(mine), job=os.environ["SLURM_JOB_ID"]))


def greedy_order(ex, rec):
    n = ex["n"]
    if "pilot_order" in ex:
        require(rec.get("pilot") and not rec["path"], "pilot must be reused")
        return ex["pilot_order"]
    path = rec["path"]
    require(len(set(path)) == len(path) == rec["n_del"] == len(rec["seconds"]) and 0 < len(path) < n
            and set(path) <= set(range(n)), f"bad path {ex['key']}")
    # The last token is forced. Never invent a suffix for an early exact match.
    return path + sorted(set(range(n)) - set(path)) if len(path) == n - 1 else path


def select_rows(ex, order, scores, qtok, mtok):
    """Match the controls to the greedy student's realized length, including when it misses by one."""
    def count(texts):
        return [len(ids) for ids in mtok(texts, add_special_tokens=False)["input_ids"]]

    def curve(indices):
        return bs.count_curve(ex["reason"], indices, qtok.batch_decode, count)

    g = curve(order)
    m = bs.nearest(g, ex["target"])
    require(g[0] == ex["full_count"] and (len(order) == ex["n"] or (m == len(order) and g[m] == ex["target"])),
            f"incomplete or inconsistent early stop {ex['key']}")
    random = bs.random_order(ex["idx"], ex["n"])
    orders = dict(greedy_70=order, random_70=random)
    if scores is not None:
        require(len(scores) == ex["n"], "bad teacher scores")
        orders["surprisal_70"] = surprisal_order(scores)
    rows = {}
    sel = dict(idx=ex["idx"], key=ex["key"], target=ex["target"], realized=g[m],
               greedy_rises=sum(a < b for a, b in zip(g, g[1:])), cuts={})
    for name, indices in orders.items():
        counts = g if name == "greedy_70" else curve(indices)
        target = ex["target"] if name == "greedy_70" else g[m]
        cut = bs.nearest(counts, target)
        if name == "random_70":
            sel["random_rises"] = sum(a < b for a, b in zip(counts, counts[1:]))
        sel["cuts"][name] = dict(deleted=cut, kept=counts[cut], matched_to=target)
        row = bs.make_row(ex, name, indices, cut, target, counts[cut], ex["full_count"], qtok.decode, count,
                          lambda q, r, a: bs.render_stats(mtok, q, r, a),
                          lambda q, t: boundary_problems(mtok, "mistral", GSM8K_SYSTEM, q, t))
        require(not row["boundary_problems"], f"{name} {ex['key']} {row['boundary_problems']}")
        rows[name] = row
    return rows, sel


def check_pilot(root, states, qtok, mtok):
    old = {c: indexed(root / f"sft_data/pilot256_v1/conditions/{c}.jsonl", PILOT) for c in CONDITIONS[:2]}
    for ex in states:
        if "pilot_order" in ex:
            rows, _ = select_rows(ex, ex["pilot_order"], None, qtok, mtok)
            for c, row in rows.items():
                require(row == old[c][ex["idx"]], f"pilot {c} mismatch {ex['key']}")
    print("PILOT 256 greedy and random snapshots reproduced", flush=True)


def merge(root, run):
    from transformers import AutoTokenizer
    states, sha = load(run)
    qtok = AutoTokenizer.from_pretrained(root / "models" / bs.QWEN, local_files_only=True)
    mtok = student(root)
    rows, selection = {c: [] for c in CONDITIONS}, []
    for j in range(SHARDS):
        marker = read(run / f"shard{j}/complete.json")
        require(marker["states_sha"] == sha and marker["examples"] == N // SHARDS, "incomplete shard")
    for ex in sorted(states, key=lambda x: x["idx"]):
        rec = read(run / f"shard{ex['shard']}" / (ex["key"] + ".json"))
        require(rec["done"] and rec["states_sha"] == sha and rec["key"] == ex["key"] and rec["n"] == ex["n"],
                f"invalid record {ex['key']}")
        r, s = select_rows(ex, greedy_order(ex, rec), rec["logprobs"], qtok, mtok)
        selection.append(s)
        for c in CONDITIONS:
            rows[c].append(r[c])
    require(len(set(x["idx"] for x in selection)) == len(selection) == N, "bad merged IDs")
    summary = bs.summarize(rows, selection)
    inputs = dict(states_sha=sha, seed=bs.RANDOM_SEED, levels=[70], conditions=list(CONDITIONS))
    files = bs.outputs(rows, selection, summary, inputs)
    out = run / "data"
    if out.exists():
        for name, blob in files.items():
            require((out / name).read_bytes() == blob, f"tokenizer environment mismatch {name}")
        print("VERIFIED both environments agree")
    else:
        tmp = run / "data.partial"
        tmp.mkdir()
        (tmp / "conditions").mkdir()
        for name, blob in files.items():
            (tmp / name).write_bytes(blob)
        tmp.rename(out)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    phase, root, run = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if phase == "prune":
        prune(root, run, int(sys.argv[4]))
    else:
        {"freeze": freeze, "merge": merge}[phase](root, run)
