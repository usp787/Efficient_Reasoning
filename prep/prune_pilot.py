"""Pilot greedy JOINT pruning of the 256-example teacher pilot in two sequential shards. See prune_pilot.slurm.

README "Calibration review", 16 December 2026: one deletion order per example serves all nine retention levels
(90% down to 10% of the Qwen reasoning tokens). The shared-prefix BF16 scorer of job 12662211 is unchanged: BF16
model, FP32 log-softmax, FP64 sums, 32-candidate tiles, 1,024-position projection chunks. Each path runs until one
reasoning token is left, which completes the deletion order (the last deletion is forced). Below 10% this costs
about a second per example, and matching retention in Mistral tokens may need it.

Phases, each a separate process:
  freeze  Builds the 256 pilot examples from the accepted teacher pool as prune_with_greedy.py builds its inputs:
          system prompt, question, "<reason>" + response_reason + "</reason>" + response_answer, markers removed.
          The teacher's answer text is used as written. Two shards, balanced by the cost predicted from the
          calibration's power law in length. The first job writes states.json; later jobs rebuild it and require
          the same fingerprint.
  check   Fresh-process resume check: rescores logged steps of calibration path q62 (job 12662211) from its saved
          deletion order and requires the logged top three, bit for bit.
  prune   The shard's examples, longest first, then any unfinished example of an earlier shard. Paths are saved at
          least every 30 s and stop at DEADLINE. A partial path left by an earlier job is resumed only if this
          job's check passed and its last logged step rescores identically here. Otherwise it is set aside and the
          example starts over, so no path relies on an unverified resume.
  export  For every finished example: the nine snapshots (kept token IDs decoded with the pruner tokenizer), time
          to each level against the prediction, near-ties, and GPU telemetry.

usage: python -I prune_pilot.py <phase> <root> <run dir> <job dir> [shard]    (DEADLINE: Unix time, prune only)
"""
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prune_greedy as pg
from bench_prune import TAU, fingerprint, read, save

TEACHER = "teacher/qwen2.5-7b-instruct_train_n10_t0.7"
CALIB = "calib/12662211"
CHECK_KEY = "q62"
LEVELS = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)
PILOT, N_SHARDS, TILE = 256, 2, 32
CALIB_LONGEST = 392


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_states(run):
    data = read(run / "states.json")
    sha = data.pop("sha256")
    if fingerprint(data) != sha:
        raise ValueError("states.json changed after freeze")
    return data


def deadline():
    return float(os.environ.get("DEADLINE", "inf"))


def snake_shards(examples, n_shards=N_SHARDS):
    """Most expensive first, dealt A B B A ..., so shards match in count and nearly in predicted cost."""
    ordered = sorted(examples, key=lambda e: (-e["predicted_s"], e["idx"]))
    for i, e in enumerate(ordered):
        r, q = divmod(i, n_shards)
        e["shard"] = q if r % 2 == 0 else n_shards - 1 - q
    return ordered


def build_examples(root):
    from prune_calib import tokenizer
    from prune_parity_vllm import build
    tok, marker = tokenizer(root)
    tdir = root / TEACHER
    pool = {r["idx"]: r for r in (json.loads(line) for line in
                                  (tdir / "pool.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())}
    pilot = read(tdir / "select_summary.json")["pilot"]["idx"]
    if len(pilot) != PILOT or len(set(pilot)) != PILOT or not set(pilot) <= set(pool):
        raise ValueError("pilot indices do not match the accepted pool")
    fit = read(root / CALIB / "summary.json")["projection"]["to10"]
    c, b = fit["c"], fit["exponent"]
    examples, notes = [], dict(reason_tokens_differ=[], decode_differs=[])
    for i in pilot:
        r = pool[i]
        ids, (pre, reason, post) = build(tok, marker, dict(question=r["question"], reasoning=r["response_reason"],
                                                           answer=r["response_answer"]))
        if ids.count(marker["<reason>"]) != 1 or ids.count(marker["</reason>"]) != 1:
            raise ValueError(f"pilot example {i}: expected exactly one <reason> and one </reason> marker")
        if not pre or not reason or not post:
            raise ValueError(f"pilot example {i}: empty prompt, reasoning or answer")
        if len(reason) != r["reason_tokens"]:
            notes["reason_tokens_differ"].append(i)
        if tok.decode(reason) != r["response_reason"]:
            notes["decode_differs"].append(i)
        examples.append(dict(key=f"i{i}", idx=i, n=len(reason), predicted_s=c * len(reason) ** b,
                             pre=pre, reason=reason, post=post))
    inputs = dict(pool_sha256=file_sha256(tdir / "pool.jsonl"),
                  select_summary_sha256=file_sha256(tdir / "select_summary.json"),
                  calib_summary_sha256=file_sha256(root / CALIB / "summary.json"),
                  cost_fit=dict(source=f"{CALIB}/summary.json projection.to10", c=c, exponent=b))
    return snake_shards(examples), inputs, notes


def shard_table(states):
    rows = []
    for k in range(N_SHARDS):
        mine = [s for s in states if s["shard"] == k]
        rows.append(dict(shard=k, examples=len(mine), predicted_hours_to10=sum(s["predicted_s"] for s in mine) / 3600,
                         n_min=min(s["n"] for s in mine), n_max=max(s["n"] for s in mine),
                         beyond_calibration=sum(s["n"] > CALIB_LONGEST for s in mine)))
    return rows


def freeze(root, run, job):
    states, inputs, notes = build_examples(root)
    data = dict(states=states, inputs=inputs, levels=list(LEVELS), n_shards=N_SHARDS, tile=TILE,
                stop="n - 1 deletions: one kept token, which completes the deletion order")
    sha = fingerprint(data)
    f = run / "states.json"
    if f.exists():
        if load_states(run) != data:
            raise SystemExit(f"{f} was frozen from different inputs or code; use a new run directory")
        print("STATES verified", sha, flush=True)
    else:
        data["sha256"] = sha
        save(f, data)
        print("STATES frozen", sha, flush=True)
    table = shard_table(states)
    for row in table:
        print("SHARD", row, flush=True)
    print("NOTES", {k: len(v) for k, v in notes.items()}, flush=True)
    save(job / "freeze.json", dict(sha256=sha, shards=table, notes=notes, inputs=inputs))


def check_replay(model, ex, rec):
    """Rescore three windows of a logged path; True where the top three match bit for bit."""
    windows = (0, len(rec["path"]) // 2, len(rec["path"]) - 3)
    return {str(w): pg.replay(model, ex, rec, w, tile=TILE) for w in windows}


def check(root, run, job):
    import torch
    import prune_calib
    from bench_prune import torch_model
    ex = next(s for s in prune_calib.load_states(root / CALIB)["states"] if s["key"] == CHECK_KEY)
    rec = read(root / CALIB / "paths" / f"{CHECK_KEY}.json")
    model = torch_model(root, False)
    t = time.perf_counter()
    windows = check_replay(model, ex, rec)
    result = dict(job=job.name, node=socket.gethostname(), gpu=torch.cuda.get_device_name(),
                  source=f"{CALIB}/paths/{CHECK_KEY}.json", windows=windows,
                  identical=all(len(v) == 3 and all(v) for v in windows.values()),
                  seconds=time.perf_counter() - t)
    save(job / "check.json", result)
    print("CHECK", result, flush=True)


def prune_examples(model, states, run, job, shard, *, may_resume, stop, save_every=30.0):
    """Shard `shard` first, longest first, then unfinished examples of earlier shards. Returns the job log."""
    d = run / "paths"
    d.mkdir(exist_ok=True)
    mine = [s for s in states if s["shard"] == shard]
    earlier = [s for s in states if s["shard"] < shard]
    node = socket.gethostname()
    log = dict(job=job.name, node=node, shard=shard, may_resume=may_resume, finished=[], resumed=[], restarted=[],
               stopped_at=None, started=time.time())
    for ex in mine + earlier:
        f = d / f"{ex['key']}.json"
        rec = read(f) if f.exists() else None
        if rec is not None and rec["done"]:
            continue
        if rec is not None and rec["path"]:
            last = len(rec["path"]) - 1
            if may_resume and pg.replay(model, ex, rec, last, count=1, tile=TILE) == [True]:
                log["resumed"].append(dict(key=ex["key"], from_step=len(rec["path"])))
            else:
                f.replace(d / f"{ex['key']}.set-aside-{job.name}.json")
                log["restarted"].append(dict(key=ex["key"], had_steps=len(rec["path"]), may_resume=may_resume))
                rec = None
        if rec is None:
            rec = pg.new_record(ex, None, n_del=ex["n"] - 1)
        seg = dict(job=job.name, node=node, start_step=len(rec["path"]), end_step=None)
        rec.setdefault("segments", []).append(seg)
        t = time.time()
        complete = pg.run(model, ex, rec, deadline=stop, save_to=f, save_every=save_every, tile=TILE)
        seg["end_step"] = len(rec["path"])
        save(f, rec)
        n = rec["n"]
        to = {r: sum(rec["seconds"][:pg.n_deletions(n, r)]) for r in (0.7, 0.1)}
        print(f"EXAMPLE {ex['key']} shard={ex['shard']} n={n} steps={len(rec['path'])}/{rec['n_del']} "
              f"wall={time.time() - t:.0f}s to70={to[0.7]:.1f}s to10={to[0.1]:.1f}s "
              f"(predicted {ex['predicted_s']:.1f}s) all={sum(rec['seconds']):.1f}s "
              f"near_ties={sum(m is not None and m < TAU for m in rec['margin'])}", flush=True)
        if complete:
            log["finished"].append(ex["key"])
        else:
            log["stopped_at"] = ex["key"]
            print("DEADLINE reached; the rest is left for a later job", flush=True)
            break
        save(job / "prune.json", log)
    log["ended"] = time.time()
    done = {s["key"] for s in states if (d / f"{s['key']}.json").exists() and read(d / f"{s['key']}.json")["done"]}
    log["shards_finished"] = {k: sum(s["key"] in done for s in states if s["shard"] == k) for k in range(N_SHARDS)}
    save(job / "prune.json", log)
    return log


def prune(root, run, job, shard):
    import torch
    import transformers
    from bench_prune import torch_model
    print("VERSIONS", torch.__version__, transformers.__version__, flush=True)
    data = load_states(run)
    if not 0 <= shard < data["n_shards"]:
        raise SystemExit(f"shard must be in 0..{data['n_shards'] - 1}")
    chk = job / "check.json"
    may_resume = chk.exists() and read(chk)["identical"]
    model = torch_model(root, False)  # BF16, SDPA, TF32 off: the benchmark's and calibration's settings
    warm = min((s for s in data["states"] if s["shard"] == shard), key=lambda s: s["n"])
    pg.step(model, warm, [], tile=TILE)  # untimed: CUDA context, kernels, allocator
    log = prune_examples(model, data["states"], run, job, shard, may_resume=may_resume, stop=deadline())
    print("PRUNE", {k: v for k, v in log.items() if k != "finished"}, f"finished {len(log['finished'])}", flush=True)


def export_rows(states, recs, pool, decode):
    """Snapshots and timing rows for finished examples. recs: key -> record; decode: token IDs -> text."""
    lines, rows, partial = [], [], []
    for ex in states:
        rec = recs.get(ex["key"])
        if rec is None:
            continue
        if not rec["done"]:
            partial.append(dict(key=ex["key"], shard=ex["shard"], steps=len(rec["path"]), n_del=rec["n_del"]))
            continue
        n, r = rec["n"], pool[ex["idx"]]
        order = rec["path"] + sorted(set(range(n)) - set(rec["path"]))  # the last deletion is forced
        levels = []
        for k in LEVELS:
            m = pg.n_deletions(n, k)  # m = n (nothing kept) only when n < 10
            text = decode(pg.state_after(ex, order[:m])["reason"])
            levels.append(dict(keep_ratio=k, n_kept=n - m, seconds=sum(rec["seconds"][:m]), reasoning=text,
                               new_replacement_chars=text.count("�") - r["response_reason"].count("�")))
        lines.append(json.dumps(dict(key=ex["key"], idx=ex["idx"], shard=ex["shard"], question=r["question"],
                                     gold=r["gold"], n=n, response_reason=r["response_reason"],
                                     response_answer=r["response_answer"], deletion_order=order, levels=levels)))
        rows.append(dict(key=ex["key"], shard=ex["shard"], n=n, predicted_s=ex["predicted_s"],
                         to=[lv["seconds"] for lv in levels], seconds=sum(rec["seconds"]),
                         logical_tokens=sum(rec["logical_tokens"]), steps=len(rec["path"]),
                         near_ties=sum(m is not None and m < TAU for m in rec["margin"]),
                         decode_matches=decode(ex["reason"]) == r["response_reason"],
                         new_replacement_chars=sum(lv["new_replacement_chars"] > 0 for lv in levels),
                         jobs=[s["job"] for s in rec.get("segments", [])]))
    return lines, rows, partial


def summarize(rows, partial, states):
    if not rows:
        return dict(finished=0, partial=partial)
    secs = sum(r["seconds"] for r in rows)
    ratio = lambda rs: sum(r["to"][-1] for r in rs) / sum(r["predicted_s"] for r in rs) if rs else None
    return dict(
        finished=len(rows), partial=partial,
        finished_by_shard={k: sum(r["shard"] == k for r in rows) for k in range(N_SHARDS)},
        missing=[s["key"] for s in states if s["key"] not in {r["key"] for r in rows}],
        cumulative_hours={f"{k:.0%}": sum(r["to"][i] for r in rows) / 3600 for i, k in enumerate(LEVELS)},
        hours_all_steps=secs / 3600,
        logical_rate=sum(r["logical_tokens"] for r in rows) / secs,
        actual_over_predicted_to10=ratio(rows),
        actual_over_predicted_to10_beyond_calibration=ratio([r for r in rows if r["n"] > CALIB_LONGEST]),
        near_tie_fraction=sum(r["near_ties"] for r in rows) / sum(r["steps"] for r in rows),
        decode_mismatches=[r["key"] for r in rows if not r["decode_matches"]],
        examples_with_new_replacement_chars=sum(r["new_replacement_chars"] > 0 for r in rows),
        resumed_paths=[r["key"] for r in rows if len(set(r["jobs"])) > 1])


def export(root, run, job):
    from prune_calib import telemetry, tokenizer
    data = load_states(run)
    tok, _ = tokenizer(root)
    pool = {r["idx"]: r for r in (json.loads(line) for line in
                                  (root / TEACHER / "pool.jsonl").read_text(encoding="utf-8").splitlines()
                                  if line.strip())}
    d = run / "paths"
    recs = {s["key"]: read(d / f"{s['key']}.json") for s in data["states"] if (d / f"{s['key']}.json").exists()}
    lines, rows, partial = export_rows(data["states"], recs, pool, tok.decode)
    tmp = run / "snapshots.jsonl.tmp"
    tmp.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    tmp.replace(run / "snapshots.jsonl")
    summary = summarize(rows, partial, data["states"])
    summary.update(job=job.name, gpu=telemetry(job),
                   check=read(job / "check.json") if (job / "check.json").exists() else None,
                   prune=read(job / "prune.json") if (job / "prune.json").exists() else None)
    save(job / "summary.json", summary)
    save(job / "timing.json", rows)
    print("SUMMARY", {k: v for k, v in summary.items() if k not in ("prune", "missing", "partial")}, flush=True)
    print(f"MISSING {len(summary.get('missing', []))} PARTIAL {summary['partial']}", flush=True)


if __name__ == "__main__":
    phase, root, run, job = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    if phase == "prune":
        prune(root, run, job, int(sys.argv[5]))
    else:
        dict(freeze=freeze, check=check, export=export)[phase](root, run, job)
