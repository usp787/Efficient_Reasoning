"""One locked GSM8K test evaluation. Each model runs in a fresh process."""
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_student as es
from teacher_sample import qhash

N = 1319
BOOT, SEED = 10000, 20261228
TEST = "data/raw/greedy-token-pruner__gsm8k/data/test-00000-of-00001.parquet"
TEST_SHA = "c45cd6e5fadd18830d396d1757a5fb1b8db5ae744457c1ea77495b8015de975c"
BASE = "models/Mistral-7B-Instruct-v0.3"
B1, C, B3, C2 = "stage_b1_12735355", "stage_c_12819251", "stage_b3_12819248", "stage_c2_12919117"
CONF, REC = "stage_confirm_12919122", "stage_confirm_recovery_13037498"
# Each group stays on one GPU. Each row gives the run, condition, seed and training job.
GROUPS = {
    "r70": [
        (B1, "greedy_70", 0, 12735362), (B3, "math_random_70", 0, 12819249),
        (CONF, "greedy_70", 1, 12919132), (REC, "math_random_70", 1, 13037703),
        (CONF, "greedy_70", 2, 12919133), (REC, "math_random_70", 2, 13037703),
        (B1, "random_70", 0, 12735363), (None, "untouched", None, None),
    ],
    "r50": [
        (C, "greedy_50", 0, 12819257), (C2, "math_random_50", 0, 12919118),
        (REC, "greedy_50", 1, 13037728), (REC, "math_random_50", 1, 13037729),
        (REC, "greedy_50", 2, 13037728), (REC, "math_random_50", 2, 13037729),
        (C, "random_50", 0, 12819257), ("sft_runs/scale_v1", "full", 0, 12715720),
        (B1, "answer", 0, 12735356),
    ],
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj):
    es.write_atomic(p, json.dumps(obj, indent=2, allow_nan=False) + "\n")


def label(arm, seed=0):
    return "untouched" if arm == "untouched" else f"{arm}_n1024_s{seed}_e5"


def models():
    result = {}
    for group, entries in GROUPS.items():
        for source, arm, seed, job in entries:
            name = label(arm, seed)
            path = f"{source}/train/{name[:-3]}/ckpt_e5" if source else BASE
            require(name not in result, "duplicate model")
            result[name] = dict(group=group, path=path, arm=arm, seed=seed, job=job)
    require(len(result) == len({v["path"] for v in result.values()}) == 17, "model count")
    return result


def inventory(root, item):
    model = root / item["path"]
    index = model / "model.safetensors.index.json"
    tuned = item["job"] is not None
    expected = ("bad80b64a52745531416918913e6fcf6cb32307bdbcac31e3a73a8468e778472" if tuned else
                "e489ba553b87cde188d921b1a8283c2e0b9d33d635b88147d96ff0fcd6250016")
    require(sha(index) == expected and sha(model / "tokenizer.json") ==
            "e553af6fff7d7ad76e830608b218c5c0b0822998d5a1a96099a74cd3c1cb1a49", f"model files {model}")
    sizes = [5268238224, 5352141232, 3875701488] if tuned else [4949453792, 4999819336, 4546807800]
    files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    stamps = [(model / f).stat() for f in files]
    require([s.st_size for s in stamps] == sizes, f"shards {model}")
    details = dict(item, files={f: [s.st_size, s.st_mtime_ns] for f, s in zip(files, stamps)},
                   metadata={p.name: sha(p) for p in sorted(model.glob("*.json"))})
    if tuned:
        cfg = json.loads((model.parent / "config.json").read_text())
        require((cfg["condition"], cfg["seed"], cfg["examples"], cfg["updates"], str(cfg["job"])) ==
                (item["arm"], item["seed"], 1024, 183, str(item["job"])), f"training provenance {model}")
        details["train_input_sha256"] = cfg["input_sha256"]
    return details


def load_test(root):
    import pyarrow.parquet as pq
    require(sha(root / TEST) == TEST_SHA, "test file changed")
    rows = pq.read_table(root / TEST).to_pylist()
    test = [dict(idx=i, qhash=qhash(r["question"]), question=r["question"],
                 gold=r["answer"].split("####")[1].strip()) for i, r in enumerate(rows)]
    require(len(test) == len({r["qhash"] for r in test}) == N and all(r["gold"] for r in test), "test split")
    return test


def preflight(root, run):
    from transformers import AutoTokenizer
    require(not any((run / "eval").iterdir()) and not (run / "inputs.json").exists(), "not a fresh run")
    inputs = {k: inventory(root, item) for k, item in models().items()}
    test = load_test(root)
    tok = AutoTokenizer.from_pretrained(root / BASE, local_files_only=True)
    longest = max(len(es.prompt_ids(tok, r["question"])) for r in test)
    require(longest + es.CONFIG["max_tokens"] <= es.CONFIG["max_model_len"], "prompt too long")
    save(run / "inputs.json", dict(models=inputs, test_sha256=TEST_SHA, n=N, config=es.CONFIG,
                                   max_prompt=longest, boot=BOOT, seed=SEED))
    print("Preflight passed", len(inputs), "models", N, "prompts, longest", longest)


def generate(root, run, name):
    import transformers
    import vllm
    from vllm import LLM, SamplingParams
    item = models()[name]
    inputs = json.loads((run / "inputs.json").read_text())
    require(inventory(root, item) == inputs["models"][name], f"checkpoint changed {name}")
    out = run / "eval" / (name + ".jsonl")
    summary = out.with_suffix(".summary.json")
    require(not out.exists() and not summary.exists(), f"existing output {name}")
    test = load_test(root)
    model = root / item["path"]
    parse, match = es.load_grader(root)
    tok = transformers.AutoTokenizer.from_pretrained(model)
    prompts = [es.prompt_ids(tok, r["question"]) for r in test]
    cfg = es.CONFIG
    t = time.monotonic()
    llm = LLM(model=str(model), tokenizer=str(model), tokenizer_mode=cfg["tokenizer_mode"],
              config_format=cfg["config_format"], load_format=cfg["load_format"], dtype=cfg["dtype"],
              gpu_memory_utilization=cfg["gpu_memory_utilization"], max_model_len=cfg["max_model_len"],
              seed=cfg["llm_seed"])
    load_s = time.monotonic() - t
    sp = SamplingParams(n=cfg["n"], temperature=cfg["temperature"], top_p=cfg["top_p"],
                        max_tokens=cfg["max_tokens"], seed=cfg["sampling_seed"])
    t = time.monotonic()
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)
    gen_s = time.monotonic() - t
    require(len(outs) == N, "incomplete generation")
    rows = []
    for r, p, o in zip(test, prompts, outs):
        require(list(o.prompt_token_ids) == p and len(o.outputs) == 1, f"prompt or output count {r['idx']}")
        c = o.outputs[0]
        ids = list(c.token_ids)
        rows.append(dict(idx=r["idx"], qhash=r["qhash"], gold=r["gold"], text=c.text, n_tokens=len(ids),
                         finish=c.finish_reason, repeated=es.repeated(ids),
                         decode_mismatch=es.decode_mismatch(tok.decode(ids, skip_special_tokens=True), c.text),
                         **es.grade(c.text, c.finish_reason, r["gold"], parse, match)))
    es.write_atomic(out, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    stats = dict(es.summarize(rows), label=name, model=str(model), split="test", test_sha256=TEST_SHA,
                 config=cfg, sha256=sha(out), load_seconds=load_s, generate_seconds=gen_s,
                 job=os.environ["SLURM_JOB_ID"], node=platform.node(), vllm=vllm.__version__,
                 transformers=transformers.__version__, python=platform.python_version())
    save(summary, stats)
    check(rows, stats, test, name)
    print("Saved", name, len(rows), "predictions")


def check(rows, stats, test, name):
    require(len(rows) == len(test) == N and stats["split"] == "test" and stats["test_sha256"] == TEST_SHA
            and stats["config"] == es.CONFIG and stats["label"] == name, f"wrong evaluation {name}")
    for r, ref in zip(rows, test):
        require(all(r[k] == ref[k] for k in ("idx", "qhash", "gold")), f"unpaired {name} {ref['idx']}")
        require(r["finish"] in ("stop", "length") and r["truncated"] == (r["finish"] == "length")
                and r["correct"] == (r["parsed"] and r["matched"] and not r["truncated"]),
                f"inconsistent output {name} {ref['idx']}")
    require(all(stats[k] == v for k, v in es.summarize(rows).items()), f"summary mismatch {name}")
    require(not stats["grader_errors"] and not stats["decode_mismatches"], f"grading or decode error {name}")


def contrasts(correct, lengths, draws=BOOT):
    """Accuracies in percentage points. Keep the three fitted pairs together in every draw."""
    import numpy as np
    n = len(correct["untouched"])
    require(set(correct) == set(lengths) == set(models()), "missing arm")
    require(all(len(x) == n for a in (correct, lengths) for x in a.values()), "unpaired arrays")
    idx = np.random.default_rng(SEED).integers(0, n, size=(draws, n))
    primary, secondary = {}, {}

    def interval(vec, adjusted=False):
        samples = vec[idx].mean(axis=1)
        out = dict(estimate=float(vec.mean()), ci95=np.percentile(samples, [2.5, 97.5]).tolist())
        if adjusted:
            lo, hi = np.percentile(samples, [1.25, 98.75]).tolist()
            out.update(ci97_5=[lo, hi], direction="greedy" if lo > 0 else "protected" if hi < 0 else "unresolved")
        return out

    def delta(a, b):
        diff = np.asarray(correct[a], dtype=float) - correct[b]
        secondary[a + ":" + b] = dict(interval(100 * diff), a_only=int((diff > 0).sum()),
                                       b_only=int((diff < 0).sum()))
        return diff

    for pct in (70, 50):
        g, p, u = [f"{arm}_{pct}" for arm in ("greedy", "math_random", "random")]
        diffs, tokens = [], []
        for s in range(3):
            a, b = label(g, s), label(p, s)
            diffs.append(delta(a, b))
            tokens.append(np.asarray(lengths[a], dtype=float) - lengths[b])
        primary[str(pct)] = interval(100 * np.mean(diffs, axis=0), adjusted=True)
        secondary[f"token_gap_{pct}"] = interval(np.mean(tokens, axis=0))
        for arm in (g, p):
            delta(label(arm), label(u))
            for ref in ("untouched", label("answer"), label("full")):
                delta(label(arm), ref)
    for arm in ("greedy", "math_random"):
        drops = [delta(label(arm + "_70", s), label(arm + "_50", s)) for s in range(3)]
        secondary[arm + "_mean_drop"] = interval(100 * np.mean(drops, axis=0))
    delta(label("full"), label("answer"))
    delta(label("full"), "untouched")
    return dict(primary_pp=primary, secondary=secondary, resamples=draws, bootstrap_seed=SEED,
                units="percentage points except token_gap in generated tokens", n_questions=n)


def compare(root, run):
    test = load_test(root)
    folder = run / "eval"
    stats, correct, lengths = {}, {}, {}
    require({p.name for p in folder.iterdir()} ==
            {k + ext for k in models() for ext in (".jsonl", ".summary.json")}, "unexpected file set")
    for k, item in models().items():
        path = folder / (k + ".jsonl")
        stats[k] = json.loads(path.with_suffix(".summary.json").read_text())
        require(stats[k]["model"] == str(root / item["path"]) and stats[k]["sha256"] == sha(path), k)
        with path.open(encoding="utf8") as f:
            rows = [json.loads(line) for line in f]
        check(rows, stats[k], test, k)
        correct[k] = [r["correct"] for r in rows]
        lengths[k] = [r["n_tokens"] for r in rows]
    result = contrasts(correct, lengths)
    save(run / "gsm8k_test.json", dict(result, summaries=stats, inputs_sha256=sha(run / "inputs.json")))
    print("Primary differences in percentage points", result["primary_pp"])


if __name__ == "__main__":
    task, root, run = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if task == "check":
        preflight(root, run)
    elif task == "compare":
        compare(root, run)
    elif task == "list":
        group = sys.argv[4]
        require(group in GROUPS, "unknown group")
        for k, spec in models().items():
            if spec["group"] == group:
                print(k)
    elif task == "generate":
        generate(root, run, sys.argv[4])
    else:
        raise SystemExit("Expected check, list, generate or compare")
