"""Fixed parallel long-reasoning pilot. No test split is read by this module."""
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from collections import Counter
from functools import lru_cache

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from teacher_sample import qhash

ROOT = Path("/scratch/zha.j/efficient_reasoning")
RUN = ROOT / "long_pilot_v1"
MODELS = {
    "r1": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"),
    "q4": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "teacher": ("Qwen/Qwen3-30B-A3B-Thinking-2507", "144afc2f379b542fdd4e85a1fcd5e1f79112d95d"),
}
STUDENTS = ("r1", "q4")
SEED = 20270101
SIZES = dict(screen=128, gate=192, dev=128, pool=384)
DRAWS = dict(screen=2, gate=2, dev=2, pool=2)
LIMITS = dict(screen=8192, gate=8192, dev=16384, pool=8192)
INSTRUCTION = r"Solve the following problem step by step. Put the final answer in a single \boxed{}."
DATA = {
    "gsm_train": ("greedy-token-pruner__gsm8k/data/train", "b7a915656d8930c8449c2c2551effc5926f25fa16cd6e5505842b1414b55c837"),
    "gsm_dev": ("greedy-token-pruner__gsm8k/data/dev", "b2217a70a31fe7d0e646979b9d04b3a79283fb668296888b6d8f0d060d6a6097"),
    "math_train": ("SevenAIGmbH__MATH-lighteval/data/train", "eca6e667f4305dd5e5ba09b4fd55e7f3174a0fbe361cdfd4c44758b593a76933")
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(name):
    return json.loads((RUN / name).read_bytes())


def save(name, data):
    dest = RUN / name
    check(not dest.exists(), f"existing artifact {dest}")
    tmp = dest.with_name(dest.name + ".part")
    with tmp.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    tmp.rename(dest)


def model_path(role):
    return ROOT / "models" / MODELS[role][0].split("/")[-1]


def tokenizer(role):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model_path(role)), local_files_only=True)


def prompt(tok, question):
    msg = [{"role": "user", "content": INSTRUCTION + "\n\n" + question}]
    text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    if not text.endswith("<think>\n"):
        check(text.endswith("<|im_start|>assistant\n"), "unrecognized chat prefix")
        text += "<think>\n"
    check(text.count("<think>") == 1 and "</think>" not in text, "bad prefix")
    ids = tok.encode(text, add_special_tokens=False)
    check(len(ids) <= 2048 and tok.decode(ids, skip_special_tokens=False) == text, "prompt length or roundtrip")
    return ids


def box(text):
    # Accept exactly one balanced box in the final segment. Ignore all reasoning boxes.
    key = r"\boxed{"
    if text.count(key) != 1:
        return None
    start = text.index(key) + len(key)
    depth = 1
    for i in range(start, len(text)):
        if text[i-1] == "\\":
            continue
        depth += int(text[i] == "{") - int(text[i] == "}")
        if depth == 0:
            return text[start:i].strip() or None
    return None


@lru_cache(maxsize=4096)
def parsed(value):
    from math_verify import parse, LatexExtractionConfig
    return parse(r"\boxed{" + value + "}", extraction_config=[LatexExtractionConfig()],
                 fallback_mode="no_fallback", parsing_timeout=2 if os.name != "nt" else None)


def matches(gold, answer):
    from math_verify import verify
    if not answer or len(answer) > 300:
        return False
    if answer == gold:
        return True
    a, b = parsed(gold), parsed(answer)
    return bool(a and b and verify(a, b, timeout_seconds=2 if os.name != "nt" else None))


def freeze(paths):
    import pyarrow.parquet as pq
    groups = {}
    for name, path in paths.items():
        check(hashlib.sha256(path.read_bytes()).hexdigest() == DATA[name][1], f"data drift {name}")
        rows = pq.read_table(path).to_pylist()
        random.Random(SEED).shuffle(rows)
        result, seen = [], set()
        for row in rows:
            if name == "math_train":
                if row["level"] != "Level 5" or "[asy]" in row["problem"].lower():
                    continue
                q, gold = row["problem"], box(row["solution"])
                if not gold or len(gold) > 120 or not parsed(gold):
                    continue
            else:
                q, gold = row["question"], row["answer"].split("####")[-1].strip().replace(",", "")
            key = qhash(q)
            if key not in seen:
                seen.add(key)
                result.append(dict(key=key, question=q, gold=gold))
            if len(result) == (704 if name == "math_train" else 448 if name == "gsm_dev" else 384):
                break
        groups[name] = result
    g, m = groups["gsm_dev"], groups["math_train"]
    result = dict(screen=g[:128], gsm_gate=g[128:320], gsm_dev=g[320:448], gsm_pool=groups["gsm_train"],
                  math_gate=m[:192], math_dev=m[192:320], math_pool=m[320:704])
    keys = [x["key"] for part in result.values() for x in part]
    check(len(keys) == len(set(keys)) and all(len(v) == SIZES[k.split("_")[-1]] for k, v in result.items()),
          "question overlap or shortage")
    return result


def verify_assets(role,sets):
    repo,rev=MODELS[role]
    folder = model_path(role)
    manifest = json.loads((folder / "MANIFEST.json").read_bytes())
    check(manifest["repo"] == repo and manifest["revision"] == rev, "model revision")
    for f in manifest["files"]:
        file = folder / f["file"]
        check(file.stat().st_size == f["size"], str(file))
        if f["size"] < 50_000_000:
            check(hashlib.sha256(file.read_bytes()).hexdigest() == f["sha256"], str(file))
    tok = tokenizer(role)
    sizes = [len(prompt(tok, q["question"])) for group in sets.values() for q in group]
    print("inputs", role, rev, max(sizes), tok.eos_token_id)


def preflight():
    paths = {k: ROOT / "data/raw" / (v[0] + "-00000-of-00001.parquet") for k, v in DATA.items()}
    sets = freeze(paths)
    check(matches("0.5", r"\frac{1}{2}") and not matches("6", "7"), "grader check")
    for role in STUDENTS:
        verify_assets(role, sets)
    save("questions.json", sets)
    save("inputs.json", dict(models=MODELS, data=DATA, seed=SEED, limits=LIMITS, samples=DRAWS,
                             ids={k: [r["key"] for r in v] for k, v in sets.items()}))


def questions(split):
    key = "screen" if split == "screen" else read("route.json")["domain"] + "_" + split
    return read("questions.json")[key]


def score(tok, ids, finish, gold):
    check(finish in ("stop", "length") and len(ids) > 0, "unexpected stop")
    body = list(ids)
    if body[-1] == tok.eos_token_id:
        body.pop()
    text = tok.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    good = text.count("</think>") == 1 and "<think>" not in text
    reason, _, final = text.partition("</think>")
    answer = box(final) if good else None
    end = tok.encode("</think>", add_special_tokens=False)
    check(len(end) == 1, "closing token")
    nr = body.index(end[0]) if end[0] in body else len(body)
    repeats = Counter(zip(*(body[i:] for i in range(16))))
    return dict(text=text, n=len(ids), think=nr, final=len(body)-nr-int(nr < len(body)),
                answer=answer, finish=finish, well_formed=bool(good and reason.strip() and final.strip()),
                repeated=max(repeats.values(), default=0) >= 3,
                correct=bool(finish == "stop" and good and matches(gold, answer)))


def summarize(rows):
    samples = [s for r in rows for s in r["samples"]]
    def avg(k):
        return sum(s[k] for s in samples) / len(samples)
    out = dict(questions=len(rows), attempts=len(samples), accuracy=avg("correct"), mean=avg("n"),
               think=avg("think"), final=avg("final"), repeat=avg("repeated"),
               malformed=1-avg("well_formed"), missing_box=sum(not s["answer"] for s in samples)/len(samples),
               truncated=sum(s["finish"] == "length" for s in samples)/len(samples),
               correct_per_1k=1000*avg("correct")/avg("n"))
    for label, ok in (("all", None), ("right", True), ("wrong", False)):
        sub = [s for s in samples if ok is None or s["correct"] == ok]
        if sub:
            out[label] = dict(n=len(sub), p50_p90_p95=np.percentile([s["n"] for s in sub], [50,90,95]).tolist(),
                              mean_think=sum(s["think"] for s in sub)/len(sub))
    for cap in (512, 1024, 2048, 4096, 8192):
        out[str(cap)] = dict(accuracy=sum(s["correct"] and s["n"] <= cap for s in samples)/len(samples),
                             charged=sum(min(s["n"], cap) for s in samples)/len(samples))
    return out


def generate(role, splits, tag, folder):
    from vllm import LLM, SamplingParams
    tok = tokenizer(role)
    limit = max(LIMITS[k] for k in splits)
    engine = LLM(model=str(folder), tokenizer=str(model_path(role)), dtype="bfloat16",
                 max_model_len=limit+2048, gpu_memory_utilization=0.85, max_num_seqs=128,
                 seed=SEED, generation_config="vllm", enforce_eager=True)
    for split in splits:
        qs = questions(split)
        result = []
        start = time.monotonic()
        for first in range(0, len(qs), 192):
            chunk = qs[first:first+192]
            inputs = [{"prompt_token_ids":prompt(tok,q["question"])} for q in chunk]
            settings = [SamplingParams(n=DRAWS[split], temperature=0.6, top_p=0.95, top_k=20,
                                      max_tokens=LIMITS[split], seed=SEED+first+i,
                                      skip_special_tokens=False) for i in range(len(inputs))]
            outs = engine.generate(inputs, settings, use_tqdm=False)
            batch = []
            for q, inp, out in zip(chunk, inputs, outs, strict=True):
                check(list(out.prompt_token_ids)==inp["prompt_token_ids"] and len(out.outputs)==DRAWS[split],
                      "misaligned output")
                samples = [score(tok,c.token_ids,c.finish_reason,q["gold"])
                           for c in sorted(out.outputs,key=lambda x:x.index)]
                batch.append(dict(key=q["key"], samples=samples))
            save(f"{tag}_{split}_{first}.json",batch)
            result.extend(batch)
            print(tag, split, len(result), summarize(result), time.monotonic()-start, flush=True)
        save(f"{tag}_{split}.summary.json",dict(**summarize(result), seconds=time.monotonic()-start,
                                               job=os.getenv("SLURM_JOB_ID")))


def outcomes(tag, split):
    qs = questions(split)
    rows = [r for i in range(0,len(qs),192) for r in read(f"{tag}_{split}_{i}.json")]
    check([r["key"] for r in rows]==[q["key"] for q in qs], "unpaired outcomes")
    check(all(len(r["samples"])==DRAWS[split] for r in rows), "missing samples")
    stats = read(f"{tag}_{split}.summary.json")
    check(all(stats[k]==v for k,v in summarize(rows).items()), "summary drift")
    return rows


def route():
    rates = {r: summarize(outcomes(r, "screen"))["accuracy"] for r in STUDENTS}
    domain = "math" if max(rates.values()) >= 0.90 else "gsm"
    stats = dict(domain=domain, screen=rates, threshold=0.90)
    print("ROUTE",stats)
    save("route.json", stats)


def gap(a, b):
    check([r["key"] for r in a] == [r["key"] for r in b] and len(a)>0, "unpaired comparison")
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0,len(a),size=(10000,len(a)))
    def by_question(rows, field):
        return np.array([[s[field] for s in r["samples"]] for r in rows], dtype=float).mean(axis=1)
    result = {}
    for field in ("correct","think","final","n"):
        x,y = by_question(a,field),by_question(b,field)
        diff = x-y
        result[field] = dict(mean=float(diff.mean()), ci95=np.percentile(diff[idx].mean(axis=1),[2.5,97.5]).tolist())
    return result


def qualify(t, s):
    stats = gap(t,s)
    acc = stats["correct"]
    ok = acc["mean"] >= 0.02 and acc["ci95"][0] > 0
    return dict(qualified=bool(ok),teacher_minus_student=stats)


def compare_teacher():
    teacher = outcomes("teacher","gate")
    results = {r: qualify(teacher,outcomes(r,"gate")) for r in STUDENTS}
    stats = dict(domain=read("route.json")["domain"], contrasts=results,
                 scores={k:summarize(outcomes(k,"gate")) for k in MODELS})
    save("qualification.json",stats)
    print("QUALIFICATION",stats)


def permitted(role):
    return read("qualification.json")["contrasts"][role]["qualified"]


if __name__=="__main__":
    task = sys.argv[1]
    if task=="prepare":
        preflight()
    elif task=="route":
        route()
    elif task=="compare":
        compare_teacher()
    elif task=="teacher_check":
        verify_assets("teacher",read("questions.json"))
    elif task=="teacher_pool":
        if any(permitted(r) for r in STUDENTS):
            generate("teacher",["pool"],"teacher",model_path("teacher"))
        else:
            save("no_teacher.json",dict(reason="No teacher contrast passed"))
            print("No eligible external teacher. Self-distillation only.")
    else:
        phase, role = task.split("_")
        check(role in MODELS, "unknown model")
        if phase=="eval":
            arm = sys.argv[2]
            generate(role,["dev"],role+"_"+arm,RUN/"weights"/role/arm)
        else:
            splits = {"screen":["screen"],"base":["gate","dev"],"sample":["pool"],"qualify":["gate"]}[phase]
            check((phase=="qualify") == (role=="teacher"), "forbidden pool access")
            generate(role,splits,role,model_path(role))
