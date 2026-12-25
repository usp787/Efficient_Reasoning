"""Full-parameter SFT of the Mistral student on one condition (plan step 5), in plain PyTorch. See stage_a.slurm and
scale_sft.slurm. The condition file must hold exactly --examples distinct examples (256 for the pilot).

Precision. The weights stay in fp32 as the master copy. Forward and backward run under torch.autocast(bfloat16), and
fused AdamW keeps fp32 states. This is what HF Trainer does with an fp32 model and bf16=True, and what
smoke_fp32master.py measured: 108 GiB peak for one 2,048-token sequence on an H200. Axolotl 0.21.1's `bf16: true`
would load bf16 weights with no fp32 copy, so this script replaces Axolotl for the pilot. Where the paper is silent,
the settings follow HF Trainer defaults.

Schedule. Every condition sees the same examples in the same order. The examples are shuffled once per epoch, with a
seed that depends only on the run seed and the epoch. The epochs are concatenated and cut into optimizer updates of
28 sequences; the last update takes the remainder (256 examples x 5 epochs = 45 updates of 28 and one of 20).
Micro-batches hold one sequence, so there is no padding. The loss of an update is the summed token cross-entropy over
the assistant tokens of its sequences, divided by their number: a token mean over the effective batch, as HF Trainer
computes it under gradient accumulation. Learning rate 5e-6 with HF's cosine schedule: linear warm-up over the first
ceil(10%) of updates, then cosine decay towards 0. AdamW (0.9, 0.999, eps 1e-8), no weight decay, gradient-norm clip
1.0, gradient checkpointing.

Labels. The training text is the Mistral chat template applied to the question and the target, with the system
instruction folded into the user turn (chat_format.py). The prompt's tokens are masked, so the loss covers
" " + target.strip() + eos: Mistral's template trims the assistant turn. Every row must pass
chat_format.boundary_problems and reproduce the supervised token count the snapshot builder recorded.

Checkpoints. Training writes a checkpoint after each update at which the sequences seen first reach a whole number
of epochs (updates 10, 19, 28, 37 and 46 here). The weights are cast to bf16 and written in the base model's Hugging
Face layout, with the same tensor names, config and tokenizer files, ready for vLLM. All output goes to
<out>.partial, which is renamed to <out> at the end. A finished <out> is skipped. Refuse to overwrite an
interrupted run: the BF16 checkpoints can be evaluated, but do not contain the FP32 optimizer state.

usage: python -I train_sft.py <root> <condition .jsonl> <out dir> [--seed S] [--examples N]
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
from chat_format import GSM8K_SYSTEM, boundary_problems, build_messages

MODEL = "models/Mistral-7B-Instruct-v0.3"
N_EXAMPLES = 256
ORDER_SEED = 20261219
HP = dict(lr=5e-6, epochs=5, batch=28, micro_batch=1, warmup_ratio=0.1, schedule="cosine (HF)", betas=[0.9, 0.999],
          eps=1e-8, weight_decay=0.0, max_grad_norm=1.0, gradient_checkpointing=True, master_dtype="float32",
          compute_dtype="bfloat16", attn_implementation="sdpa", loss="token mean over the effective batch",
          save_epochs=[1, 2, 3, 4, 5], checkpoint_dtype="bfloat16")
COPY_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
              "special_tokens_map.json")
SHARD_BYTES = 5 * 2 ** 30
GB = 2 ** 30


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_rows(path, n=N_EXAMPLES):
    """The condition's rows in example-index order. Raises unless there are exactly n distinct examples."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len(rows) != n or len({r["key"] for r in rows}) != n:
        raise ValueError(f"{path}: expected {n} distinct examples, found {len(rows)} rows")
    if len({r["condition"] for r in rows}) != 1:
        raise ValueError(f"{path}: more than one condition")
    if any(r["boundary_problems"] for r in rows):
        raise ValueError(f"{path}: the builder recorded boundary problems")
    return sorted(rows, key=lambda r: r["idx"])


def encode(tok, row):
    """(token IDs, labels) for one row; labels are -100 on the prompt."""
    problems = boundary_problems(tok, "mistral", GSM8K_SYSTEM, row["question"], row["target"])
    if problems:
        raise ValueError(f"{row['key']}: {problems}")
    prompt = tok.apply_chat_template(build_messages("mistral", GSM8K_SYSTEM, row["question"]), tokenize=False,
                                     add_generation_prompt=True)
    full = tok.apply_chat_template(build_messages("mistral", GSM8K_SYSTEM, row["question"], row["target"]),
                                   tokenize=False)
    p = tok.encode(prompt, add_special_tokens=False)
    ids = tok.encode(full, add_special_tokens=False)
    if ids[:len(p)] != p or len(ids) - len(p) != row["supervised_tokens"]:
        raise ValueError(f"{row['key']}: {len(ids) - len(p)} supervised tokens, the builder recorded "
                         f"{row['supervised_tokens']}")
    if ids[0] != tok.bos_token_id or ids.count(tok.bos_token_id) != 1 or ids[-1] != tok.eos_token_id:
        raise ValueError(f"{row['key']}: expected one BOS at the start and EOS at the end")
    return ids, [-100] * len(p) + assistant_labels(ids[len(p):], row)


def assistant_labels(ids, row):
    """Stage D masks loss in the rendered assistant span without changing context."""
    masked = row["condition"].startswith("masked_greedy_")
    if masked != ("loss_positions" in row):
        raise ValueError("loss mask and condition disagree")
    if not masked:
        return ids
    pos = row["loss_positions"]
    answer = row["answer_start"]
    if (hashlib.sha256(json.dumps(ids).encode()).hexdigest() != row["assistant_sha256"]
            or not 0 < answer < len(ids) - 1 or not pos or pos != sorted(set(pos))
            or any(type(i) is not int or not 0 <= i < len(ids) for i in pos)
            or not 0 <= pos[0] < answer or pos[-(len(ids)-answer):] != list(range(answer, len(ids)))):
        raise ValueError("invalid loss mask, answer missing or assistant tokenization changed")
    labels = [-100] * len(ids)
    for i in pos:
        labels[i] = ids[i]
    return labels


def update_plan(keys, epochs, batch, seed):
    """(updates, ends): updates is a list of key lists; ends[e] is the update count after which e epochs are seen."""
    stream = []
    for e in range(epochs):
        order = list(keys)
        random.Random(f"{ORDER_SEED}:{seed}:epoch{e}").shuffle(order)
        stream += order
    updates = [stream[i:i + batch] for i in range(0, len(stream), batch)]
    ends = {e: math.ceil(e * len(keys) / batch) for e in range(1, epochs + 1)}
    return updates, ends


def warmup_updates(total, ratio):
    return math.ceil(total * ratio)


def lr_at(step, total, warmup, peak):
    """Learning rate of update `step` (0-based), as transformers' get_cosine_schedule_with_warmup gives it."""
    if step < warmup:
        return peak * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return peak * max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def run_update(model, opt, seqs, lr, max_grad_norm, device, autocast):
    """One optimizer update over micro-batches of one sequence. Returns (token-mean loss, gradient norm)."""
    import torch
    import torch.nn.functional as F
    n_tok = sum(sum(x != -100 for x in labels[1:]) for _, labels in seqs)
    if n_tok == 0:
        raise ValueError("an update with no supervised tokens")
    total = 0.0
    for ids, labels in seqs:
        x = torch.tensor([ids], device=device)
        y = torch.tensor(labels[1:], device=device)
        with autocast():
            logits = model(input_ids=x).logits[0, :-1]
        loss = F.cross_entropy(logits.float(), y, ignore_index=-100, reduction="sum") / n_tok
        loss.backward()
        total += loss.item()
    if not math.isfinite(total):
        raise FloatingPointError(f"non-finite loss {total}")
    for g in opt.param_groups:
        g["lr"] = lr
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return total, float(norm)


def save_bf16(model, base, out, shard_bytes=SHARD_BYTES):
    """Write the weights in bf16 with the base model's tensor names, config and tokenizer files."""
    import torch
    from safetensors.torch import save_file
    names = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    sd = model.state_dict()
    if set(sd) != set(names):
        raise ValueError(f"tensor names differ from the base model: {sorted(set(sd) ^ set(names))[:5]}")
    shards, size = [[]], 0
    for k, v in sd.items():
        b = v.numel() * 2
        if shards[-1] and size + b > shard_bytes:
            shards.append([])
            size = 0
        shards[-1].append(k)
        size += b
    out.mkdir(parents=True)
    weight_map, total = {}, 0
    for i, keys in enumerate(shards, 1):
        fname = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        tensors = {k: sd[k].detach().to(torch.bfloat16).contiguous().cpu() for k in keys}
        save_file(tensors, str(out / fname), metadata={"format": "pt"})
        total += sum(t.numel() * 2 for t in tensors.values())
        weight_map.update({k: fname for k in keys})
        del tensors
    (out / "model.safetensors.index.json").write_text(
        json.dumps(dict(metadata=dict(total_size=total), weight_map=weight_map), indent=2) + "\n")
    for f in COPY_FILES:
        shutil.copy2(base / f, out / f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("condition", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--examples", type=int, default=N_EXAMPLES, help="required number of distinct examples")
    args = ap.parse_args(argv)
    out, partial = args.out, args.out.with_name(args.out.name + ".partial")
    if (out / "train_summary.json").exists():
        print(f"SKIP {out} is already complete", flush=True)
        return 0
    if out.exists():
        raise SystemExit(f"{out} exists without train_summary.json; check it by hand")
    if partial.exists():
        raise SystemExit(f"preserving interrupted run {partial}; use a fresh output path for a new training run")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = args.root / MODEL
    rows = load_rows(args.condition, n=args.examples)
    tok = AutoTokenizer.from_pretrained(base)
    data = {r["key"]: encode(tok, r) for r in rows}
    keys = [r["key"] for r in rows]
    updates, ends = update_plan(keys, HP["epochs"], HP["batch"], args.seed)
    total = len(updates)
    warmup = warmup_updates(total, HP["warmup_ratio"])
    save_at = {ends[e]: e for e in HP["save_epochs"]}
    lengths = [len(ids) for ids, _ in data.values()]
    supervised = [sum(x != -100 for x in labels) for _, labels in data.values()]
    config = dict(condition=rows[0]["condition"], input=str(args.condition), input_sha256=file_sha256(args.condition),
                  base_model=str(base), base_index_sha256=file_sha256(base / "model.safetensors.index.json"),
                  hyperparameters=HP, seed=args.seed, order_seed=ORDER_SEED, examples=len(rows), updates=total,
                  warmup_updates=warmup, save_at_update={str(u): e for u, e in save_at.items()},
                  sequence_tokens=dict(mean=sum(lengths) / len(lengths), max=max(lengths)),
                  supervised_tokens=dict(total=sum(supervised), mean=sum(supervised) / len(supervised)),
                  versions=dict(python=platform.python_version(), torch=torch.__version__,
                                transformers=transformers.__version__),
                  node=platform.node(), gpu=torch.cuda.get_device_name(0), job=os.environ.get("SLURM_JOB_ID"))
    partial.mkdir(parents=True)
    (partial / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    (partial / "plan.json").write_text(json.dumps(updates) + "\n")
    print("CONFIG", json.dumps({k: v for k, v in config.items() if k != "hyperparameters"}), flush=True)

    torch.manual_seed(args.seed)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32, device_map="cuda",
                                                 attn_implementation=HP["attn_implementation"])
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    if not all(p.dtype == torch.float32 for p in model.parameters()):
        raise TypeError("master weights are not all fp32")
    print(f"LOADED in {time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / GB:.1f} GiB", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], betas=tuple(HP["betas"]), eps=HP["eps"],
                            weight_decay=HP["weight_decay"], fused=True)
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    dev = torch.device("cuda")
    t_train, saves = time.time(), {}
    with open(partial / "train_log.jsonl", "w", encoding="utf-8") as logf:
        for step, batch in enumerate(updates):
            t = time.time()
            lr = lr_at(step, total, warmup, HP["lr"])
            seqs = [data[k] for k in batch]
            loss, norm = run_update(model, opt, seqs, lr, HP["max_grad_norm"], dev, autocast)
            rec = dict(update=step + 1, lr=lr, loss=loss, grad_norm=norm, sequences=len(seqs),
                       tokens=sum(len(ids) for ids, _ in seqs),
                       supervised=sum(sum(x != -100 for x in lab[1:]) for _, lab in seqs),
                       seconds=time.time() - t, peak_gib=torch.cuda.max_memory_allocated() / GB)
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print("UPDATE", json.dumps(rec), flush=True)
            if step + 1 in save_at:
                t = time.time()
                e = save_at[step + 1]
                save_bf16(model, base, partial / f"ckpt_e{e}")
                saves[e] = dict(update=step + 1, seconds=time.time() - t)
                print(f"SAVED ckpt_e{e} after update {step + 1} in {saves[e]['seconds']:.0f}s", flush=True)
    summary = dict(train_seconds=time.time() - t_train, load_seconds=t_train - t0, saves=saves,
                   peak_gib=torch.cuda.max_memory_allocated() / GB, finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    (partial / "train_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    partial.rename(out)
    print("DONE", out, json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
