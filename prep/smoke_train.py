"""GPU smoke test, training side: axolotl-0.21.1 venv on the vLLM container's Python, one GPU, `apptainer exec --nv`.

1. Imports the training stack on a GPU node. Job 12640624 could not do this on a CPU node: torchao loads mslk.so,
   which links the NVIDIA driver libraries. Runs a bf16 matmul.
2. Loads the pinned Mistral-7B-Instruct-v0.3 student in bf16, checks one GSM8K train example with
   chat_format.boundary_problems, computes the assistant-only loss, backpropagates and takes one AdamW step.
3. Memory probe for full-parameter BF16 training, without Axolotl: B x 2048 random tokens, forward + backward +
   AdamW step, peak memory and time per configuration. Pure bf16 (AdamW states in bf16, no fp32 master weights);
   an Axolotl config may differ. An OOM here is model memory exhaustion, not a scheduler failure.

usage: python -I smoke_train.py <root>     (exit 1 if anything in steps 1-2 fails; probe OOMs are reported, not failures)
"""
import importlib, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir; chat_format.py lives here
from chat_format import GSM8K_SYSTEM, boundary_problems, build_messages

root = Path(sys.argv[1])
GB = 2 ** 30

# 1. imports
versions, failures = {}, []
for name in ("torch", "transformers", "peft", "trl", "accelerate", "torchao", "xformers", "xformers.ops",
             "liger_kernel", "bitsandbytes", "axolotl", "axolotl.cli.main"):
    try:
        versions[name] = getattr(importlib.import_module(name), "__version__", "-")
    except Exception as e:  # keep going: one broken kernel package should not hide the rest of the test
        failures.append(f"import {name}: {type(e).__name__}: {e}")
print("IMPORTS", {k: v for k, v in versions.items() if v != "-"}, "failed:", failures or "none", flush=True)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import pyarrow.parquet as pq

assert torch.cuda.is_available(), "CUDA not available inside the container"
dev = torch.device("cuda")
print(f"torch {torch.__version__} cuda {torch.version.cuda} device {torch.cuda.get_device_name(0)} "
      f"capability {torch.cuda.get_device_capability(0)} total {torch.cuda.get_device_properties(0).total_memory / GB:.1f} GiB")
a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
b = a @ a  # warm-up: without it cuBLAS start-up was timed too, and job 12643960 reported 7 TFLOP/s
torch.cuda.synchronize(); t = time.time()
for _ in range(20):
    b = a @ a
torch.cuda.synchronize()
print(f"bf16 matmul OK: {20 * 2 * 4096 ** 3 / (time.time() - t) / 1e12:.0f} TFLOP/s (rough)", flush=True)
del a, b

# 2. student: boundaries, assistant-only loss, one optimizer step
path = root / "models/Mistral-7B-Instruct-v0.3"
tok = AutoTokenizer.from_pretrained(path)
row = pq.read_table(root / "data/raw/greedy-token-pruner__gsm8k/data/train-00000-of-00001.parquet").to_pylist()[0]
reasoning, final = row["answer"].split("####")
target = reasoning.strip() + "\n\n" + '{"answer": "%s"}' % final.strip().replace(",", "")
problems = boundary_problems(tok, "mistral", GSM8K_SYSTEM, row["question"], target)
assert not problems, problems
prompt = tok.apply_chat_template(build_messages("mistral", GSM8K_SYSTEM, row["question"]), tokenize=False, add_generation_prompt=True)
full = tok.apply_chat_template(build_messages("mistral", GSM8K_SYSTEM, row["question"], target), tokenize=False)
p_ids, f_ids = tok.encode(prompt, add_special_tokens=False), tok.encode(full, add_special_tokens=False)
labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
print(f"boundary checks OK: {len(p_ids)} prompt tokens, {len(f_ids) - len(p_ids)} supervised (last: {tok.convert_ids_to_tokens(f_ids[-1])!r})")

t = time.time()
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
model.config.use_cache = False
print(f"Mistral loaded in {time.time() - t:.0f}s: {sum(p.numel() for p in model.parameters()) / 1e9:.2f} B params, "
      f"{torch.cuda.memory_allocated() / GB:.1f} GiB allocated", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=5e-6, fused=True)
model.train()
ids = torch.tensor([f_ids], device=dev)
loss = model(input_ids=ids, labels=torch.tensor([labels], device=dev)).loss
loss.backward()
opt.step(); opt.zero_grad(set_to_none=True)
assert torch.isfinite(loss), loss
with torch.no_grad():
    loss2 = model(input_ids=ids, labels=torch.tensor([labels], device=dev)).loss
print(f"assistant-only loss {loss.item():.4f} -> {loss2.item():.4f} after one AdamW step (lr 5e-6); "
      f"peak {torch.cuda.max_memory_allocated() / GB:.1f} GiB", flush=True)

# 3. memory probe
print("\n== memory probe: full-parameter bf16, AdamW (bf16 states), seq len 2048, random tokens")
print("checkpointing  B  tokens/step  peak_alloc_GiB  peak_reserved_GiB  sec/step  status")
vocab = model.config.vocab_size
for ckpt, sizes in ((True, (1, 4, 8, 16)), (False, (1, 4))):
    if ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()
    for B in sizes:
        x = torch.randint(0, vocab, (B, 2048), device=dev)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            times = []
            for _ in range(2):  # the second step is timed with optimizer state already allocated
                torch.cuda.synchronize(); t = time.time()
                model(input_ids=x, labels=x).loss.backward()
                opt.step(); opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize(); times.append(time.time() - t)
            status = "ok"
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            status = "OOM (model memory exhaustion)"
        print(f"{str(ckpt):13s} {B:2d}  {B * 2048:11d}  {torch.cuda.max_memory_allocated() / GB:14.1f}  "
              f"{torch.cuda.max_memory_reserved() / GB:17.1f}  {times[-1] if status == 'ok' else float('nan'):8.2f}  {status}", flush=True)
        del x
        if status != "ok":
            break
print("\nTRAIN SMOKE OK" if not failures else "\nTRAIN SMOKE FAILED: " + "; ".join(failures))
sys.exit(1 if failures else 0)
