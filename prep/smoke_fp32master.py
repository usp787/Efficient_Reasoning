"""Memory probe for the chosen training precision, bf16 compute with fp32 master weights: training env (axolotl-0.21.1
venv, run with MSLK_PYTHON_ONLY=1), one GPU, `apptainer exec --nv`.

Mistral-7B-Instruct-v0.3 loaded in fp32, forward under torch.autocast(bfloat16), fused AdamW with fp32 states, gradient
checkpointing, B x 2048 random tokens: peak memory and seconds per step. This is plain PyTorch AMP, what HF Trainer
does with an fp32 model and bf16=True. Axolotl 0.21.1's `bf16: true` instead loads the weights in bf16 (no fp32
master copy), so the training config needs another route to this precision; the probe tells whether it fits at all.
An OOM is model memory exhaustion, not a scheduler failure.

usage: python -I smoke_fp32master.py <root>
"""
import sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

root, GB = Path(sys.argv[1]), 2 ** 30
t = time.time()
model = AutoModelForCausalLM.from_pretrained(root / "models/Mistral-7B-Instruct-v0.3", dtype=torch.float32,
                                             device_map="cuda", attn_implementation="sdpa")
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.train()
assert all(p.dtype == torch.float32 for p in model.parameters())
print(f"Mistral loaded in fp32 in {time.time() - t:.0f}s: {torch.cuda.memory_allocated() / GB:.1f} GiB allocated", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=5e-6, fused=True)

print("== fp32 master weights + bf16 autocast, AdamW fp32 states, gradient checkpointing, seq len 2048, random tokens")
print(" B  tokens/step  peak_alloc_GiB  peak_reserved_GiB  sec/step  status")
for B in (1, 2, 4, 8, 16):
    x = torch.randint(0, model.config.vocab_size, (B, 2048), device="cuda")
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    times = []
    try:
        for _ in range(2):  # the second step is timed with optimizer state already allocated
            torch.cuda.synchronize(); t = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, labels=x).loss
            loss.backward()
            opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); times.append(time.time() - t)
        status = "ok"
    except torch.cuda.OutOfMemoryError:
        opt.zero_grad(set_to_none=True)
        status = "OOM (model memory exhaustion)"
    print(f"{B:2d}  {B * 2048:11d}  {torch.cuda.max_memory_allocated() / GB:14.1f}  {torch.cuda.max_memory_reserved() / GB:17.1f}  "
          f"{times[-1] if status == 'ok' else float('nan'):8.2f}  {status}", flush=True)
    del x
    if status != "ok":
        break
print("FP32-MASTER PROBE DONE")
