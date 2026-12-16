"""GPU smoke test, scoring parity preview: vllm-extras venv (container transformers 5.5.4), one GPU, `apptainer exec --nv`.

Teacher-forces the sequences smoke_vllm.py scored, with Transformers in fp32 and then bf16, and compares the per-token
log-probabilities with vLLM's prompt_logprobs. This only measures the size of the differences. The plan's parity test
(8 short cases, deletion candidates, agreement on unambiguous winners) is separate work.

usage: python -I smoke_parity.py <root> <vllm_scores.json>
"""
import json, statistics, sys, time
from pathlib import Path

import torch, transformers
from transformers import AutoModelForCausalLM

root, src = Path(sys.argv[1]), Path(sys.argv[2])
d = json.loads(src.read_text())
print(f"transformers {transformers.__version__} torch {torch.__version__}; {len(d['seqs'])} sequences from vLLM {d['vllm']}")
t = time.time()
model = AutoModelForCausalLM.from_pretrained(root / "models/Qwen2.5-7B-Instruct", dtype=torch.float32, device_map="cuda",
                                             attn_implementation="sdpa").eval()
print(f"Qwen loaded in fp32 in {time.time() - t:.0f}s", flush=True)


def logprobs(seq):
    ids = torch.tensor([seq], device="cuda")
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0, :-1].float()
    return [None] + torch.log_softmax(logits, -1).gather(1, ids[0, 1:, None])[:, 0].tolist()


hf = {"fp32": [logprobs(s) for s in d["seqs"]]}
model.to(torch.bfloat16)
hf["bf16"] = [logprobs(s) for s in d["seqs"]]

print("\nper sequence, response tokens only (after the prompt): max |diff|, mean |diff|, |diff of summed log-prob|")
for name, a, b in (("vLLM bf16 vs HF fp32", d["vllm_logprobs"], hf["fp32"]),
                   ("HF bf16 vs HF fp32  ", hf["bf16"], hf["fp32"]),
                   ("vLLM bf16 vs HF bf16", d["vllm_logprobs"], hf["bf16"])):
    cells = []
    for m, u, v in zip(d["meta"], a, b):
        diffs = [abs(x - y) for x, y in zip(u[m["prompt_len"]:], v[m["prompt_len"]:])]
        cells.append(f"{max(diffs):.3f}/{statistics.mean(diffs):.4f}/{abs(sum(u[m['prompt_len']:]) - sum(v[m['prompt_len']:])):.3f}")
    print(f"{name}  " + "  ".join(cells))
print("\nresponse lengths:", [len(s) - m["prompt_len"] for s, m in zip(d["seqs"], d["meta"])])
print("PARITY PREVIEW DONE")
