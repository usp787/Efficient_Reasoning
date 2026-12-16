# Efficient_Reasoning

**A reproduction of greedy token pruning for reasoning distillation on GSM8K.**
**Status, 15 December 2026: setup and data checks are done. No student model has been trained yet, so there are no accuracy results.**

This repository reproduces published work and does not propose a new method. The target is the Qwen-to-Mistral experiment in [Singh and Hakkani-Tür, ACL 2026, Figure 6b](https://aclanthology.org/2026.acl-long.1419.pdf#page=18). In it, Qwen2.5-7B-Instruct writes GSM8K reasoning traces, and greedy token pruning (the JOINT criterion) shortens them to 90%, 80% and 70% of their reasoning tokens. Mistral-7B-Instruct-v0.3 is then fine-tuned on each version and evaluated on the questions alone. The implementation reference is the authors' code, [iamjanvijay/greedy-token-pruner](https://github.com/iamjanvijay/greedy-token-pruner/tree/6c7e75a66051b8c354755659e02a5993d406447c) at commit `6c7e75a`.

Once the published panel is reproduced, the plan extends the same pruning paths below 70% retention. That asks whether the student loses the benefit of reasoning supervision gradually or abruptly. The protocol, controls and decision rules are in [reproduction_plan.md](reproduction_plan.md).

## Progress

| Stage | Status |
|---|---|
| Protocol | Written: [reproduction_plan.md](reproduction_plan.md) |
| Data, models and authors' code | Downloaded and pinned; every file checked against Hugging Face's hashes |
| Split and replay checks | Passed ([prep/results/check_data.txt](prep/results/check_data.txt)) |
| Chat-format checks | Passed after a Mistral fix ([prep/results/check_tokenizers.txt](prep/results/check_tokenizers.txt)) |
| Python environments | Built on a CPU node; import test on a GPU node still to do |
| GPU smoke tests: driver, scoring parity, memory | Not started. Waiting for Explorer compute capacity |
| Teacher sampling, pruning, student training, evaluation | Not started |

### Pinned inputs

| Role | Asset | Revision |
|---|---|---|
| Teacher and pruner | [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | `a09a354` |
| Student | [mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3), HF-format shards | `c170c70` |
| Frozen split, 6,973 train / 500 dev / 1,319 test | [greedy-token-pruner/gsm8k](https://huggingface.co/datasets/greedy-token-pruner/gsm8k) | `98959e5` |
| Comparison copies | [iamjanvijay/gsm8k](https://huggingface.co/datasets/iamjanvijay/gsm8k), [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | `81e943f`, `740312a` |
| Generation and scoring | vLLM 0.19.1 Apptainer image, plus a small extras venv | sha256 `8666f74b…` |
| Training | Axolotl 0.21.1, torch 2.14.1+cu126, transformers 5.20.1 | [freeze](prep/manifests/axolotl-0.21.1-freeze.txt) |

The full file-level manifest is [prep/manifests/assets.json](prep/manifests/assets.json).

### What the checks established

- **The split is consistent.** The two GSM8K releases match in every question and answer. No question appears in two splits. Train plus dev is exactly openai/gsm8k train, and test is exactly openai test.
- **The plan's Section 1 table reproduces exactly.** That table tracks symbolic-math tokens along the authors' 100 published deletion orders.
- **Mistral's chat template drops the system instruction.** The pinned template inserts the instruction only when the user turn comes last, so it disappears once the assistant response is appended. All 100 test examples were affected, and answer-only targets would have received zero supervised tokens. Folding the instruction into the user turn for Mistral reproduces the inference prompt exactly. With that fix, prompt and target boundaries pass on all 100 examples under transformers 5.5.4 and 5.20.1 ([prep/chat_format.py](prep/chat_format.py)).
- **Mistral needs more tokens.** It spends about 12% more tokens than Qwen on the same reasoning (range 4–25%). Retention targets are therefore measured in Mistral tokens, as step 4 of the plan requires.

### Caveats to carry forward

- 8 of the authors' 100 published "train" demonstration traces are dev-split questions, and 3 contain Unicode replacement characters. Use them for analysis only, never as training data.
- Before any training run, assert the boundary checks in [prep/chat_format.py](prep/chat_format.py) on the materialized SFT data. Mistral has no pad token.
- Launch Axolotl with the training environment first on `PATH` and `--launcher python` (see [prep/setup_envs.slurm](prep/setup_envs.slurm)). Otherwise the container's own Accelerate is used.
- Compute runs on Northeastern's Explorer cluster, which is under an MGHPCC cooling-related capacity reduction. The temporary rules in [AGENTS.md](AGENTS.md) apply until Research Computing announces that the issue is resolved.

## Layout

| Path | Contents |
|---|---|
| [reproduction_plan.md](reproduction_plan.md) | Experiment plan and decision rules |
| [prep/](prep/) | Download scripts, environment setup job, chat-format helper, data and tokenizer checks, manifests and check outputs |
| `literature_review_*.md` | Background literature reviews written before the reproduction was chosen |
| [AGENTS.md](AGENTS.md) | Temporary instructions for running jobs on Explorer |

The checks run on a CPU from local copies of the pinned data and tokenizer files:

```bash
python -I prep/check_data.py <copy root>                       # data/raw/... and repos/greedy-token-pruner/...
python -I prep/check_tokenizers.py <copy root> <tokenizer root> # once per transformers version in use
```

Both exit with status 1 if any check fails.
