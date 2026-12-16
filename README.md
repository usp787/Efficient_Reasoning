# Efficient_Reasoning

**A reproduction of greedy token pruning for reasoning distillation on GSM8K.**
**Status on 16 December 2026 (ET)** — Setup, data checks, GPU smoke tests, a pruning-parity check and a [pruning speed benchmark](#pruning-speed-benchmark) are done. [Teacher sampling and an end-to-end pruning calibration](#teacher-sampling-and-pruning-calibration) were submitted at 13:09 ET. Student accuracy remains unreported.

This repository reproduces published work and does not propose a new method. The target is the Qwen-to-Mistral experiment in [Singh and Hakkani-Tür, ACL 2026, Figure 6b](https://aclanthology.org/2026.acl-long.1419.pdf#page=18). In it, Qwen2.5-7B-Instruct writes GSM8K reasoning traces, and greedy token pruning (the JOINT criterion) shortens them to 90%, 80% and 70% of their reasoning tokens. Mistral-7B-Instruct-v0.3 is then fine-tuned on each version and evaluated on the questions alone. The implementation reference is the authors' code, [iamjanvijay/greedy-token-pruner](https://github.com/iamjanvijay/greedy-token-pruner/tree/6c7e75a66051b8c354755659e02a5993d406447c) at commit `6c7e75a`.

Once the published panel is reproduced, the plan extends the same pruning paths below 70% retention. That asks whether the student loses the benefit of reasoning supervision gradually or abruptly. The protocol, controls and decision rules are in [reproduction_plan.md](reproduction_plan.md).

## Progress

| Stage | Status |
|---|---|
| Protocol | Written: [reproduction_plan.md](reproduction_plan.md) |
| Data, models and authors' code | Downloaded and pinned; every file checked against Hugging Face's hashes |
| Split and replay checks | Passed ([prep/results/check_data.txt](prep/results/check_data.txt)) |
| Chat-format checks | Passed after a Mistral fix ([prep/results/check_tokenizers.txt](prep/results/check_tokenizers.txt)) |
| Python environments | Built on a CPU node; both work on an H200 |
| GPU smoke tests, one H200 | Passed: inference and scoring ([job 12643960](prep/results/er_smoke_gpu_12643960.out)), training after the mslk fix ([12644796](prep/results/er_smoke_gpu_12644796.out), [12644961](prep/results/er_smoke_gpu_12644961.out)) |
| Pruning parity, vLLM against FP32 Transformers, one H200 | Passed on all 67 clear-cut steps ([job 12648679](prep/results/er_prune_parity_12648679.out), [comparison](prep/results/parity_hf_12648679.json)). Slurm marks the job failed because vLLM scores are not reproducible run to run (below) |
| Pruning speed, single steps | Done ([job 12653874](#pruning-speed-benchmark)): a shared-prefix PyTorch BF16 scorer is 2.44 times faster than vLLM, with no clear-cut FP32 disagreement and identical scores on repeat |
| Pruning speed, complete paths | [Job 12662211](#teacher-sampling-and-pruning-calibration) submitted |
| Main teacher sampling | [Job 12662212](#teacher-sampling-and-pruning-calibration) submitted |
| Pruning at scale, student training, evaluation | Not started |

### Pruning speed benchmark

Job `12653874` ran on node d4052 (`gpu-short`, one H200) from 01:31 to 01:41 ET on 16 December and completed. Results are in `~/efficient_reasoning/manifests/bench_12653874/` on Explorer. Speed is summed wall time over the same ten steps, mean of two passes; throughput counts candidates times candidate length.

| Variant | Speedup vs `base` | Logical tokens per second |
|---|---:|---:|
| `base` (vLLM) | 1.00 | 31,600 |
| `no_decode`, `observed`, `flat` (cumulative) | 1.09, 1.14, 1.25 | 39,500 for `flat` |
| `packed`, `flat32`, `flat64` | No gain over `flat` (1.01, 1.00, 1.00 vs parent) | |
| `dense` (PyTorch BF16) | 1.17 | 36,900 |
| `shared` (PyTorch BF16, prefix reuse) | **2.44** (2.09 vs `dense`) | **77,000** |

- **No variant disagreed with FP32 on a clear-cut step.** All five steps with an FP32 margin above 0.5 nats agree everywhere. On the five close steps, every vLLM variant picked FP32's second or third choice, `dense` did so on three and `shared` on one. The close steps were chosen partly because vLLM had disagreed with FP32 on them in job 12648679, so this does not show that `shared` is more accurate. On the two freshly scored long steps, candidate totals differ from FP32 by 0.21–0.24 nats on average for vLLM and 0.20–0.21 for `shared`, with maxima of 0.79 and 1.00.
- **The PyTorch scorers are reproducible.** `dense` and `shared` returned bit-identical scores on both passes. vLLM totals moved by up to 0.86 nats between passes in this job, without changing a winner.
- **`shared` used little memory**: 17.3 GiB peak at most, out of 140.
- **vLLM itself ran three times faster here than in the parity job's loop**: 31,600 logical tokens per second, against 9,300–9,900 in job 12648679 on node d4053 with the same settings and the same unit. The cause is open. It may be overhead in the full loop that single steps do not show, or a slower node. [Job 12662211](#teacher-sampling-and-pruning-calibration) tests both.

[bench_prune.py](prep/bench_prune.py) replays ten fixed JOINT deletion steps twice per variant. Eight come from job 12648679, split evenly between clear and close FP32 decisions. Two more use the first step of 250- and 392-token train demonstrations, with fresh FP32 scoring in this job. The local CPU replay verified 508,113 candidate token positions per pass. Each variant considers every remaining token and includes the answer and turn ending in its score. A different winner cannot change the next benchmark input.

| Variant | Compare against | Change being measured |
|---|---|---|
| `base` | Reference timing | vLLM 0.19.1, 16,384-token scheduler budget, one call per state, top-1 plus observed token |
| `no_decode` | `base` | Disable detokenization |
| `observed` | `no_decode` | Request only the observed token with `prompt_logprobs=0` |
| `flat` | `observed` | Read flat log-probability arrays directly after checking token alignment |
| `packed` | `flat` | Submit candidates from all ten states in one call at the same 16,384-token budget |
| `flat32`, `flat64` | `flat`, then `flat32` | Raise the token budget to 32,768, then 65,536, with separate calls per state |
| `dense` | `base` | Whole-backend comparison with [PyTorch BF16 teacher forcing](prep/bench_torch.py), chunked output projection and GPU score reduction |
| `shared` | `dense` | Reuse the KV cache and cumulative reasoning scores for the common prefix of each 32-candidate group |

The [job script](prep/bench_prune.slurm) separates model loads from timing. Timed work includes building candidates, scoring and returning candidate totals to the CPU. Compare summed wall time over the same ten states using `speedup_vs_parent`. The variants share the same input construction and ranking rule. Their speedups need fresh measurement before combining them. This benchmark measures individual steps, so a full 70% pruning run on representative lengths is still needed to revise the pilot budget.

The summary separates FP32 disagreements above 0.5 nats from close decisions and repeat flips. Clear disagreements fail the final check after saving the results. Near-ties remain diagnostic. There is no approximate pruning, deterministic-kernel switch or automatic reranking. The offline [bookkeeping tests](prep/test_bench_prune.py) and [tiny random Qwen2 CPU comparisons](prep/test_bench_torch.py) passed before submission.

To check this run later, use `sacct -j 12653874 --format=JobID,State,Elapsed,ExitCode,Reason` on Explorer. The log is in `/scratch/zha.j/efficient_reasoning/logs/er_prune_bench_12653874.out`. The job saves measurements under `/scratch/zha.j/efficient_reasoning/bench/12653874/` and copies completed phases to `~/efficient_reasoning/manifests/bench_12653874/`. Start with `summary.json` once available. The per-phase JSON files contain timings, candidate totals and winners.

### Teacher sampling and pruning calibration

Both jobs were submitted from `~/efficient_reasoning/submit_20261216_b4064cd6/` at **13:09:51 ET on 16 December**, one H200 each on `gpu-short` with `Requeue=0`. At 13:10:11 both were **PENDING** with `Reason=Priority`. They were left queued under the [Explorer rules](AGENTS.md). Before submission, the offline tests passed on CPU node c0586 (job 12662183): [bookkeeping](prep/test_bench_prune.py), [scorer](prep/test_bench_torch.py), [greedy loop and resume](prep/test_prune_greedy.py) and [teacher selection](prep/test_teacher_sample.py). So did the calibration's freeze step, and a run of the authors' grader through the new sampling code.

**Job 12662211, end-to-end pruning calibration** ([prune_calib.slurm](prep/prune_calib.slurm), [prune_calib.py](prep/prune_calib.py), two-hour limit). It prunes 12 of the authors' published train traces, picked at evenly spaced length quantiles (130–392 tokens, mean 243.5), from 100% to 10% retention with the `shared` scorer. Time to 70% is read off the same path. [prune_greedy.py](prep/prune_greedy.py) is the resumable loop: it saves the deletion path at least every 30 s, and the scorer depends only on the current state. The job also:

- reruns the parity job's vLLM loop on two of its cases, timing `llm.generate` separately from Python post-processing, to locate the threefold gap above;
- rescores the saved path from its midpoint and requires bit-identical results, which is what exact resumption needs;
- profiles a few states per forward pass: prefix, model body and output head (through an optional, off-by-default timing hook in [bench_torch.py](prep/bench_torch.py)). This measures the [optimization ideas](#next-optimization-ideas-for-pytorch-pruning) before any is adopted;
- rescores one visited state per trace in FP32, from early to late steps. Late steps were never checked before;
- logs GPU clocks, power, temperature and throttle reasons every 2 s.

The job exits nonzero after saving if FP32 disagrees on a clear-cut step or the midpoint rescore is not identical. Results: `/scratch/zha.j/efficient_reasoning/calib/12662211/`, copied to `~/efficient_reasoning/manifests/calib_12662211/`. Start with `summary.json`.

**Job 12662212, teacher sampling** ([teacher_sample.slurm](prep/teacher_sample.slurm), [teacher_sample.py](prep/teacher_sample.py), 90-minute limit). It follows plan step 2: 10 samples per train question (6,973 questions) at temperature 0.7 and top-p 1.0, at most 1,536 new tokens, the Appendix B.2 prompt and the authors' engine settings and grader. It writes 7 chunks of 1,000 questions, each with every raw sample, its finish reason and the parse and correctness flags. Then it selects one correct sample per question uniformly at random, seeded by question hash. It applies the authors' filters once, counting each: reasoning of at least 100 characters, then 99th-percentile caps on reasoning, answer and question tokens. Finally it draws a 256-example pilot subset stratified by reasoning length (8 bins of 32). Chunks persist in `/scratch/zha.j/efficient_reasoning/teacher/qwen2.5-7b-instruct_train_n10_t0.7/`, so a later job submitted by hand would resume at the first missing chunk. The accepted pool, the selection summary and the compressed raw samples are copied to `~/efficient_reasoning/manifests/teacher_12662212/`.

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
- **The inference stack runs on an H200.** GPU job 12643960 ran on driver 570.86.15 (CUDA 12.8), and file locks worked on the node. vLLM 0.19.1 served Qwen2.5-7B-Instruct with the paper's prompt and the authors' grader. It answered 8 of 8 train questions correctly with greedy decoding. Sampling 10 answers per question at temperature 0.7 gave 75 of 80 correct and 77 parsed, with no truncation, at about 6,800 output tokens per second.
- **vLLM scores agree with Transformers to bf16 precision.** On 4 teacher responses, vLLM's prompt log-probabilities differed from Transformers in fp32 by at most 0.11 per response token, with a mean of 0.006. Transformers in bf16 differed from fp32 by about the same amount. Scoring a sequence alone instead of in a batch changed one per-token log-probability by up to 0.98; the parity job below traced where that happens and what it does to pruning.
- **Greedy JOINT pruning with vLLM picks the same deletions as FP32 Transformers wherever the choice is clear-cut.** Job 12648679 took the 8 shortest usable published traces (96–150 reasoning tokens) and pruned them to 70% with vLLM in bf16, as the authors' code does: 310 steps and 34,330 candidates. Transformers in fp32 then rescored every candidate at 89 of those steps. The two picked the same deletion at 81 steps. That includes all 67 steps where FP32's best candidate led the runner-up by more than 0.5 nats, a threshold fixed before the run. In the 8 disagreements, FP32's margins were 0.08–0.50 nats, and vLLM always chose FP32's second or third pick. The closest call, at 0.498 nats, fell just under the threshold. Late steps were covered only partly: the 35-minute budget reached step 20 of every case and step 25 of one.
- **vLLM's scores depend on batching and are not reproducible run to run.** The large per-token jumps came back (0.71–1.13 nats). They mostly hit prompt tokens, which JOINT does not score, but scored tokens moved by up to 0.75.
  - Reversing the candidate order moved candidate totals by up to 0.97 nats and never changed the winner in 16 checks.
  - Scoring candidates one at a time moved them by up to 1.68 nats and changed the winner twice. Both were near-ties, with vLLM margins of 0.03 and 0.32 nats.
  - Rescoring an identical batch later moved totals by up to 1.29 nats.

  This nondeterminism is why Slurm marks the job failed. The job's own check reran the authors' pruning function on two cases. On the second it diverged at step 24, where the two best candidates were 0.49 nats apart. With a deterministic stand-in scorer, the two implementations agree exactly. Near-ties are common: 67 of 310 vLLM steps had a margin under 0.5 nats, and greedy pruning follows a different path after any flip. Exact deletion orders therefore cannot be reproduced, so comparisons have to rest on retained text and student accuracy.
- **Our deletion orders diverge early from the published ones.** One case matched all 29 published deletions; the others matched only the first 0–13. The retained 70% shared 33–100% of its tokens with the published version, with a mean of 80%. In the lowest-overlap case, our path deleted a premise sentence, while the published path deleted introductory boilerplate. The cause is open. It may be the nondeterminism above, a different GPU or vLLM version, or the answer text: the published file omits it, so it was rebuilt here as `{"answer": "<gold>"}`.
- **FP32 master weights fit on one H200, at about 1.3 times the cost of pure bf16.** The probe used plain PyTorch mixed precision: fp32 weights, bf16 autocast, fp32 AdamW states and gradient checkpointing. Peak memory was 108 GiB for one 2,048-token sequence and 122 GiB for 16, with 130 GiB reserved out of 140. Throughput was best at small micro-batches: about 5,700 tokens per second at 1 sequence and 4,900 at 2, falling to 2,300 at 16. Pure bf16 reached 7,400. So use micro-batches of 1–2 with gradient accumulation.
- **The training stack runs on an H200, with room to spare.** With `MSLK_PYTHON_ONLY=1`, every import works and Mistral loads in 37 s. One train example passes the boundary checks, and its assistant-only loss falls after one AdamW step. In a memory probe without Axolotl, full-parameter BF16 training with AdamW states in bf16 peaked at 54 GiB for one 2,048-token sequence. With gradient checkpointing, 16 sequences of 2,048 tokens peaked at 62 GiB and took 4.4 s per step, about 7,400 tokens per second; the H200 has 140 GiB. Pure bf16 weights cannot record updates much smaller than about 1/256 of their own size, so at the plan's learning rate of `5e-6` many updates would be lost. **Decision (15 December 2026): train with bf16 compute and fp32 master weights.**
- **Mistral needs more tokens.** It spends about 12% more tokens than Qwen on the same reasoning (range 4–25%). Retention targets are therefore measured in Mistral tokens, as step 4 of the plan requires.

### Caveats to carry forward

- 8 of the authors' 100 published "train" demonstration traces are dev-split questions, and 3 contain Unicode replacement characters. Use them for analysis only, never as training data.
- Before any training run, assert the boundary checks in [prep/chat_format.py](prep/chat_format.py) on the materialized SFT data. Mistral has no pad token.
- Launch Axolotl with the training environment first on `PATH` and `--launcher python` (see [prep/setup_envs.slurm](prep/setup_envs.slurm)). Otherwise the container's own Accelerate is used.
- Axolotl 0.21.1's `bf16: true` loads the weights in bf16, with no fp32 master copy. The training config must use a route that keeps fp32 master weights; which one is still to be settled.
- **Pruning is much slower than the plan assumed.** Update, 16 December: benchmark 12653874 measured 31,600 tokens per second for vLLM and 77,000 for the shared-prefix scorer on single steps. If complete paths run at that speed, the pilot to 70% takes about 5.6 H200-hours and the full 6,650 examples about 144, close to the paper's time per example. Job 12662211 measures complete paths. The original estimate follows. vLLM scored about 9,500 tokens per second. The smallest case, whose steps mostly fit in one 16,384-token batch, reached 15,800. The 100 published traces average 245 reasoning tokens. At 9,500 tokens per second, traces like those take about 635 s each to prune to 70% and 1,040 s to prune to 10%. Pruning the 256-example pilot to 70% would take about 45 H200-hours, against the plan's estimate of 5.12. The full 6,650 examples would take about 1,170 H200-hours. That is roughly 9 times the per-example time the paper reports, if the published traces are representative. Throughput needs work before scaling: larger batches, several examples per scoring call, and cheaper log-probability output.
- Also set `MSLK_PYTHON_ONLY=1` for the training environment. The only CUDA 12 build of mslk, which xformers pulls in, was compiled for an older torch. Its native library does not load with torch 2.14.1, which breaks torchao, peft and every model load in transformers. The switch skips that library; the kernels it holds (float8, nvfp4, Blackwell attention) are not used by BF16 training.
- Compute runs on Northeastern's Explorer cluster, which is under an MGHPCC cooling-related capacity reduction. The temporary rules in [AGENTS.md](AGENTS.md) apply until Research Computing announces that the issue is resolved.

## Layout

| Path | Contents |
|---|---|
| [reproduction_plan.md](reproduction_plan.md) | Experiment plan and decision rules |
| [prep/](prep/) | Download scripts, environment setup job, GPU smoke test, pruning-parity job, chat-format helper, data and tokenizer checks, manifests and check outputs |
| `literature_review_*.md` | Background literature reviews written before the reproduction was chosen |
| [AGENTS.md](AGENTS.md) | Temporary instructions for running jobs on Explorer |

The checks run on a CPU from local copies of the pinned data and tokenizer files:

```bash
python -I prep/check_data.py <copy root>                       # data/raw/... and repos/greedy-token-pruner/...
python -I prep/check_tokenizers.py <copy root> <tokenizer root> # once per transformers version in use
```

Both exit with status 1 if any check fails.

## Next Optimization Ideas for PyTorch Pruning

In benchmark `12653874`, the shared-prefix PyTorch BF16 scorer (`shared` in [prep/bench_torch.py](prep/bench_torch.py)) reached **~77.0k logical tokens/s** (6.60 s mean per pass, **2.44×** faster than `base` and **2.09×** faster than `dense`), with **0 clear misses**, **0 repeat flips**, and only **1 close miss** (compared to 5 across all vLLM variants and 3 for `dense`). In contrast, vLLM tuning plateaued at **1.26×** (`packed` / `flat64`).

Before scaling toward the full 6,650-example sweep, the following lossless optimizations on `shared` are worth benchmarking:

- **Reduce `lm_head` + `log_softmax` memory bandwidth.** In `target_logprobs` ([prep/bench_torch.py](prep/bench_torch.py)), Qwen2.5's 152,064-token vocabulary is projected in 1,024-token chunks and materialized as full FP32 `log_softmax` tensors in HBM before gathering one target entry per position. Try increasing `chunk` (an H200 has 140 GiB VRAM), replacing `log_softmax` + `gather` with `-F.cross_entropy(..., reduction="none")`, or testing a fused linear cross-entropy kernel (e.g., Liger-Kernel) that avoids materializing the full vocabulary logits in HBM.
- **Increase GPU utilization on short suffixes and late steps.** With a fixed `tile=32`, later deletion positions (and late pruning steps near 10% retention) leave only ~10–50 suffix tokens per candidate (~300–1,600 tokens per forward pass), which underutilizes an H200. Test adaptive tile sizes, batching short suffix tiles across multiple examples in parallel, and `torch.compile` on the model forward. Also verify which SDPA kernel is dispatched when `past_key_values` is passed for rectangular causal attention (ensure it does not fall back from FlashAttention to a slower path).
- **Run a short end-to-end calibration first.** Because `12653874` timed individual fixed steps (with the 250- and 392-token examples at step 0), measure `shared` over complete 100% → 70% → 10% pruning trajectories on 4–8 representative-length traces before locking the final dataset size (full 6,650 examples vs. a fixed scaled subset).

**Review, 16 December.** The first two ideas are deferred until the profile in job 12662211 shows where the time goes. The third is adopted as that job.

- *Output head.* The vocabulary projection is about 1.1 of the 15 GFLOP per token, roughly 7%, and runs only on scored positions. Writing and reading the FP32 log-softmax costs about 1.2 MB per scored token, a few tens of GB/s at current rates against 4.8 TB/s of HBM bandwidth, so the head is unlikely to be bandwidth-bound. `F.cross_entropy` on BF16 logits would compute the log-softmax in BF16, which is too coarse for near-ties of a few hundredths of a nat. Upcasting first materializes FP32 logits again. A fused kernel such as Liger adds a dependency to the frozen environment for at most that 7%.
- *Short tiles.* The late tiles are small: about 300–1,600 tokens per forward. Larger tiles in that region are not free, though: each row recomputes from its tile start, so a tile of T rows adds about T/2 recomputed tokens per row. Batching tiles from several examples needs ragged caches. `torch.compile` with `DynamicCache` and changing shapes risks recompilation, and it would change numerics. SDPA cannot use its Flash backend when an explicit mask is passed, as it is here with a prefix cache. Attention is only a few percent of the work at these lengths, though, so the fallback costs little unless it reaches the math kernel.
