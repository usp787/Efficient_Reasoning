# Efficient_Reasoning

**A reproduction of greedy token pruning for reasoning distillation on GSM8K.**
**29 December 2026 (ET)** — The [held-out GSM8K evaluation](prep/results/gsm8k_test.md) is complete. At 50% retention, greedy beat random pruning with protected digits and operators by **4.40 percentage points** and generated **33.5 more tokens per answer**. At 70% the estimated lead was 1.16 points and the adjusted interval included zero. Untouched Mistral scored 47.84%, above every pruned student. A separate [dev analysis](prep/results/gsm8k_test.md#what-changes-under-an-output-cap) explores how the ranking changes with the output budget.

This repository reproduces published work and does not propose a new method. The target is the Qwen-to-Mistral experiment in [Singh and Hakkani-Tür, ACL 2026, Figure 6b](https://aclanthology.org/2026.acl-long.1419.pdf#page=18). In it, Qwen2.5-7B-Instruct writes GSM8K reasoning traces, and greedy token pruning (the JOINT criterion) shortens them to 90%, 80% and 70% of their reasoning tokens. Mistral-7B-Instruct-v0.3 is then fine-tuned on each version and evaluated on the questions alone. The implementation reference is the authors' code, [iamjanvijay/greedy-token-pruner](https://github.com/iamjanvijay/greedy-token-pruner/tree/6c7e75a66051b8c354755659e02a5993d406447c) at commit `6c7e75a`.

The scaled replication uses 1,024 training questions and extends the pruning paths below 70% retention. The [sparse measurements](prep/results/stage_c2.md) show steep losses without establishing a discrete threshold. The protocol, controls and decision rules are in [reproduction_plan.md](reproduction_plan.md).

**Training data audit.** The [decimal and operator audit](prep/results/math_guard.md) traces damage to original token positions and compares two low-cost fixes on CPU. The accuracy tables still refer to the original pruning policies. The [three new guarded random students](#guarded-random-at-50) were submitted for dev evaluation.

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
| Pruning speed, complete paths | Done ([job 12662211](#calibration-result)): 78,600 logical tokens per second end to end; about 80 s per example to 70% and 128 s to 10% |
| Main teacher sampling | Done ([job 12662212](#teacher-sampling-and-pruning-calibration)): 6,659 accepted examples, against 6,650 in the paper |
| Pilot pruning, 256 examples to one kept token | [Jobs 12665155 and 12665156](#pilot-pruning-jobs) completed all 256 paths in 9.03 H200-hours of scoring. Job 12709525 built the Mistral snapshots and random controls. |
| Full-reasoning SFT, seed 0 | On 500 dev questions, epoch 5 reached 42.4% at 256 examples, 54.0% at 1,024, 58.2% at 2,048 and 62.8% at 4,096. Untouched Mistral scored 41.8%. |
| Full-reasoning SFT, 6,659 examples | [First observed sustained GPU downclocking](#first-observed-sustained-gpu-downclocking) on d4053. Training stopped after update 998 of 1,190 with four complete checkpoints. |
| Stage A closeout and Stage B_1 | [All 11 jobs completed](#stage-a-closeout-and-stage-b_1) by 04:38:52 ET on 21 December. |
| Stage B_2 | [All six jobs completed](#stage-b_2) by 23:01:46 ET on 21 December. |
| Stage B_3 and C | [All 13 jobs completed](#stage-b_3-and-c) by 04:34:34 ET on 25 December. |
| C follow-up and Stage D | All 15 students completed, including six in [recovery](#confirmation-recovery). See [midpoints and masking](prep/results/stage_c2.md) and [three-seed results and GPU costs](prep/results/stage_confirm.md). |
| GSM8K test | [All four jobs completed](#held-out-gsm8k-evaluation). Verified 22,423 predictions, two primary and 34 secondary contrasts. [Results and replay](prep/results/gsm8k_test.md) |

### First observed sustained GPU downclocking

**19 December 2026, 16:17:12–19:21:12 ET · Explorer `gpu` · job `12728815` · d4053 · one H200.** This was the project's first sustained drop in GPU clock speed confirmed by telemetry. Earlier slow runs lacked the measurements needed to establish a cause. The preceding 6,659-example job `12715723` on d4052 failed while reading JSONL. Commit `540da89` fixed the Unicode line-separator handling, and `12728815` loaded all 6,659 examples.

| Full-reasoning training metric | 4,096 examples · d4054 · `12715722` | 6,659 examples · d4053 · `12728815` |
|---|---:|---:|
| Median SM clock | 1,980 MHz | **360 MHz** |
| Median power draw | 627 W | 232 W |
| Median GPU utilization | 98% | 100% |
| Busy samples at or below 450 MHz | 0 / 265 | 1,019 / 1,050 |
| Median time per optimizer update | 3.88 s | 10.79 s |
| Training tokens per second | 2,841 | 1,021 |

The GPU statistics use 10-second samples during training with utilization at least 90% and memory use at least 100,000 MiB. Throughput divides total input tokens by summed update time. Both jobs used the same training recipe. The raw measurements are in `~/efficient_reasoning/manifests/scale_<job_id>/{gpu.csv,train_log.jsonl}` on Explorer.

**Why the run stopped.** The [training wrapper](prep/scale_sft.slurm) reached its 10,888-second training timeout. Slurm recorded `FAILED`, `ExitCode=124:0`, `Reason=ReqNodeNotAvail` and elapsed time 03:04:00 against a four-hour allocation. The job had acquired the GPU and trained for hours. The same reason also appears on the completed reference job. The last logged update was 998. The last saved model was epoch 4 at update 952 under `/scratch/zha.j/efficient_reasoning/sft_runs/scale_v1/train/full_n6659_s0.partial/`. The BF16 checkpoints support evaluation. They lack the optimizer state for exact continuation.

**Cause remains open.** The log lacks temperature, enforced power limit and throttle flags. It cannot establish a link to MGHPCC cooling or a permanent fault on d4053. On 19 December the [NEU RC status page](https://rc.northeastern.edu/status-updates/) described Explorer as fully operational. We found no explicit resolution notice for this cooling issue. The [temporary operating rules](AGENTS.md) remain in effect.

### Stage A closeout and Stage B_1

Slurm recorded the [batch](prep/submit_stage_b1.py) at **20:36:30–20:36:32 ET on 19 December 2026** (`sacct Submit`). The login node's submission log in `~/efficient_reasoning/submit_20261219_b1_c74f56d0/submitted.tsv` reads 20:38:05–20:38:07 ET. CPU preflight started on c0659 at 20:37:06 ET by the compute node's clock. All 12 weight shards from epochs 1–4 were hard-linked into `old6659/` for evaluation. The ten downstream jobs initially waited for `Dependency`.

Slurm confirmed `Requeue=0` for every job and `ExcNodeList=d4053` for all GPU jobs. The [new wrapper](prep/stage_b1.slurm) uses the allocation end time and samples GPU clocks, temperature, enforced power limit and throttle flags every five seconds.

| Slurm job | Partition | Work after successful prerequisites |
|---|---|---|
| `12735355` | short | [Preflight](prep/stage_b1_preflight.slurm), protect the four existing checkpoints, verify inputs and reproduce the pilot cuts |
| `12735356` | gpu-short | Evaluate epochs 1–4 of the interrupted run and train the 1,024-example answer-only control |
| `12735357`–`12735360` | gpu | [Prune 768 additional traces](prep/stage_b1.py) in four shards, reuse 256 pilot paths and score surprisal on all 1,024 |
| `12735361` | short | Merge the shards and verify the three datasets in both tokenizer environments |
| `12735362`, `12735363`, `12735364` | gpu-short | Train and evaluate Greedy JOINT, uniform random and surprisal, respectively |
| `12735365` | short | [Compare paired dev predictions](prep/stage_b1_compare.py) and report retained reasoning gain |

Stage B_1 starts only if the 1,024-example full student beats both answer-only and untouched Mistral with paired 95% intervals above zero. This scaled comparison targets 70% of **Mistral reasoning tokens** and matches the controls to the realized greedy length. It uses seed 0, 183 updates and epoch 5 for the main comparison. The 1,319 test questions remain sealed. Outputs go to `/scratch/zha.j/efficient_reasoning/stage_b1_12735355/`.

The Stage A gate passed. Full reasoning scored 54.0%, answer-only 4.4% and untouched Mistral 41.8%. The interrupted 6,659-example run reached 63.8% at epoch 4. Job `12735365` wrote the paired results to `stage_b1.json` in the run directory above.

| 70% condition | Pooled Mistral retention | Epoch 5 dev accuracy | Best dev accuracy (epoch) | Mean generated tokens at epoch 5 |
|---|---:|---:|---:|---:|
| Greedy JOINT | 69.87% | 49.2% | 49.2% (5) | 236.9 |
| Uniform random | 69.90% | 26.8% | 39.6% (2) | 241.9 |
| Surprisal | 69.90% | 6.0% | 8.8% (1) | 213.0 |

At epoch 5, greedy beat random by 22.4 percentage points (paired 95% interval 17.6 to 27.2) and trailed full reasoning by 4.8 points (0.2 to 9.4). These intervals resample dev questions within seed 0. Choosing each model's best dev epoch reduces the observed greedy advantage over random to 9.6 points on the same dev set.

### Stage B_2

The [builder](prep/stage_b2.py) reuses the 1,024 B_1 paths and teacher scores. It must reproduce all three 70% datasets row by row and produce byte-identical new datasets in both tokenizer environments. Each method uses one nested deletion order per trace. Uniform random and surprisal target the realized Mistral reasoning length of greedy at each level.

| Slurm job | Partition | Work |
|---|---|---|
| `12769593` | short | Verify [pinned inputs](prep/check_b2_inputs.sh), replay B_1 and build seven datasets |
| `12769594`, `12769595`, `12769596` | gpu-short | Greedy, random and surprisal, respectively. Each job trains independent 80% and 90% students in sequence on one H200 |
| `12769597` | gpu-short | Train the number-protected random control at 70% |
| `12769598` | short | Check all 61 dev prediction files, then report paired accuracy differences and retained gain in `stage_b2.json` |

The additional control skips Qwen tokens containing ASCII digits in the B_1 random deletion order. It preserves the digit sequence of each rationale and matches greedy's realized 70% length as closely as possible. Decimal points, signs and separators can still disappear. Compare this control with random and greedy at 70% to estimate how much digit protection helps.

Every student starts from the original Mistral weights with the B_1 training order, seed 0 and 183 updates. Epoch 5 remains primary. The best of five epochs is descriptive, with ties going to the earliest epoch. Only the 500 dev questions are used. The [submission script](prep/submit_stage_b2.py) requires successful prerequisites and disables requeueing. The [job wrapper](prep/stage_b2.slurm) stores outputs under `/scratch/zha.j/efficient_reasoning/stage_b2_12769593/`. All GPU jobs exclude d4053.

Slurm recorded submission at 12:29:58–12:29:59 ET on 21 December 2026. The verified bundle and `submitted.tsv` are in `~/efficient_reasoning/submit_20261221_b2_655f62d5/` on Explorer. Slurm confirmed all six jobs have `Requeue=0` and all four GPU jobs have `ExcNodeList=d4053`.

All six jobs exited successfully. The final report `stage_b2.json` covers 61 prediction files on the same 500 dev questions. Epoch 5 accuracy and paired differences are shown below.

| Retention | Greedy | Random | Surprisal | Greedy minus random, pp (95% interval) |
|---|---:|---:|---:|---:|
| 90% | 51.0% | 44.8% | 33.6% | +6.2 (1.4 to 11.0) |
| 80% | 50.4% | 38.0% | 11.2% | +12.4 (7.6 to 17.0) |
| 70% | 49.2% | 26.8% | 6.0% | +22.4 (17.6 to 27.2) |

Protecting digits at 70% raised random deletion to 44.2%, up 17.4 points (12.6 to 22.2). Greedy led this control by 5.0 points (0.4 to 9.4). The control peaked at 47.2% in epoch 3. The intervals reflect question sampling for a single seed.

### Stage B_3 and C

The [protocol](reproduction_plan.md#frozen-b_3-and-c-screening-protocol-22-december-2026) keeps the B_2 training and dev settings. The [builder](prep/stage_b3_c.py) reuses the original deletion paths. The [submission script](prep/submit_stage_b3_c.py) starts two independent chains with success-only dependencies. The [wrapper](prep/stage_b3_c.slurm) checks input hashes, compares the tokenizer builds and records progress under each run directory.

| Job IDs | Partition | Work |
|---|---|---|
| `12819248` | short | Build three 70% controls and verify both tokenizer environments |
| `12819249` | gpu-short | Train and evaluate operator-and-digit protected random, digit-protected surprisal and random matched to greedy's digit count |
| `12819250` | short | Compare 76 dev prediction files for B_3 |
| `12819251` | short | Verify B_1 paths and assign unfinished traces to four shards |
| `12819252–12819255` | gpu | Continue 672 partial JOINT paths to one remaining token |
| `12819256` | short | Merge with 352 complete paths, replay the 70% cuts and build six sparse conditions |
| `12819257–12819259` | gpu-short | Train greedy and random pairs at 50%, 30% and 10%, respectively |
| `12819260` | short | Compare 91 dev prediction files for C |

Slurm recorded submission at 13:44:59–13:45:01 ET on 22 December. All 13 had `Requeue=0` and all eight GPU allocations excluded d4053. The Explorer submission ledger is `~/efficient_reasoning/submit_20261222_b3c_bdc8682b/submitted.tsv`. All jobs completed with exit code zero. Under `/scratch/zha.j/efficient_reasoning/`, the reports are `stage_b3_12819248/stage_b3.json` and `stage_c_12819251/stage_c.json`.

The [results and training diagnostics](prep/results/stage_b3_c.md) cover nine new students. At 70%, greedy beat random deletion matched to its digit count by 8.4 percentage points (95% paired interval 3.8 to 13.0). Its lead over random deletion protecting digits and operators was less certain at 3.8 points (−1.2 to 8.6). At 10%, both methods in the sparse sweep scored close to answer-only training. These comparisons use epoch 5 and seed 0.

### Stage C follow-up and Stage D

The [protocol](reproduction_plan.md#frozen-c-follow-up-confirmation-and-stage-d-25-december-2026) fixes the dev comparisons and seed choices. [Submission](prep/submit_stage_c2.py) uses two independent starts. The seed-0 report can finish before fresh pruning. The final confirmation comparison also requires the seed-0 results.

| Job IDs | Partition | Work |
|---|---|---|
| `12918960` | short | Completed the initial quota, tokenizer, 50% feasibility and pruning cost audit |
| `12919117` | short | Verify pinned inputs, replay nine old conditions and build seven new ones in both environments |
| `12919118` | gpu-short | Greedy and uniform random at 60%, then protected random at 50% |
| `12919120` | gpu-short | Greedy and uniform random at 20%, then full-context masked loss at 70% and 50% |
| `12919121` | short | Compare 131 dev prediction files for seed 0 |
| `12919122` | short | Redraw eligible teacher responses for seeds 1 and 2 and assign unique new paths to eight shards |
| `12919123–12919130` | gpu | Score the new JOINT paths on one H200 each |
| `12919131` | short | Verify the eight shards and build four conditions per additional seed in both environments |
| `12919132`, `12919133` | gpu-short | Train greedy and protected random at 70% and 50% for seeds 1 and 2 respectively |
| `12919134` | short | Compare all three seeds using 60 dev prediction files |

Slurm recorded the main submission at 12:33:51–12:33:53 ET on 25 December. The login node recorded 12:35:28–12:35:30 ET in `~/efficient_reasoning/submit_20261225_c2_046b3edb/submitted.tsv`. At 12:35:45 ET by the login clock the two initial jobs were pending for `Priority` and the remaining 15 for `Dependency`. All 17 had `Requeue=0`. All GPU jobs excluded d4053. The [wrapper](prep/stage_c2.slurm) records logs and progress under `/scratch/zha.j/efficient_reasoning/`. Expected reports are `stage_c2_12919117/stage_c2.json` and `stage_confirm_12919122/stage_confirm.json`.

Both initial jobs passed 40 CPU tests on Explorer, including mask projection with the actual tokenizers. Job `12919122` completed at 12:35:30 ET by Slurm's clock. From 2,048 draws, 1,722 distinct traces require fresh pruning. Each shard has 215 or 216 traces.

The preflight measured 23.76 H200-hours of scoring to 50% for 768 previous traces. Scaling by the sum of Qwen rationale lengths raised to 2.75 gives an estimate of 52.5 hours of fresh pruning (about 6.6 per shard) plus about 5 hours of training and dev evaluation. The requests cap GPU time at 72 hours in total. Queue time is separate. Scratch usage was 2.18 TiB of 50 TiB, with about 1 TiB expected for 75 new BF16 checkpoints.

### Confirmation recovery

Two fits reached the wrapper deadline while training protected random at 70%. See the [results and failure log](prep/results/stage_c2.md#run-audit). The [storage audit](prep/check_confirm_storage.sh) verified the frozen inputs, plans and saved predictions. Personal scratch usage was 2.82 TiB of 50 TiB. The shared mount reported 95% space and 94% inode use. The cause of the slow saves remains unconfirmed.

| Job | Partition | Work on 27 December 2026 ET |
|---|---|---|
| `13037498` | short | Storage and input audit completed at 19:50:41 with exit code zero |
| `13037703` | gpu-short | Protected random at 70%, seeds 1 and 2 |
| `13037728` | gpu-short | Greedy at 50%, seeds 1 and 2 |
| `13037729` | gpu-short | Protected random at 50%, seeds 1 and 2 |
| `13037731` | short | Compare 60 dev files after all three fits succeed |

The [submission program](prep/submit_confirm_recovery.py) was killed on the login node after Slurm accepted `13037703`. The trigger is unknown. The ledger and Slurm agreed that only that job had been submitted. With renewed authorization, the remaining three jobs were submitted directly with the same arguments. At 19:57:48 ET by the login clock the fits were pending for `Priority` and the comparison for `Dependency`. The ledger is `~/efficient_reasoning/submit_20261227_cr_59f635c5/submitted.tsv`. No automatic retries are enabled.

The [wrapper](prep/confirm_recovery.slurm) reads the original 1,722-path build and reuses the completed greedy 70% evaluations. It trains one student at a time on each H200, evaluates all five checkpoints from private node-local storage, and persists the epoch-5 weights, logs and all dev predictions. Each fit requests two hours and excludes d4053. Previous weights and partial runs remain intact.

All four recovery jobs completed with exit code zero by 00:53:32 ET on 28 December. The three GPU allocations used 2.38 of the six requested H200-hours. The [final comparison](prep/results/stage_confirm.md) covers 60 dev prediction files. The Slurm report is `/scratch/zha.j/efficient_reasoning/stage_confirm_recovery_13037498/stage_confirm.json`.

### Held-out GSM8K evaluation

The [frozen protocol](reproduction_plan.md#frozen-gsm8k-test-protocol-28-december-2026) specifies two primary comparisons at 70% and 50% retention. The [runner](prep/gsm8k_final.py) pairs the same three fitted greedy and protected random students by question at each level. It uses the same inference and grading settings as dev. The test covers 22,423 model–question pairs with no additional training. The [submission script](prep/submit_gsm8k_final.sh) and [wrapper](prep/gsm8k_final.slurm) keep test predictions separate from earlier work.

| Job | Partition | Task |
|---|---|---|
| `13056553` | short | Check tests, data splits, prompt lengths and checkpoint metadata |
| `13056554` | gpu-short | Eight models covering the 70% pairs, seed-0 uniform and untouched Mistral |
| `13056555` | gpu-short | Nine models covering the 50% pairs, seed-0 uniform, full and answer-only SFT |
| `13056556` | short | Verify all predictions and compute paired intervals after both GPU jobs succeed |

Slurm accepted the four jobs at 12:14:33–12:14:34 ET on 28 December 2026. All have `Requeue=0`. Both GPU jobs require a successful check, request one H200 for up to two hours each and exclude d4053. The submission ledger is `~/efficient_reasoning/submit_20261228_test_cc160e7d/submitted.tsv`. The SHA-256 of `bundle.sha256` is `b0881f81ab16ca18238675516c7e0bc1f64c779c2505eeac9cb6f6d07bedab8a`.

Job `13056553` completed at 12:16:08 ET with exit code zero. All 16 CPU tests and the split checks passed. The inventory covered 17 models and all 1,319 test prompts. The longest prompt was 235 tokens.

Both GPU groups finished all models. The comparison completed at 01:15:49 ET on 29 December with exit code zero. The [test report](prep/results/gsm8k_test.md) links the [paired outcomes](prep/results/gsm8k_test.csv) and [updated GPU ledger](prep/results/explorer_gpu_20261229.tsv). Run `python prep/replay_gsm8k.py` with NumPy to reproduce the intervals and the separate dev budget analysis.

The run directory is `/scratch/zha.j/efficient_reasoning/gsm8k_test_v1/`. Each GPU job recorded completed models in `jobs/<job_id>/completed.txt`. The final report is `gsm8k_test.json`. The independent archive under `~/efficient_reasoning/manifests/gsm8k_test_v1/` holds compressed predictions, checksums, the input inventory and the report.

### Guarded random at 50%

The [frozen dev study](reproduction_plan.md#frozen-math-guard-study-29-december-2026) keeps the existing Greedy JOINT and digit-and-operator baselines fixed. The [builder](prep/stage_guard.py) reproduced all 3,072 audited cuts locally and matched all three existing training plans. The [submission script](prep/submit_guard.sh) submitted five jobs on 29 December 2026 at 14:28:40–14:28:51 ET. The [wrapper](prep/stage_guard.slurm) uses private checkpoint staging and saves final weights to scratch before dev evaluation.

| Job | Partition | Task | Completed on 29 December 2026 ET |
|---|---|---|---|
| `13117620` | short | Build and verify training data in both environments | 14:41:24 |
| `13117621` | gpu | Train and evaluate seed 0 | 18:40:22 |
| `13117622` | gpu | Train and evaluate seed 1 | 20:28:20 |
| `13117623` | gpu | Train and evaluate seed 2 | 20:42:58 |
| `13117624` | short | Compare 15 new and 30 frozen dev evaluations | 20:44:22 |

All five jobs completed with exit code zero and `Requeue=0`. The fits used 1.99 H200-hours. The ledger is `~/efficient_reasoning/submit_20261229_guard_8ce3b90a/submitted.tsv`. The SHA-256 of `bundle.sha256` is `5bf8c63d2840721ee27fb71f153c8a31541587515f20c908c6480f793d92bdc6`. The [dev results](prep/results/lexical_dev.md) cover the [comparison report](prep/results/guard_dev.json) from `/scratch/zha.j/efficient_reasoning/math_guard_v1/`. The archive is under `~/efficient_reasoning/manifests/math_guard_v1/13117624/`.

### Tiered lexical pruning at 70% and 50%

On 29 December 2026 ET, build `13117659` and both GPU jobs (`13117660` at 70% and `13117661` at 50%) completed. The six final checkpoints and 30 dev evaluations are in `/scratch/zha.j/efficient_reasoning/formal_lex_gemini_v1/`. The [dev notes](prep/results/lexical_dev.md) document the separate CPU comparison failure (`13117662`, `short`, exit 1:0, `KeyError: 'sha256'` at 23:13 ET).

The [local comparison](prep/results/formal_lex_gemini_dev.json) used verified scratch and archive copies of the saved predictions. At 50% retention, Formal Lex scored 38.53% against Greedy's 38.93% and generated 28.77 fewer tokens on average. Run `python prep/replay_lexical.py` with NumPy to reproduce both studies' paired estimates and the exploratory [output budget replay](prep/results/lexical_budget.svg).

### Independent Formal Lex at 50% and 70%

The [protocol](reproduction_plan.md#independent-formal-lex-29-december-2026) replaces the earlier matched target with the floor of a fixed fraction of each original Mistral reasoning length. The [builder](prep/formal_lex.py) constructs both cuts before comparing to saved Formal Lex data. The local build took 50.7 seconds including loading, rendering and label checks with six tokenizer threads. Of 3,072 seed–trace instances per level, 427 training texts changed at 50% and 372 at 70%. All three update plans matched. The packaged [tests](prep/test_formal_lex.py) and related suites passed 19 checks locally. Three project-specific integration checks run in the Explorer build. An offline comparison rehearsal used relabeled prior outputs for the six new slots, with 135 evaluations total. These are preflight checks only.

The [submission](prep/submit_formal_lex.sh) ran from `~/efficient_reasoning/submit_20261229_lex_b298bc4b/` on 30 December 2026 at 00:00:26–00:00:48 ET. The SHA-256 of `bundle.sha256` is `b298bc4b1f21ec975748e5f14884d381846fe93617d94b26df7d2da4824e7667`. The submission ledger is `submitted.tsv` in that directory. The [wrapper](prep/formal_lex.slurm) writes to `/scratch/zha.j/efficient_reasoning/formal_lex_independent_v1/` and archives small artifacts under `~/efficient_reasoning/manifests/formal_lex_independent_v1/`.

| Job IDs in seed order | Partition | Task | Final Slurm state |
|---|---|---|---|
| `13130481` | short | Build, verify and audit both levels | Completed, 0:0 |
| `13130483`, `13130485`, `13130487` | gpu | Fit and evaluate 50% seeds 0, 1, 2 | Completed, 0:0 |
| `13130488`, `13130490`, `13130492` | gpu | Fit and evaluate 70% seeds 0, 1, 2 | Completed, 0:0 |
| `13130493` | short | Verify dev predictions and save `formal_lex_dev.json` | Completed, 0:0 |

All eight jobs had `Requeue=0`. The six fits used 3.83 H200-hours on d4052. The comparison finished on 1 January 2027 at 01:26:28 ET. In the [dev replay](prep/results/formal_lex_independent.md), independent Formal Lex 50% beat Greedy 50% by 8.80 points for correct completions by 192 tokens. The full-limit accuracy gap was +0.20 points with a 95% interval of −2.53 to +3.00. Run `python prep/replay_independent_lex.py` to check the [comparison](prep/results/formal_lex_independent_dev.json) and explore the cost of each correct answer. The [long-reasoning pilot](long_reasoning_pilot.md) is a proposal.

### Parallel long-reasoning pilot

The [1 January 2027 protocol](reproduction_plan.md#parallel-long-reasoning-pilot-1-january-2027) uses [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) and [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B). Both students screen the same GSM8K dev IDs. A score of at least 90% for either moves both to a separate, hard slice of [MATH train](https://huggingface.co/datasets/SevenAIGmbH/MATH-lighteval). The [candidate teacher](https://huggingface.co/Qwen/Qwen3-30B-A3B-Thinking-2507) must pass a paired comparison for each student it teaches. [Pinned inputs and scoring](prep/long_pilot.py) · [Target construction](prep/long_targets.py) · [LoRA trainer](prep/long_train.py).

The [first submission](prep/submit_long_screen.sh) ran at 17:52:29–17:52:30 ET. The manifest SHA-256 is `967e9fef0525a226ae99729bc3acddb4344a4584ef3ccb226aec29c01932c5ed`. Its ledger is `~/efficient_reasoning/submit_20270101_lr_screen_967e9fef/submitted.tsv`. Preparation passed five tests and finished at 17:53:58 ET. The first H200 allocation went to d4053. Keep all waiting jobs queued and follow [AGENTS.md](AGENTS.md) on failure.

| Job IDs (R1 first for pairs) | Partition | Task |
|---|---|---|
| `13195199` | short | Verify assets, freeze disjoint IDs and prompts |
| `13195200`, `13195201` | gpu-short | Screen on 128 GSM8K development questions |
| `13195202` | short | Select one domain |
| `13195203`, `13195204` | gpu-short | Evaluate both frozen students on the 192 teacher comparison IDs and 128 reserved pilot IDs |
| `13195205`, `13195206` | gpu-short | Collect student trajectories on 384 training IDs each |
| `13195405` | short | Verify teacher inputs, paired targets and small-model LoRA merge/reload |
| `13195406` | gpu-short | Evaluate the candidate teacher on the same 192 questions |
| `13195407` | short | Check teacher superiority independently for each student |
| `13195408` | gpu-short | Sample teacher training traces only if at least one comparison passes |
| `13195409` | short | Build paired intact and Formal Lex data |
| `13195410` | gpu-short | R1 intact self-training and, if qualified, intact teacher training |

**Partial second submission.** The [second wrapper](prep/submit_long_fit.sh) recorded six IDs at 18:01:45–18:01:46 ET. Its ledger is `~/efficient_reasoning/submit_20270101_lr_fit_f94c2e94/submitted.tsv` and manifest SHA-256 is `f94c2e942844111b7c5ab56767310285d86885b3d0ee2f4e3ca030af41f59edf`. At 18:01:46 ET the scheduler rejected `er_lr_fit_r1_lex` on `gpu-short` before assigning an ID.

~~~text
sbatch: error: QOSMaxSubmitJobPerUserLimit
sbatch: error: Batch job submission failed: Job violates accounting/QOS policy (job submit limit, user's size and/or time limits)
~~~

The partition QoS showed MaxSubmitPU 8 and MaxJobsPU 2. Eight GPU jobs were outstanding. Submission stopped at the first rejection. The Qwen3-4B intact and shortened fits and the CPU report were never submitted. Existing jobs were left in place. No retry or partition change.

**First screen.** R1 job `13195200` completed on d4053, exit 0:0, at 18:01:23 ET. The 256 draws had 152 strict successes (59.38%) and averaged 867.3 generated tokens, including 663.0 thinking tokens. The post-thinking segment lacked a parsed box in 80 draws. For 60 of those, a diagnostic last-number string check matched the gold number without truncation. The strict score therefore reflects formatting compliance as well as arithmetic. This diagnostic leaves all scores and decisions unchanged. The clock stayed at 1,980 MHz during observed generation samples with moderate load. No severe downclocking was flagged.

Artifacts live in `/scratch/zha.j/efficient_reasoning/long_pilot_v1/`, with small files under `~/efficient_reasoning/manifests/long_pilot_v1/`. Check `route.json` for the domain, `qualification.json` for each teacher decision, `{r1,q4}_design.json` for actual training arms and `long_dev.json` for final results. Individual job directories hold status and telemetry.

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
- **vLLM itself ran three times faster here than in the parity job's loop**: 31,600 logical tokens per second, against 9,300–9,900 in job 12648679 on node d4053 with the same settings and the same unit. Update: [job 12662211](#calibration-result) reran that loop on node d4055 at 25,900–26,400 tokens per second, with Python post-processing under 0.5% of the time. The full loop has no hidden overhead; the parity run itself was slow, and it logged no GPU telemetry that could show why.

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

Both jobs were submitted from `~/efficient_reasoning/submit_20261216_b4064cd6/` at **13:09:51 ET on 16 December**, one H200 each on `gpu-short` with `Requeue=0`. At 13:10:11 both were **PENDING** with `Reason=Priority`. They were left queued under the [Explorer rules](AGENTS.md). The teacher job ran first; the calibration job stayed **PENDING** (`Reason=Priority`) until 14:16 ET. Before submission, the offline tests passed on CPU node c0586 (job 12662183): [bookkeeping](prep/test_bench_prune.py), [scorer](prep/test_bench_torch.py), [greedy loop and resume](prep/test_prune_greedy.py) and [teacher selection](prep/test_teacher_sample.py). So did the calibration's freeze step, and a run of the authors' grader through the new sampling code.

**Job 12662211, end-to-end pruning calibration** ([prune_calib.slurm](prep/prune_calib.slurm), [prune_calib.py](prep/prune_calib.py), two-hour limit). It prunes 12 of the authors' published train traces, picked at evenly spaced length quantiles (130–392 tokens, mean 243.5), from 100% to 10% retention with the `shared` scorer. Time to 70% is read off the same path. [prune_greedy.py](prep/prune_greedy.py) is the resumable loop: it saves the deletion path at least every 30 s, and the scorer depends only on the current state. The job also:

- reruns the parity job's vLLM loop on two of its cases, timing `llm.generate` separately from Python post-processing, to locate the threefold gap above;
- rescores the saved path from its midpoint and requires bit-identical results, which is what exact resumption needs;
- profiles a few states per forward pass: prefix, model body and output head (through an optional, off-by-default timing hook in [bench_torch.py](prep/bench_torch.py)). This measures the [optimization ideas](#next-optimization-ideas-for-pytorch-pruning) before any is adopted;
- rescores one visited state per trace in FP32, from early to late steps. Late steps were never checked before;
- logs GPU clocks, power, temperature and throttle reasons every 2 s.

The job exits nonzero after saving if FP32 disagrees on a clear-cut step or the midpoint rescore is not identical. Results: `/scratch/zha.j/efficient_reasoning/calib/12662211/`, copied to `~/efficient_reasoning/manifests/calib_12662211/`. Start with `summary.json`.

#### Calibration result

Job 12662211 ran on node d4055 from 14:16 to 14:48 ET and completed in 32 min 32 s, with every check passing. All 12 traces reached 10%: 2,634 deletion steps in 1,560 s of scoring.

| Measure | Result |
|---|---|
| End-to-end rate, `shared` | 78,600 logical tokens per second (76,400 up to 70%), matching the benchmark's 77,000 |
| vLLM loop rerun, same code as job 12648679 | 25,900–26,400 tokens per second, against 9,600–9,900 in that job; `llm.generate` took 99% of the time |
| Time per trace, 130–392 tokens | 12–246 s to 70%, 20–391 s to 10%. A power law in length (exponent 2.76 to 70%, 2.69 to 10%) fits every trace within 4% |
| FP32 rescoring, one state per trace, from step 9 down to 30 kept tokens | 12 of 12 agree: 9 clear-cut, 3 close (one an exact tie between two identical candidates) |
| Resume check | Rescoring steps 109–111 of q62 from the saved path reproduced the logged top 3 bit for bit |
| Near-ties | 490 of 2,634 steps (19%) had a margin under 0.5 nats |
| GPU | At its 700 W software power cap in 96% of busy samples; SM clock median 1,650 MHz, minimum 1,365; at most 73 °C |

Projected pruning cost on the accepted pool (6,659 examples, mean 244.5 reasoning tokens), from the fitted power laws. Model loading (about a minute per job) and queue time are excluded.

| Stop at | Per example | 256-example pilot | Full pool |
|---|---:|---:|---:|
| 70% | 80 s | 5.6 H200-hours | 148 H200-hours |
| 10%, passing 90%, 80% and 70% on the way | 128 s | 9.0 H200-hours | 237 H200-hours |

The paper's 160 H100-hours for 8,000 samples to 70% ([Appendix B.5](https://aclanthology.org/2026.acl-long.1419.pdf#page=16)) is 72 s per example, so this implementation runs at about the paper's cost per example.

- **Little lossless speedup remains.** Five profiled states (q62 at 100%, 70%, 30% and 10% kept; q83 at 100%) show where a step's time goes. The output head takes 5–8%. The prefix pass takes 1–2% at full length and 28% at 24 kept tokens, where a step lasts 41 ms. The partly filled last tile costs 6–10% against the fastest tile. Full 32-row tiles run at 36,000–38,000 input tokens per second, roughly half the H200's BF16 peak. Step time grows with the square of length, so full-length steps dominate. See the [review of the optimization ideas](#next-optimization-ideas-for-pytorch-pruning).
- **The rebuilt answer explains some of the divergence from published orders.** Our paths matched the first 0–10 published deletions. Of the tokens each path deleted on the way to 70%, 57–95% were also deleted in the published order by that point, with a mean of 79%. At the first divergence in 8 traces, the published choice was always in our top 3. Five of these were near-ties, under 0.5 nats. The other three were clear-cut: q65 at 0.71 nats, and q4 and q79 at 4.0 and 5.4. The last two end their reasoning with an opening ```` ```json ```` fence. Our path deleted that ```` ``` ````, which the published order keeps to the very last step. Our rebuilt answer, `{"answer": "<gold>"}`, has no closing fence and quotes the number. The teacher pool shows what Qwen actually writes. 1,386 of the 6,659 accepted responses (21%) put the answer inside a fence, with the closing ```` ``` ```` in the answer part. 99% write the number without quotes. 17 of the 100 published traces end in a fence. The authors' pruning code, like ours, uses the teacher's own `response_answer`. So this affects only comparisons on published traces, not the main run.

#### Teacher sampling

**Job 12662212, teacher sampling** ([teacher_sample.slurm](prep/teacher_sample.slurm), [teacher_sample.py](prep/teacher_sample.py), 90-minute limit). It follows plan step 2: 10 samples per train question (6,973 questions) at temperature 0.7 and top-p 1.0, at most 1,536 new tokens, the Appendix B.2 prompt and the authors' engine settings and grader. It writes 7 chunks of 1,000 questions, each with every raw sample, its finish reason and the parse and correctness flags. Then it selects one correct sample per question uniformly at random, seeded by question hash. It applies the authors' filters once, counting each: reasoning of at least 100 characters, then 99th-percentile caps on reasoning, answer and question tokens. Finally it draws a 256-example pilot subset stratified by reasoning length (8 bins of 32). Chunks persist in `/scratch/zha.j/efficient_reasoning/teacher/qwen2.5-7b-instruct_train_n10_t0.7/`, so a later job submitted by hand would resume at the first missing chunk. The accepted pool, the selection summary and the compressed raw samples are copied to `~/efficient_reasoning/manifests/teacher_12662212/`.

**Teacher result.** Job 12662212 ran on node d4054 from 13:12:50 to 13:25:27 ET and completed in 12 min 37 s. Generation took 640 s for 17.9 million output tokens, about 28,000 tokens per second, and peaked at 115 GiB of GPU memory (vLLM reserves 80% of the card).

| Stage | Count |
|---|---:|
| Samples (6,973 questions × 10) | 69,730 |
| Parsed by the authors' grader | 68,679 (98.5%) |
| Correct | 65,008 (93.2%) |
| Cut off at 1,536 tokens | 7 |
| Grader exceptions | 0 |
| Questions with a correct sample | 6,860 |
| Reasoning of at least 100 characters | 6,826 |
| Within the 99th-percentile caps (**accepted pool**) | **6,659** (paper: 6,650) |

- **The pool matches the paper within 0.14%.** The caps came out at 499.75 reasoning tokens, 11 answer tokens and 127.75 question tokens.
- **The accepted reasoning has the length profile the pruning estimates assumed.** Its mean is 244.5 Qwen tokens (median 235, 10th percentile 158, 90th percentile 345, longest 499). The 100 published train traces used for the projections average 244.9.
- **The 256-example pilot subset is drawn**: 8 length bins of 32, indices in `select_summary.json`.

### coliberation review

**Recommendation, 16 December 2026. Proceed with all nine retention levels on the same 256 examples.** The estimated pruning cost is **9.04 H200-hours**. Reaching 70% takes 5.63 hours. Continuing to 10% adds just 3.41 hours because each step scores fewer, shorter candidates.

[Calibration job 12662211](#calibration-result) completed all 12 paths to 10% at 78,567 logical tokens per second. The scorer matched FP32 on all 12 sampled decisions, including three close calls. Replaying three consecutive steps on one trace reproduced the top three scores exactly. Verify that resuming in a fresh process also preserves the path before relying on checkpoint recovery across jobs.

#### Estimated pruning time for the pilot

For each retention level, we summed the recorded step times up to that point on each calibration trace, fitted a power law in the original Qwen reasoning length, and summed the predictions over the 256 [teacher pilot](#teacher-sampling) lengths. The job's `summary.json` uses the 100 published demonstration lengths instead, which explains its higher 9.55-hour estimate. The figures below exclude queue time, model loading, student training and evaluation.

| Qwen reasoning retained | Additional H200-hours | Cumulative H200-hours |
|---:|---:|---:|
| 90% | 2.30 | 2.30 |
| 80% | 1.84 | 4.14 |
| 70% | 1.48 | 5.63 |
| 60% | 1.14 | 6.77 |
| 50% | 0.86 | 7.63 |
| 40% | 0.62 | 8.25 |
| 30% | 0.41 | 8.66 |
| 20% | 0.25 | 8.91 |
| 10% | 0.13 | 9.04 |

#### How to run and evaluate the pilot

- **Save one deletion order per example.** Reuse each [greedy path](prep/prune_greedy.py) for all nine snapshots, yielding 2,304 pruned examples. Starting over at each level would cost about 61.34 H200-hours. Preserve the teacher's original answer text, formatting and turn ending throughout.
- **Plan two sequential six-hour jobs on `gpu`.** Explorer's eight-hour limit rules out one allocation. Use one H200 per job and balance two 128-example shards by predicted cost, approximately proportional to length raised to 2.69. Eight pilot traces exceed the longest calibration trace (392 tokens) and account for an estimated 1.05 hours. Checkpoint each shard and follow the [Explorer rules](AGENTS.md).
- **Keep the [shared-prefix scorer](prep/bench_torch.py) fixed.** Use BF16 model computation, FP32 log-softmax, FP64 score accumulation, 32 candidates per tile and 1,024 positions per projection chunk. Margins fell below 0.5 nats on 490 of 2,634 steps. Defer [further optimizations](#next-optimization-ideas-for-pytorch-pruning) to preserve comparable deletion decisions across shards.
- **Measure retention in Mistral tokens.** Follow [plan step 4](reproduction_plan.md#3-reproduce-the-published-result-first). Retokenize snapshots, choose the nearest reachable length for each target and match random deletion to the realized count. Allow extra pruning below 10% Qwen retention if needed. Report count mismatches and answer-boundary errors.

Evaluate the untouched student, answer-only and full-reasoning SFT, then greedy and random deletion at all nine levels (21 conditions). First check that full-reasoning SFT beats both controls on dev. Use the pilot to identify possible accuracy drops for confirmation with more data and seeds.

#### Pilot pruning jobs

Submitted at **15:36:57 ET on 16 December** from `~/efficient_reasoning/submit_20261216_pilot_c82dc3a0/`: job **12665155** (shard 0), then job **12665156** (shard 1) with `--dependency=afterok:12665155 --kill-on-invalid-dep=yes`. Each uses one H200 on `gpu`, with a six-hour limit and `Requeue=0`. At submission 12665155 was **PENDING** (`Reason=Priority`) and 12665156 **PENDING** (`Reason=Dependency`). Code: [prune_pilot.slurm](prep/prune_pilot.slurm) and [prune_pilot.py](prep/prune_pilot.py). Before submission, CPU job 12665114 on node c0586 passed 16 offline tests, including [the pilot's shard, resume and snapshot tests](prep/test_prune_pilot.py), plus a dry run of the input freeze on the real pool.

- **Inputs.** The 256 pilot examples are built from the teacher pool the way the authors' `prune_with_greedy.py` builds its inputs, with the teacher's own answer text and turn ending. Every reasoning token count matches the pool, and every reasoning decodes back to its original text. Examples are dealt longest first in A-B-B-A order. That gives 128 examples and 4.53 predicted H200-hours in shard 0, and 128 and 4.51 in shard 1, each with 4 examples longer than any calibration trace.
- **One deletion order per example, run down to one kept token.** That completes the order. Going below 10% adds about a second per example, so the Mistral-token targets can use extra pruning without a second pass.
- **Resume rule.** Each job first rescores three windows of calibration path q62 in a fresh process and requires the logged top three, bit for bit. A partial path from an earlier job is resumed only if that check passed and the path's last logged step rescores identically. Otherwise it is set aside and the example starts over.
- **Fixed scorer and inputs.** The first job records hashes of the scorer files, and later jobs refuse to run if they differ. The teacher pool and calibration files are checked against fixed hashes.
- **Leftovers.** Shard 1's job finishes its own examples, then anything shard 0 left unfinished, if time remains. If shard 0's job fails, Slurm cancels shard 1's job, and nothing is resubmitted automatically.
- **Outputs.** Everything goes in `/scratch/zha.j/efficient_reasoning/pilot_prune/pilot256_joint/`: `paths/` holds one record per example, `snapshots.jsonl` the 2,304 snapshots (nine levels for each of 256 examples, decoded with the pruner tokenizer, answer text unchanged), and `jobs/<job id>/summary.json` the time to each level against the prediction. Each job copies its results to `~/efficient_reasoning/manifests/pilot_prune_<job id>/`. Job `12709525` used the completed paths to build the Mistral-matched greedy and random conditions.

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
- **Our deletion orders diverge early from the published ones.** Update, 16 December: [job 12662211](#calibration-result) traced at least part of this to the rebuilt answer text. One case matched all 29 published deletions; the others matched only the first 0–13. The retained 70% shared 33–100% of its tokens with the published version, with a mean of 80%. In the lowest-overlap case, our path deleted a premise sentence, while the published path deleted introductory boilerplate. The cause is open. It may be the nondeterminism above, a different GPU or vLLM version, or the answer text: the published file omits it, so it was rebuilt here as `{"answer": "<gold>"}`.
- **FP32 master weights fit on one H200, at about 1.3 times the cost of pure bf16.** The probe used plain PyTorch mixed precision: fp32 weights, bf16 autocast, fp32 AdamW states and gradient checkpointing. Peak memory was 108 GiB for one 2,048-token sequence and 122 GiB for 16, with 130 GiB reserved out of 140. Throughput was best at small micro-batches: about 5,700 tokens per second at 1 sequence and 4,900 at 2, falling to 2,300 at 16. Pure bf16 reached 7,400. So use micro-batches of 1–2 with gradient accumulation.
- **The training stack runs on an H200, with room to spare.** With `MSLK_PYTHON_ONLY=1`, every import works and Mistral loads in 37 s. One train example passes the boundary checks, and its assistant-only loss falls after one AdamW step. In a memory probe without Axolotl, full-parameter BF16 training with AdamW states in bf16 peaked at 54 GiB for one 2,048-token sequence. With gradient checkpointing, 16 sequences of 2,048 tokens peaked at 62 GiB and took 4.4 s per step, about 7,400 tokens per second; the H200 has 140 GiB. Pure bf16 weights cannot record updates much smaller than about 1/256 of their own size, so at the plan's learning rate of `5e-6` many updates would be lost. **Decision (15 December 2026): train with bf16 compute and fp32 master weights.**
- **Mistral needs more tokens.** It spends about 12% more tokens than Qwen on the same reasoning (range 4–25%). Retention targets are therefore measured in Mistral tokens, as step 4 of the plan requires.

### Caveats to carry forward

- 8 of the authors' 100 published "train" demonstration traces are dev-split questions, and 3 contain Unicode replacement characters. Use them for analysis only, never as training data.
- Before any training run, assert the boundary checks in [prep/chat_format.py](prep/chat_format.py) on the materialized SFT data. Mistral has no pad token.
- Launch Axolotl with the training environment first on `PATH` and `--launcher python` (see [prep/setup_envs.slurm](prep/setup_envs.slurm)). Otherwise the container's own Accelerate is used.
- The [student training script](prep/train_sft.py) uses plain PyTorch with FP32 master weights and BF16 autocast in the pinned Axolotl environment. It preserves interrupted runs in their `.partial` directories.
- **Pruning cost is measured and close to the paper's.** [Job 12662211](#calibration-result) pruned 12 published traces end to end at 78,600 logical tokens per second. On the accepted pool that is about 80 s per example to 70% and 128 s to 10%: 5.6 and 9.0 H200-hours for the 256-example pilot, 148 and 237 for the full pool. The earlier estimate of about 1,170 H200-hours for the full pool to 70% came from the slow vLLM parity run.
- Also set `MSLK_PYTHON_ONLY=1` for the training environment. The only CUDA 12 build of mslk, which xformers pulls in, was compiled for an older torch. Its native library does not load with torch 2.14.1, which breaks torchao, peft and every model load in transformers. The switch skips that library; the kernels it holds (float8, nvfp4, Blackwell attention) are not used by BF16 training.
- Explorer jobs follow the [temporary capacity rules](AGENTS.md). See the [19 December incident](#first-observed-sustained-gpu-downclocking) for the latest status check.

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

**Profile, 16 December ([job 12662211](#calibration-result)).** The measurements support deferring both ideas. The output head took 5–8% of step time, in line with the FLOP estimate, so a fused head can save at most that. The partly filled last tile and the prefix pass cost about 6–10% at full length. Their share rises at short lengths, but those steps are cheap. Full tiles already run at about half the BF16 peak. Removing all of these costs would save at most about 18%; realistic changes would save under 10%. That is under 1 H200-hour on the pilot and roughly 15–25 hours on the full pool, so the ideas are worth revisiting only if the full pool is pruned.
