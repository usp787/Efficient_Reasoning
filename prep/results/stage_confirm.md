# How much does greedy pruning gain over protecting digits and operators?

**GSM8K dev · 28 December 2026 ET** · [Protocol](../../reproduction_plan.md#frozen-c-follow-up-confirmation-and-stage-d-25-december-2026) · [Paired outcomes](stage_confirm_dev.csv) · [Job history](../../README.md#confirmation-recovery)

> **29 December update.** The [held-out evaluation](gsm8k_test.md) is complete. The recommendations and status below describe the dev analysis before test evaluation.

Greedy JOINT led the protected random control in all six seed-by-retention comparisons. The average lead was **2.4 percentage points at 70% retention** and **3.6 at 50%**. Five of the six individual 95% intervals include zero. At 50%, the greedy students also generated about **45 more tokens per answer**. Matching the length of training rationales left a substantial difference in inference length.

![Differences in accuracy with paired intervals for each seed, and mean output length for each policy](stage_confirm.svg)

## The comparison

We fine-tuned Mistral-7B-Instruct-v0.3 on the same 1,024 GSM8K questions for 183 optimizer updates per student. Qwen2.5-7B-Instruct supplied the teacher traces and greedy scores. For seeds 1 and 2 we redrew eligible traces from the original sample pool and changed the deletion permutation and training order. Each pair shares its questions, teacher responses, final answers and training order. The [trainer](../train_sft.py) uses PyTorch full-parameter updates with FP32 master weights and BF16 autocast.

Protected random skips individually decoded Qwen tokens containing an ASCII digit or one of `+-*/=%^×÷−`. It [targets the realized greedy Mistral token count](../stage_c2.py) per example. This makes it a length-matched control. A stand-alone cost comparison would require choosing the target independently of greedy and timing that version. The rule can still lose decimal points, separators and parts of expressions.

Across seeds, pooled Mistral retention ranged from 69.87% to 69.92% at the upper target and 49.94% to 49.99% at the lower one. Protected random matched greedy exactly on 859, 859 and 877 of 1,024 traces at 70%, and 874, 865 and 875 at 50%. Deviations were at most two tokens. Each protected dataset introduced replacement characters in three to five traces. No answer-boundary errors were reported.

## Primary dev results

Epoch 5, question-only greedy decoding, 500 shared questions, strict scoring. Unparsed or truncated answers count as wrong. Intervals are pointwise 95% paired bootstraps over questions within each seed, with 10,000 draws. The final column counts questions answered correctly by just one policy.

| Kept | Seed | Greedy | Protected | Greedy − protected, pp (95% interval) | Greedy only / protected only |
|---|---:|---:|---:|---:|---:|
| 70% | 0 | 49.2% | 45.4% | +3.8 (−1.2 to 8.6) | 88 / 69 |
| 70% | 1 | 46.4% | 43.8% | +2.6 (−2.0 to 7.4) | 76 / 63 |
| 70% | 2 | 44.6% | 43.8% | +0.8 (−3.8 to 5.6) | 74 / 70 |
| 50% | 0 | 36.8% | 35.8% | +1.0 (−3.6 to 5.6) | 72 / 67 |
| 50% | 1 | 40.8% | 36.0% | +4.8 (0.0 to 9.4) | 87 / 63 |
| 50% | 2 | 39.2% | 34.2% | +5.0 (0.2 to 9.8) | 88 / 63 |

| Drop from 70% to 50%, pp (95% interval) | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---:|---:|---:|---:|
| Greedy | 12.4 (7.8 to 17.0) | 5.6 (1.0 to 10.2) | 5.4 (0.8 to 10.0) | 7.8 |
| Protected | 9.6 (5.0 to 14.4) | 7.8 (3.2 to 12.6) | 9.6 (4.8 to 14.4) | 9.0 |

All six drops have positive lower bounds. This supports a loss over the 20-point interval. The study cannot locate an abrupt transition inside it. The [seed-0 sweep](stage_c2.md) found a 9.0-point drop from 60% to 50%, followed by an average of 7.6 points per ten from 50% to 30%. That fails the proposed twofold slope criterion. The three seeds repeat the endpoints only.

## How to interpret the advantage

| Kept | Mean dev accuracy, greedy / protected | Mean gap, pp (exploratory 95% interval) | Mean generated tokens, greedy / protected | Median generated tokens, greedy / protected |
|---|---:|---:|---:|---:|
| 70% | 46.7% / 44.3% | +2.4 (−0.4 to 5.2) | 233.7 / 233.4 | 213 / 217 |
| 50% | 38.9% / 35.3% | +3.6 (0.9 to 6.4) | 199.3 / 154.4 | 175 / 146 |

- **Uncertainty.** For the exploratory intervals, we averaged the three paired differences on each question, then resampled 500 questions together across seeds. These estimates condition on the three fitted pairs. The design provides limited information about variation across new training runs. The 50% interval is pointwise and the dev set informed the study design. There was no prespecified equivalence margin.
- **Output length.** At 50%, greedy generated longer responses on 71.2% of 1,500 question–seed pairs. Excluding pairs with either response truncated leaves 1,485 pairs and means of 186.7 vs 152.4 tokens. A difference persists even among the 337 pairs where both answered correctly (160.3 vs 130.3). These subsets are descriptive. The primary score includes every question. Output tokens do not directly measure latency.
- **Training schedule.** Choosing each model's best dev epoch gives means of 47.0% vs 46.4% at 70% and 41.0% vs 36.8% at 50%. These reuse the same questions for selection and scoring. For the six recovery students only the final weights were persisted. All five dev evaluations remain available.
- **Baselines.** In seed 0, uniform random scored 26.8% at 70% and 10.2% at 50%. Protecting digits and selected operators raised these scores by 18.6 and 25.6 points. Only the protected comparison has three seeds. The [earlier controls](stage_b3_c.md) also show that matching digit counts alone leaves a larger gap. These comparisons do not isolate a causal effect of any token type.
- **Absolute utility.** Untouched Mistral scored 41.8%, above all six 50% scores. Full reasoning reached 54.0% and answer-only 4.4% in seed 0. All 500 answer-only responses parsed. The low score makes retained gain a poor substitute for the absolute comparison with untouched Mistral.

## What is ready to write

The five planned dev experiments are complete. The [midpoints and Stage D](stage_c2.md) remain single-seed diagnostics. Full-context masking scored 44.4% at 70% and 36.4% at 50%, with no observed improvement over physical deletion. The study is a scaled replication and an extension of [Singh and Hakkani-Tür, Figure 6b](https://aclanthology.org/2026.acl-long.1419.pdf#page=18). It uses a smaller training set, a different optimizer schedule and a fixed final checkpoint. The strongest question is how much predictive advantage survives a stronger control at matched training length, and what happens to generated length.

**Suggested next evaluation, pending a protocol decision.** Keep the 1,319 test questions sealed until the comparisons, scoring and uncertainty reporting are fixed. Use the 12 epoch-5 students above, the two seed-0 uniform controls, full and answer-only SFT, and untouched Mistral. That gives 17 evaluations without new training. Preserve the two paired policy contrasts, report all seeds and generated lengths, and specify how the two primary comparisons will be handled together. Treat other contrasts as secondary. The current [evaluator](../eval_student.py) is fixed to 500 dev questions and needs an explicit, separately checked test path. No test evaluation has been run here.

If the paper requires a three-seed estimate of the improvement from protection over uniform random, add the four missing uniform students at 70% and 50% for seeds 1 and 2. If the paper requires a threshold location, measure 40% and replicate the relevant neighboring intervals. A 5% endpoint, a full-scale reproduction and an equal-training-token study address different questions. None is needed to report the measured two-policy dev comparison.

## Audit and replay

The [recovery jobs](../../README.md#confirmation-recovery) finished with exit code zero. The six recovered students each logged 183 updates, bringing the follow-up to 15 students and 75 evaluations. The confirmation report uses 20 seed-0 evaluations, 10 previously completed greedy evaluations and 30 recovery evaluations. The two original timeouts and cancelled dependency remain in the [original run record](stage_c2.md#run-audit).

Verified the 120 file hashes for the confirmation archive, checked 30,000 prediction records against their summaries and matched the same 500 question hashes and reference answers across all 60 files. There were zero grader errors and zero decode mismatches in this archive. All 12 paired comparisons reproduced from the saved correctness flags. The 20 overlapping predictions and their summaries matched the 131-evaluation seed-0 archive byte for byte. All 37 paired comparisons in that archive reproduced as well. Its untouched baseline has a previously documented [leading-space diagnostic](stage_b3_c.md#run-verification).

The final weight index, tokenizer and three expected shard sizes were present for all 12 primary students and the four fine-tuned reference models. This was a file inventory. Loading the saved weights for test evaluation remains outstanding. The Explorer archive is `~/efficient_reasoning/manifests/cr_13037731/`. SHA-256 of `stage_confirm.json` is `137fadaf3d1d23cf9291116107a62018f125d560908753017b44c5e8148177a8`.

The [Slurm ledger](explorer_gpu_20261228.tsv) covers 50 single-GPU project allocations from 15 to 28 December. It includes setup checks, scaling experiments, interrupted work, loading and saving. It excludes CPU-only jobs and queue time. Training and dev evaluation shared jobs. The follow-up and recovery together used 63.68 GPU-hours, including 2.38 for recovery, already included below.

| Purpose | Jobs | GPU-hours |
|---|---:|---:|
| Smoke, parity, benchmark and calibration | 6 | 1.83 |
| Teacher sampling | 1 | 0.21 |
| Pruning and associated scoring | 18 | 92.41 |
| Training and evaluation | 25 | 21.51 |
| **Total** | **50** | **115.96** |

To reproduce the mean gaps from the [epoch-5 CSV](stage_confirm_dev.csv), run this from the repository root with NumPy. The file has one row per retention, seed and dev index. It omits the questions, answers and model text.

```python
import numpy as np

data = np.genfromtxt("prep/results/stage_confirm_dev.csv", delimiter=",", names=True, dtype=int)
draws = np.random.default_rng(20261228).integers(0, 500, (10000, 500))
for pct in (70, 50):
    rows = np.sort(data[data["retention_pct"] == pct], order=["seed", "dev_idx"])
    assert np.array_equal(rows["seed"], np.repeat(np.arange(3), 500))
    assert np.array_equal(rows["dev_idx"], np.tile(np.arange(500), 3))
    gap = (rows["greedy_correct"] - rows["protected_correct"]).reshape(3, 500)
    paired = gap.mean(axis=0)
    ci = np.percentile(100 * paired[draws].mean(axis=1), [2.5, 97.5])
    print(pct, 100 * gap.mean(axis=1), 100 * paired.mean(), ci)
```
