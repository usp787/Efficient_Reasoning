# How much does greedy pruning add beyond protecting arithmetic?

**Explorer · 27 December 2026 ET** · [Frozen design](../../reproduction_plan.md#frozen-c-follow-up-confirmation-and-stage-d-25-december-2026) · [Earlier B₃/C results](stage_b3_c.md) · [Job ledger](../../README.md#stage-c-follow-up-and-stage-d)

> **28 December update.** The [three-seed comparison](stage_confirm.md) now includes the six missing students. The results and run history below describe the original batch.

At 50% retention, protecting digits and operators lifted random deletion from **10.2% to 35.8%** on GSM8K dev. Greedy reached **36.8%**. The 1.0-point gap is too uncertain to establish either superiority or equivalence. Two more seeds completed greedy at 70% only. The paired confirmation remains open.

![Greedy and uniform accuracy across retention levels, with paired comparisons to protected random and full-context masking](stage_c2.svg)

## Why these five experiments?

The earlier sweep left a 20-point gap between each pair of sparse measurements. At 70%, greedy led uniform by 22.4 points but led random deletion protecting digits and operators by only 3.8. We added 60% and 20% to resolve the shape, extended protection to 50%, repeated the policy comparison with new seeds and tested whether keeping the omitted text visible during training would restore accuracy.

Each student started from Mistral-7B-Instruct-v0.3 and saw the same 1,024 training questions for 183 updates. Retention refers to reasoning tokens. Final answers stay supervised. We use epoch 5 and question-only evaluation on the same 500 dev questions. Unless indicated, results are seed 0. Intervals are pointwise 95% paired bootstraps over questions with 10,000 draws. They exclude training-seed variation. The 1,319 test questions remain sealed.

## 1 · Where does the student lose the benefit of reasoning?

Full reasoning scored **54.0%**, answer-only SFT **4.4%** and untouched Mistral **41.8%**. Retained gain is the fraction of the 49.6-point full-minus-answer gap recovered by each student. The two new rows are bold.

| Target | Greedy | Uniform | Greedy gain retained | Greedy drop from row above in points (95% interval) |
|---|---:|---:|---:|---:|
| 90% | 51.0% | 44.8% | 94.0% | — |
| 80% | 50.4% | 38.0% | 92.7% | 0.6 |
| 70% | 49.2% | 26.8% | 90.3% | 1.2 |
| **60%** | **45.8%** | **18.8%** | **83.5%** | **3.4 (−1.4 to 8.0)** |
| 50% | 36.8% | 10.2% | 65.3% | 9.0 (4.4 to 13.6) |
| 30% | 21.6% | 7.0% | 34.7% | 15.2 (10.4 to 20.0) over 20 retention points |
| **20%** | **13.2%** | **5.8%** | **17.7%** | **8.4 (4.4 to 12.4)** |
| 10% | 6.2% | 6.0% | 3.6% | 7.0 (3.6 to 10.4) |

- **60% to 50% is steep.** Greedy lost 9.0 points, compared with 3.4 from 70% to 60%. The exploratory difference between these drops was +5.6 points (−2.2 to 13.6). The next interval, 50% to 30%, averaged 7.6 points per ten. The proposed cliff rule needs twice the slope of **both** neighbors and replication. The lower neighbor is still coarse and the measured slopes fail that rule. At 60%, the lead over untouched Mistral was +4.0 (−1.8 to 9.8).
- **The low-gain threshold is a separate question.** Greedy at 20% still beat answer-only by 8.8 points (5.6 to 12.2). At 10% the gap was 1.8 (−0.8 to 4.4). The observed points bracket the 10%-of-gain threshold between 10% and 20% retention. Exploratory paired intervals for retained gain were 11.6–24.3% at 20% and −1.7–8.9% at 10%. Uniform at 20% was only 1.4 points above answer-only (−1.0 to 3.8).
- **Check the training schedule.** At 60%, greedy led uniform by 27.0 points (22.2 to 31.8) at epoch 5. The best dev scores differed by 10.8 points. Uniform peaked at epoch 2 and deteriorated as training loss kept falling. At 20%, greedy led uniform by 7.4 points (4.2 to 10.8). Lenient grading added just one correct answer for greedy at 20%.

## 2 · Which tokens matter?

The protected control follows the uniform deletion order but skips Qwen tokens containing an ASCII digit or one of the selected arithmetic operators. At 50%, actual pooled Mistral retention was 49.96% for greedy and 49.99% for both random policies. The protected control matched the greedy count exactly on 874 of 1,024 traces, missed by at most two tokens and preserved all digits. Five traces acquired a replacement character.

| Seed 0 contrast | Difference in points (95% interval) | Correct only on left / right |
|---|---:|---:|
| Greedy − uniform at 50% | +26.6 (22.0 to 31.2) | 151 / 18 |
| Protected − uniform at 50% | +25.6 (21.2 to 30.0) | 143 / 15 |
| Greedy − protected at 50% | +1.0 (−3.6 to 5.6) | 72 / 67 |
| Greedy − protected at 70% | +3.8 (−1.2 to 8.6) | 88 / 69 |
| Protected at 70% − protected at 50% | +9.6 (5.0 to 14.4) | 98 / 50 |

At 50% the net lead was **five questions**, yet the two methods disagreed on correctness on **139**. The gap also changed over training, from +14.2 points at epoch 1 to +1.0 at epoch 5. This makes protected random the most informative baseline for the next comparison. The results cannot identify a causal share of greedy's advantage attributable to arithmetic.

## 3 · Does retaining the full context rescue performance?

Stage D kept the full reasoning visible during teacher forcing. Only selected reasoning positions, the answer and EOS contributed to loss, with equal weight per active token within each update. Evaluation supplied only the question. Projection across tokenizers makes the label match approximate.

| Target | Physical deletion | Full context with masked loss | Masked − physical in points (95% interval) | Active labels per pass, masked / physical | Reasoning supervised | Answer + EOS share of active labels |
|---|---:|---:|---:|---:|---:|---:|
| 70% | 49.2% | 44.4% | −4.8 (−9.4 to −0.2) | 205,182 / 205,010 | 69.93% | 4.50% |
| 50% | 36.8% | 36.4% | −0.4 (−5.2 to 4.2) | 149,490 / 149,218 | 50.06% | 6.17% |

Masking gave no observed lift. The 70% result barely excludes zero in a single pointwise comparison. The test changes how the student conditions on previous tokens during training and cannot rule out other roles for context. Masked students processed 2,003,665 input tokens each across five epochs, **26.7% and 53.8% more** than deletion at 70% and 50%. Summed update times were 729 vs 692 seconds and 726 vs 667 seconds, respectively. These came from separate jobs and exclude loading, saving and evaluation.

## 4 · Training curves and partial replication

| Student | Seed | Epoch 1 | 2 | 3 | 4 | 5 | Mean output tokens at 5 | Unparsed / truncated / repeated at 5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Greedy 60% | 0 | 40.2 | 44.2 | 40.0 | 43.6 | 45.8 | 205.8 | 1 / 1 / 12 |
| Uniform 60% | 0 | 34.0 | 35.0 | 24.2 | 20.6 | 18.8 | 215.1 | 3 / 1 / 2 |
| Protected 50% | 0 | 22.4 | 29.6 | 35.2 | 36.0 | 35.8 | 156.3 | 0 / 0 / 1 |
| Greedy 50% (prior) | 0 | 36.6 | 40.2 | 32.2 | 38.2 | 36.8 | 200.7 | 6 / 6 / 10 |
| Greedy 20% | 0 | 14.0 | 10.8 | 11.6 | 15.4 | 13.2 | 126.4 | 8 / 7 / 21 |
| Uniform 20% | 0 | 2.0 | 6.4 | 8.0 | 5.0 | 5.8 | 75.2 | 4 / 3 / 3 |
| Masked 70% | 0 | 35.0 | 33.6 | 36.8 | 44.6 | 44.4 | 275.2 | 1 / 1 / 13 |
| Masked 50% | 0 | 28.8 | 31.4 | 29.6 | 36.6 | 36.4 | 284.4 | 3 / 3 / 26 |
| Greedy 70% (prior) | 0 | 40.2 | 43.4 | 48.6 | 47.2 | 49.2 | 236.9 | 3 / 3 / 18 |
| Greedy 70% | 1 | 39.2 | 43.4 | 43.6 | 47.2 | 46.4 | 233.2 | 3 / 3 / 13 |
| Greedy 70% | 2 | 40.0 | 42.6 | 43.0 | 43.8 | 44.6 | 231.1 | 3 / 3 / 9 |

Epochs show dev accuracy in percent. Diagnostic counts can overlap. Greedy at 70% averaged **46.7%** across three seeds, ranging from 44.6% to 49.2%. Seeds 1 and 2 redraw eligible teacher traces and change training order. Their protected controls never reached evaluation. Comparing their mean against the single seed-0 control would break pairing.

## What to do next

1. **Finish the six missing students.** The [authorized recovery](../../README.md#confirmation-recovery) reuses the verified 1,722 fresh pruning paths and both completed greedy students. It uses fresh output directories for protected 70%, greedy 50% and protected 50% for each new seed. The partial BF16 snapshots lack the FP32 optimizer state required for exact continuation. All five evaluations remain in the design.
2. **If locating a cliff is the priority, add 40% first.** This supplies a 50% to 40% neighbor with the same spacing as 60% to 50%. Replicate the relevant intervals across seeds before claiming a transition. A 15% point addresses the separate low-gain threshold. A 5% point is lower priority.
3. **If testing a cheap alternative is the priority, set a meaningful tolerance before confirmation.** Use paired comparisons and show per-seed results. Keep the test set sealed until the endpoints and decision rule are locked.

## Run audit

Slurm recorded **14 completed, 2 failed, 1 cancelled** out of 17 main jobs. Seven seed-0 and two additional students each finished 183 updates and five dev evaluations. All 45 new evaluations reported zero grader errors and zero decode mismatches. Both tokenizer environments agreed for each build. Eight pruning jobs took 54.88 H200-hours. Training and evaluation allocations including the interrupted work took 6.42, totaling **61.30 H200-hours** against 72 requested. This counts elapsed single-GPU allocations, including time spent saving and loading.

| Job and partition | Slurm end on 27 Dec 2026 ET | State and logged phase | Last verified progress |
|---|---|---|---|
| `12919132` gpu-short, d4055 | 18:40:18 | FAILED `124:0`, `phase=train-math_random_70_n1024_s1 rc=124` | 110/183 updates logged. Last complete checkpoint e2 at 74. The e3 directory lacks the weight index. |
| `12919133` gpu-short, d4054 | 18:45:20 | FAILED `124:0`, `phase=train-math_random_70_n1024_s2 rc=124` | 43/183 updates logged. Last complete checkpoint e1 at 37. |
| `12919134` short | 18:40:18 | CANCELLED, `Reason=Dependency` | Never started. No three-seed report. |

The [wrapper](../stage_c2.slurm) enforces an internal deadline before the two-hour limit. Both fits ended with code 124 after about 118 minutes. Slurm lists `Dependency` in the reason field even for the two fits that ran. The logs show a timeout during training, with no evidence of an allocation denial or model out-of-memory error. Five checkpoint saves for greedy 70% took 50.1 and 67.5 minutes in seeds 1 and 2, versus about 11 minutes of optimizer steps per student. Individual saves took 391–1,796 seconds versus 20–35 seconds for the seven seed-0 students. The underlying cause of this slowdown is unknown.

**Sources and checks.** Under `/scratch/zha.j/efficient_reasoning/`, see `stage_c2_12919117/stage_c2.json` (131 dev files), `stage_confirm_12919122/{eval,train,jobs}` and `logs/er_confirm_fit{1_12919132,2_12919133}.out`. The 37 seed-0 contrasts reproduced exactly from the per-question correctness flags using [eval_student.bootstrap](../eval_student.py). The two exploratory calculations above use NumPy `default_rng(20261227).integers(0, 500, (10000, 500))` over sorted dev IDs, shared across arms. Compute the difference of drops or the gain ratio within each draw, then take the 2.5th and 97.5th percentiles.
