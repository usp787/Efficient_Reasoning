# What does greedy pruning buy at matched training length?

**GSM8K test · 29 December 2026 ET** · [Frozen protocol](../../reproduction_plan.md#frozen-gsm8k-test-protocol-28-december-2026) · [Job history](../../README.md#held-out-gsm8k-evaluation) · [Paired outcomes](gsm8k_test.csv) · [Replay](../replay_gsm8k.py)

At **50% retention**, greedy JOINT gained **4.40 percentage points** over random deletion with protected digits and operators. Its students also generated **33.5 more tokens per answer** on average. At **70% retention** the adjusted interval leaves the direction unresolved. Every pruned student scored below untouched Mistral on this test. Full-reasoning fine-tuning had the highest accuracy.

![Paired accuracy differences and mean generated tokens on the held-out test](gsm8k_test.svg)

## Two primary comparisons

| Reasoning kept | Greedy | Protected random | Greedy − protected, pp | Paired 95% interval | Adjusted 97.5% interval |
|---|---:|---:|---:|---:|---:|
| 70% | 45.49% | 44.33% | +1.16 | −0.45 to +2.81 | **−0.71 to +3.03** |
| 50% | 38.92% | 34.52% | +4.40 | +2.60 to +6.12 | **+2.32 to +6.37** |

Each Mistral-7B-Instruct-v0.3 student trained on 1,024 questions for 183 updates. Within each seed, the policies share Qwen2.5-7B-Instruct traces, final answers and training order. Protected random skips Qwen tokens containing digits or selected arithmetic operators. It targets each greedy trace's realized Mistral reasoning length, with [deviations of at most two tokens](stage_confirm.md#the-comparison). The 70% and 50% labels describe training rationales. All models received only the question and task instruction at evaluation.

The [runner](../gsm8k_final.py) uses epoch 5, greedy decoding, one response per question and a 1,536-token limit. Unparsed and truncated responses count as failures. We averaged the three paired differences per question, then resampled the 1,319 questions together across models 10,000 times. Only the two Bonferroni-adjusted intervals determine the primary conclusions. These intervals condition on the fitted seeds. A new draw of training runs could give a different gap. There was no equivalence margin.

| Kept | Seed | Greedy | Protected | Gap, pp (pointwise 95% interval) | Correct on one side only, greedy / protected |
|---|---:|---:|---:|---:|---:|
| 70% | 0 | 46.40% | 44.28% | +2.12 (−0.68 to +4.93) | 198 / 170 |
| 70% | 1 | 44.35% | 44.81% | −0.45 (−3.34 to +2.35) | 179 / 185 |
| 70% | 2 | 45.72% | 43.90% | +1.82 (−1.21 to +4.78) | 214 / 190 |
| 50% | 0 | 37.30% | 35.94% | +1.36 (−1.59 to +4.25) | 200 / 182 |
| 50% | 1 | 40.11% | 33.43% | +6.67 (+3.64 to +9.63) | 241 / 153 |
| 50% | 2 | 39.35% | 34.19% | +5.16 (+2.27 to +8.11) | 229 / 161 |

Moving from 70% to 50% cost greedy **6.57 points** (4.85 to 8.31) and protected random **9.81** (8.06 to 11.57). These two levels cannot locate a cliff. A separate **post hoc** paired comparison of the gaps, (greedy − protected) at 50% minus the same gap at 70%, gives +3.23 points (pointwise 95% interval +0.83 to +5.56). The seed estimates were −0.76, +7.13 and +3.34. The interaction is a hypothesis for replication.

## Reference models and absolute accuracy

| Reference | Correct / 1,319 | Accuracy | Mean tokens |
|---|---:|---:|---:|
| Full reasoning, seed 0 | 680 | 51.55% | 299.9 |
| Untouched Mistral | 631 | 47.84% | 249.4 |
| Uniform deletion at 70%, seed 0 | 370 | 28.05% | 245.7 |
| Uniform deletion at 50%, seed 0 | 138 | 10.46% | 175.6 |
| Answer only, seed 0 | 70 | 5.31% | 8.6 |

Full reasoning beat untouched Mistral by 3.71 points (pointwise 95% interval +0.45 to +6.97). The strongest pruned student, greedy 70% seed 0, scored 46.40%. Its difference from untouched Mistral was −1.44 points (−4.85 to +1.90). The observed ordering alone cannot establish that every pruned student is worse. In particular, the [seed-0 dev lead over untouched Mistral](stage_b3_c.md) did not carry over.

In seed 0, switching the comparator from uniform to protected random shrank greedy's lead from **18.35 to 2.12 points** at 70% and **26.84 to 1.36** at 50%. Protection beat uniform by 16.22 points (13.19 to 19.26) and 25.47 (22.59 to 28.36), respectively. Uniform has only one seed. These comparisons cannot assign a causal fraction of greedy's improvement to particular symbols.

## Output length and scoring checks

| Kept | Mean generated tokens, greedy / protected | Paired gap, tokens (95% interval) | Unparsed | Truncated | Repetition flag |
|---|---:|---:|---:|---:|---:|
| 70% | 232.5 / 234.8 | −2.3 (−6.0 to +1.6) | 17 / 10 | 17 / 6 | 97 / 16 |
| 50% | 197.5 / 164.0 | +33.5 (+28.4 to +38.6) | 23 / 28 | 23 / 21 | 103 / 20 |

Counts are out of 3,957 responses per policy and level. Flags can overlap. The [evaluator](../eval_student.py) marks a repeated 16-token sequence occurring at least three times. The last-number diagnostic changed the net count of correct responses by at most two per policy and level. For untouched Mistral it raised accuracy from 47.84% to 49.73%. All comparisons above retain the frozen strict score.

At 50%, greedy generated **20.4% more tokens** on average. Among the 3,825 pairs where neither response was truncated or flagged for repetition, the difference was still **31.3 tokens**. Among the 870 pairs where both models answered correctly, it was **29.0**. These subsets describe the outputs. Conditioning on completion or correctness cannot identify whether longer reasoning caused the accuracy difference. Token counts also do not measure latency.

## What changes under an output cap?

**Exploratory dev replay only.** Using the [three-seed dev records](stage_confirm_dev.csv) and [dev reference models](gsm8k_anchors_dev.csv), count a response as correct by budget *b* if it was strictly correct and finished within *b* tokens. Every question stays in the denominator. Charge the smaller of the observed length and *b*. This measures timely completion of the original generations. Models received no instruction to shorten answers, and no new decoding took place. We applied no new caps to the held-out test.

![Fraction of all dev answers that finished correctly by each cap, with matched reference models](gsm8k_budget_dev.svg)

| Output cap | Greedy 50% | Protected 50% | Greedy 70% | Protected 70% | Untouched | Full, seed 0 |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 9.13% | **15.00%** | 3.00% | 2.20% | 2.60% | 0.60% |
| 192 | 27.87% | **32.47%** | 22.73% | 19.20% | 17.80% | 10.40% |
| 256 | 36.27% | 35.20% | **38.40%** | 36.07% | 33.00% | 30.40% |
| 384 | 38.87% | 35.33% | 46.00% | 43.80% | 40.80% | **50.00%** |
| 1,536 | 38.93% | 35.33% | 46.73% | 44.33% | 41.80% | **54.00%** |

At 192 tokens, **40.0%** of greedy 50% responses exceeded the cap, compared with **16.6%** for protected 50%. Protected led by 6.8, 5.4 and 1.6 points across the three seeds. At the original 1,536-token limit, greedy led in all three. A common cap still allows different average costs. At 192 the two policies used an estimated 163.4 and 146.6 tokens, respectively. The displayed budgets illustrate the pattern on dev. They do not identify a universal crossover.

## Recommended next study

1. **Test the budget trade-off first.** Reuse the 12 paired students, untouched Mistral and full SFT. Before opening a fresh arithmetic evaluation set, lock a strict short cap and a generous cap, the prompt, grading and the paired difference in policy gaps across budgets. Use dev to check the actual decoder's stop behavior against replay, including completions exactly at the cap. Report accuracy, completion rate, average tokens and latency under the same serving settings. Use a separate analysis for equal average token cost. The current GSM8K test has already informed this proposal.
2. **Make the protected control independent of greedy.** Target the floor of each original Mistral length times the desired fraction directly. First compare the resulting training files with the existing controls on CPU. Time construction and count changed rows before deciding whether new student fits are necessary. The current control depends on greedy for its target length, so its stand-alone cost advantage remains unmeasured.
3. **Expand only where it changes the claim.** Add the four missing uniform students for a three-seed protection-versus-uniform estimate. Add independent seeds or another task to establish generality. Prioritize a 40% midpoint only if locating a threshold becomes the main question again.

## Audit and replay

All four [Explorer jobs](../../README.md#held-out-gsm8k-evaluation) completed with exit code zero. The two H200 jobs used 1,692 and 2,154 seconds, totaling **1.07 GPU-hours**. The [updated ledger](explorer_gpu_20261229.tsv) covers 52 single-GPU allocations and **117.03 GPU-hours**, including interrupted work. It excludes CPU jobs and queue time. Queue time runs from Slurm eligibility to start. The historical `gpu` requests were all 3–8 hours, while `gpu-short` requests were at most two hours. These records lack a same-duration comparison.

Checked the input inventory, all 34 archived evaluation files and 35 prediction/report hashes, including the decompressed JSONL bytes. All 17 evaluations shared 1,319 unique question hashes and reference answers in order. All summaries reproduced from the saved records, with zero grader errors or decode mismatches on test. The [historical dev leading-space flag](stage_b3_c.md#run-verification) affects the untouched dev reference only. The archived test report SHA-256 is `af19435372fc968d3c80576c514bea61694168b791ba61bd15337d6405072263`.

Run `python prep/replay_gsm8k.py` from the repository root with NumPy. It reproduces both primary and all 34 secondary contrasts, then prints the separate diagnostics. The test CSV omits question text, gold answers and generated text. A blank seed denotes untouched Mistral. Raw predictions remain in `~/efficient_reasoning/manifests/gsm8k_test_v1/` on Explorer.
