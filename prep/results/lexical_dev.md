# Can tiered lexical pruning compete with Greedy on short answers?

**GSM8K dev · 29 December 2026 ET** · [Formal Lex report](formal_lex_gemini_dev.json) · [Guard report](guard_dev.json) · [Replay](../replay_lexical.py) · [Frozen Guard protocol](../../reproduction_plan.md#frozen-math-guard-study-29-december-2026)

At 50% training retention, Formal Lex scored **38.53%** against Greedy's **38.93%**, with **28.77 fewer generated tokens** per answer. The accuracy interval allows both a meaningful loss and a gain. By 192 tokens, Formal Lex had finished **113 more correct responses** across 1,500 paired generations. This advantage diminished as the cap increased. At 70% retention both mean accuracy and output length were close.

![Correct dev answers by output cap for four policies at 50% training retention](lexical_budget.svg)

## Epoch 5 on the same 500 questions

The percentage kept refers to the teacher's training rationale, measured in Mistral tokens. All students received only the question and task instruction. Each seed used 1,024 training questions and 183 updates. The strict score counts unparsed and truncated answers as wrong. The original generation limit was 1,536 tokens.

| Kept | Policy | Seed 0 | Seed 1 | Seed 2 | Mean | Mean output tokens |
|---|---|---:|---:|---:|---:|---:|
| 50% | [Protected random](stage_confirm.md) | 35.8% | 36.0% | 34.2% | 35.33% | 154.4 |
| 50% | [Math Guard](../math_guard.py) | 36.2% | 39.2% | 34.2% | 36.53% | 159.0 |
| 50% | [Formal Lex](../formal_lex_gemini.py) | 41.0% | 37.4% | 37.2% | 38.53% | 170.6 |
| 50% | Greedy JOINT | 36.8% | 40.8% | 39.2% | 38.93% | 199.3 |
| 70% | Protected random | 45.4% | 43.8% | 43.8% | 44.33% | 233.4 |
| 70% | Formal Lex | 46.6% | 45.0% | 47.6% | 46.40% | 232.6 |
| 70% | Greedy JOINT | 49.2% | 46.4% | 44.6% | 46.73% | 233.7 |

The similar means do not establish equivalence. [Untouched Mistral and full reasoning SFT](stage_confirm.md#how-to-interpret-the-advantage) scored 41.8% and 54.0% on dev. The [previous test](gsm8k_test.md) covered neither new policy. All new results are exploratory.

## Formal Lex paired results

| Kept | Formal Lex minus | Accuracy gap by seed, pp | Mean gap, pp [95% interval] | Mean output token gap [95% interval] |
|---|---|---|---|---|
| 50% | Greedy | +4.2, −3.4, −2.0 | −0.40 [−3.20, +2.40] | −28.77 [−40.08, −16.86] |
| 50% | Protected random | +5.2, +1.4, +3.0 | +3.20 [+0.33, +6.07] | +16.14 [+6.77, +26.35] |
| 70% | Greedy | −2.6, −1.4, +3.0 | −0.33 [−3.00, +2.27] | −1.16 [−7.63, +4.89] |
| 70% | Protected random | +1.2, +1.2, +3.8 | +2.07 [−0.80, +4.80] | −0.85 [−5.80, +4.26] |

At 50%, Formal Lex beat protected random in every seed. Its ranking against Greedy varied. Of 1,500 pairs, 221 were correct only for Formal Lex and 227 only for Greedy. The 357 pairs where both were correct averaged 123.7 and 160.4 tokens. Excluding any truncation or repetition flag left 1,433 pairs averaging 147.3 and 185.7 tokens. These conditional checks describe length differences without establishing causality.

Going from 70% to 50% cost Formal Lex 7.87 points [5.13, 10.60], Greedy 7.80 [5.13, 10.40] and protected random 9.00 [6.07, 12.00]. Formal Lex still loses substantial accuracy as supervision shrinks. Comparing Formal Lex with Guard at 50% post hoc gives +2.00 points [−0.53, +4.53] and +11.58 tokens [+0.59, +22.78].

The [original comparison function](../formal_lex_gemini.py) averages the three seed differences per question and resamples 500 questions together 10,000 times with NumPy seed 20261228. Intervals are pointwise, conditional on these fits, with no adjustment across comparisons. Neither equivalence nor noninferiority was prespecified.

## Math Guard paired results

The [guard](../stage_guard.py) filters the same random permutation to preserve printed numbers, selected commands, flat fractions and separators. Its three training fingerprints matched the audit. It hit 2,611 of 3,072 length targets exactly. Ten examples could not reach the target along the filtered order. The largest absolute deviation was 24 tokens. Pooled retention was 49.99%. The comparison estimates the effect of this whole rule set. It cannot isolate decimal protection.

| Guard minus comparator | Protected random | Greedy JOINT |
|---|---:|---:|
| Strict accuracy, pp | +1.20 [−1.53, +3.87] | −2.40 [−5.13, +0.27] |
| Generated tokens | +4.55 [−1.54, +11.35] | −40.35 [−49.60, −30.83] |
| Correct by 192, pp | +2.53 [0.00, +5.00] | +7.13 [+4.40, +9.73] |
| Finished by 192, pp | +2.13 [−0.07, +4.40] | +25.53 [+22.33, +28.67] |
| Tokens charged through 192 | −3.06 [−4.75, −1.42] | −19.90 [−21.87, −17.86] |

Only strict accuracy against protected random was primary. Seed differences were +0.4, +3.2 and 0.0 points. Pointwise 95% intervals resample 500 questions together across the three fitted seeds with 10,000 draws and NumPy seed 20261229. They condition on the fitted models. Treat all dev comparisons as exploratory.

## Where the ordering changes

Each cell shows **percent correct by the cap / mean tokens charged**. Replay keeps all questions in the denominator, credits only strict successes that finished by the cap, and charges the smaller of the recorded length and the cap. The guard study specified 192 tokens. Other caps are descriptive sensitivity checks. No prompt changed and no new decoding took place.

| Output cap | Formal Lex 50% | Guard 50% | Protected 50% | Greedy 50% | Greedy 70% | Full SFT, seed 0 |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 20.13 / 119.9 | 18.60 / 120.5 | 15.00 / 121.5 | 9.13 / 124.3 | 3.00 / 127.4 | 0.60 / 127.9 |
| 160 | 30.80 / 135.4 | 30.93 / 136.0 | 26.53 / 138.2 | 20.47 / 147.4 | 10.60 / 156.3 | 1.80 / 159.5 |
| **192** | **35.40 / 143.4** | **35.00 / 143.5** | 32.47 / 146.6 | 27.87 / 163.4 | 22.73 / 179.7 | 10.40 / 189.3 |
| 224 | 37.27 / 147.0 | 36.00 / 146.7 | 34.40 / 150.2 | 33.27 / 173.6 | 32.33 / 196.7 | 19.40 / 214.9 |
| 256 | 38.13 / 148.9 | 36.33 / 148.2 | 35.20 / 151.7 | 36.27 / 179.9 | 38.40 / 208.4 | 30.40 / 236.2 |
| 384 | 38.53 / 152.1 | 36.53 / 150.2 | 35.33 / 152.8 | 38.87 / 187.9 | 46.00 / 224.9 | 50.00 / 278.4 |
| 1,536 | 38.53 / 170.6 | 36.53 / 159.0 | 35.33 / 154.4 | 38.93 / 199.3 | 46.73 / 233.7 | 54.00 / 294.6 |

The 192-token analysis for Formal Lex is **post hoc**. Formal Lex finished 83.2% of responses by 192 versus 60.0% for Greedy 50%. It had 531 correct versus 418, a gap of +7.53 points [+4.87, +10.20], with 20.03 fewer charged tokens [18.04, 22.01]. Each seed favored Formal Lex (+11.0, +7.2, +4.4 points). Against Guard the gap was +0.40 [−1.93, +2.80]. At 256, Greedy 70% reached 38.40% versus 38.13% for Formal Lex 50%, at a higher mean charge of 208.4 versus 148.9 tokens.

At 50%, Guard finished 1,283 of 1,500 responses by 192 tokens and got 525 correct. Greedy finished 900 and got 418 correct. After token 192, Guard added 23 correct responses and Greedy added 166. This accounts for the reversal from 107 more correct responses to 36 fewer. These counts describe response timing. They cannot establish that extending an individual answer improves its reasoning.

## What changed in the generated math?

Applying the [Formal Lex leading-zero regex](../formal_lex_gemini.py) to all epoch-5 texts at 50% flagged **177** protected random responses, **2** Guard, **3** Formal Lex and **1** Greedy. Each policy has 1,500 responses. The two Guard and three Formal Lex flags all came from comma-separated numbers such as `1,080`. The pattern is a diagnostic with false positives. The total is not a count of proven arithmetic errors.

For example, on dev index 34, seed 0, protected random wrote `030` and `020` when computing a price increase and discount. Guard wrote `0.30` and `0.20`. Both returned the correct final price of 52. In fact, 62 of the 177 flagged protected random responses scored correct. This helps explain why final-answer accuracy alone can miss a change in written reasoning. It cannot identify the contribution of decimal protection to accuracy.

## Next decision

1. **Check whether Greedy can be removed from preparation.** Both lexical policies target the realized Greedy length. On the three frozen 50% training files, the independent target `floor(full Mistral reasoning tokens / 2)` matched 2,576 of 3,072 realized targets exactly, 3,071 within one token and all within two. The mean absolute difference was 0.162 tokens. Rebuild locally with the independent target, measure how many decoded traces change and time the whole preprocessing pass, including tokenization. Similar targets alone do not guarantee identical training data.
2. **Test one fixed budget on fresh questions.** Freeze 50% Formal Lex versus 50% Greedy, epoch 5, identical prompts and an actual 192-token generation cap. Score strict correct completions over all questions. Include completion, charged tokens, truncation, and full-limit accuracy as secondary outcomes. Choose any acceptable full-accuracy loss before seeing results. The current data do not establish a one-point noninferiority margin. Start with the saved models to test generalization across questions. New training seeds are needed to test variation across fits.
3. **Keep interpretation narrow.** Short-budget behavior is the promising result. A claim of cheaper independent pruning also needs the first check and a downstream comparison for any changed training targets. Further lexical rules or scaling can wait.

## Formal Lex diagnostics and job failure

Formal Lex orders deletions by lexical tier, randomizing within tiers. Both new methods use the realized length of each Greedy trace as a target. Neither runs Lean or verifies proofs. An independent cost claim would require a target chosen without Greedy.

The saved build audit reports 5,288 of 5,300 simple equation matches and 2,672 of 2,675 decimal matches at 50%, rising to 5,296 and 2,675 at 70%. The audit counts regex matches shared by the source and pruned text, including multiplicities. It does not verify arithmetic, operand roles, units or the link between steps. List numbers can be removed. At 50%, the three epoch-5 summaries recorded 3, 7 and 14 truncated generations. At 70%, all three seeds scored higher at epoch 4 (51.0%, 46.4%, 49.4%) than at epoch 5. Keep epoch 5 primary to avoid selecting on the evaluation set.

On 29 December 2026 ET, jobs 13117659–13117661 completed. Both GPU jobs finished all seeds. The last checkpoint persisted at 23:12:43 ET. The run contains six epoch-5 checkpoints, 30 dev prediction files and 30 summaries. CPU job **13117662** on **short**, node d0143, ran 23:13:17–23:13:26 ET and ended **FAILED, 1:0**. The log records **`KeyError: 'sha256'`** in `formal_lex_gemini.py`, line 607, at the summary lookup. The [evaluator](../eval_student.py) stores no such field. This is a software error. No allocation or memory failure appears in the log. The job produced no paired report. No retries or resubmissions were made.

Explorer paths relative to `/scratch/zha.j/efficient_reasoning/` are `formal_lex_gemini_v1/{build_audit.json,train/,eval/}` and `logs/er_flx_gem_compare_13117662.out`.

## Verification and replay

The local Guard report matched the scratch and home copies (SHA-256 `64657569ec94ea040afb95704eb40a3ce6e4683a2a7bd570538439c0c074c976`). Verified the 31 Guard and 120 baseline manifest entries. For Formal Lex, checked the training input hashes, plans, 183 updates per fit and all 30 predictions and 30 summary files against separate copies in the home archive. The [local report](formal_lex_gemini_dev.json) records newly computed SHA-256 values for those 60 files. These hashes record the reviewed copies, since there was no original per-output hash manifest for Formal Lex.

Recomputed summaries and checked question indices, hashes, gold answers, evaluation settings and strict scoring flags across 105 files (52,500 predictions). No grader errors or decode mismatches were recorded. This checks stored outcomes without rerunning generation or the original answer parser. The original paired estimator ran locally on the verified rows ordered by dev index. The failed Slurm job and its submission bundle remain unchanged.

Run `python prep/replay_lexical.py` from the repository root with NumPy. It reproduces both sets of paired contrasts from the [Formal Lex](formal_lex_dev.csv), [Guard](guard_dev.csv) and [baseline](stage_confirm_dev.csv) epoch-5 tables and prints the exploratory cap analysis. The tables omit questions, answers and model text.
