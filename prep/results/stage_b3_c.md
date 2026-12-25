# What survived pruning on GSM8K?

**Explorer · 25 December 2026 · [Frozen protocol](../../reproduction_plan.md#frozen-b_3-and-c-screening-protocol-22-december-2026) · [Job ledger](../../README.md#stage-b_3-and-c)**

At 70% retention, **which digits and surrounding tokens survive matters**. Greedy beat a control with the same digit count per example by 8.4 points. Its advantage over a much simpler rule protecting all digits and selected operators remains uncertain. At 10%, neither greedy nor random showed a clear benefit over answer-only training.

![Student accuracy by actual Mistral retention and paired differences at 70%](stage_b3_c.svg)

Every student started from the same Mistral weights and saw the same 1,024 training examples in the same order for 183 updates. Epoch 5 is primary. Best scores reuse the 500 dev questions for selection and evaluation. All intervals are pointwise 95% paired bootstrap intervals from 10,000 question resamples within seed 0. They exclude variation across training seeds. No test results enter this analysis.

## B_3 · What accounts for the 70% gap?

All seven conditions retained 69.86–69.91% of pooled Mistral reasoning tokens. Digit retention counts ASCII digits in training rationales, excluding final answers. Equation matches are an exploratory check described below.

| Policy | Dev accuracy | Best dev (epoch) | Greedy lead in points (95% interval) | Digits retained | Equations matched |
|---|---:|---:|---:|---:|---:|
| Greedy JOINT | 49.2% | 49.2% (5) | — | 93.0% | 85.1% |
| Random protecting digits and operators | 45.4% | 47.4% (2) | 3.8 (−1.2 to 8.6) | 100% | 68.5% |
| Random protecting digits | 44.2% | 47.2% (3) | 5.0 (0.4 to 9.4) | 100% | 33.3% |
| Random matching greedy's digit count | 40.8% | 44.8% (2) | 8.4 (3.8 to 13.0) | 93.0% | 25.9% |
| Surprisal protecting digits | 39.8% | 39.8% (5) | 9.4 (4.4 to 14.2) | 100% | 19.0% |
| Uniform random | 26.8% | 39.6% (2) | 22.4 (17.6 to 27.2) | 70.3% | 6.1% |
| Surprisal | 6.0% | 8.8% (1) | 43.2 (38.4 to 48.0) | 23.8% | 1.1% |

- **Digit protection rescued surprisal.** It gained 33.8 points (29.2 to 38.4). Unprotected surprisal kept only 9,452 of 39,692 digits despite retaining about 70% of tokens. Protecting digits also lifted uniform random by 17.4 points (12.6 to 22.2).
- **Digit count alone falls short.** Matching greedy's per-example count lifted uniform random by 14.0 points (9.2 to 18.6). Greedy still got 91 dev questions right that this control missed, while the reverse happened on 49. Both retained 36,895 digits. The control can change which digits survive, which numbers they form and the context around them.
- **The incremental benefit of operators is unresolved.** Adding operator protection to digit protection gained 1.2 points (−3.4 to 5.8). The interval for greedy versus this stronger control also spans zero. Neither comparison establishes equivalence. The rule protects individually decoded Qwen tokens containing digits or `+-*/=%^×÷−`. Decimal points, separators and LaTeX commands can still disappear.

## C · How quickly does accuracy fall?

Full reasoning scored 54.0%, untouched Mistral 41.8% and answer-only 4.4%. Retained gain measures the fraction of the **49.6-point full-minus-answer gap** recovered by each student. A positive gain can coexist with a score below untouched Mistral.

| Target | Actual retention, greedy / random | Greedy | Random | Greedy lead in points (95% interval) | Gain retained, greedy / random |
|---|---:|---:|---:|---:|---:|
| 90% | 89.86 / 89.90% | 51.0% | 44.8% | 6.2 (1.4 to 11.0) | 94.0 / 81.5% |
| 80% | 79.89 / 79.93% | 50.4% | 38.0% | 12.4 (7.6 to 17.0) | 92.7 / 67.7% |
| 70% | 69.87 / 69.90% | 49.2% | 26.8% | 22.4 (17.6 to 27.2) | 90.3 / 45.2% |
| 50% | 49.96 / 49.99% | 36.8% | 10.2% | 26.6 (22.0 to 31.2) | 65.3 / 11.7% |
| 30% | 29.88 / 29.91% | 21.6% | 7.0% | 14.6 (10.4 to 18.8) | 34.7 / 5.2% |
| 10% | 9.87 / 9.91% | 6.2% | 6.0% | 0.2 (−2.6 to 2.8) | 3.6 / 3.2% |

**There are two different thresholds of interest.** At 70%, greedy beat untouched Mistral by 7.4 points (1.8 to 13.0). At 50% the estimate was −5.0 (−10.6 to 0.6). At 30% it was −20.2 (−25.8 to −14.8). For the separate threshold of retaining at most 10% of the reasoning gain, the first observed points going downward were 10% for greedy and 30% for random. At 10%, greedy beat answer-only by just 1.8 points (−0.8 to 4.4). Greedy and random got 31 and 30 answers right, respectively, with only six correct in common.

**The coarse sweep cannot establish a cliff.** Greedy lost only 1.8 points from 90% to 70%. The next three drops were 12.4 (7.8 to 17.0), 15.2 (10.4 to 20.0) and 15.4 (11.6 to 19.4) points. Each interval spans 20 retention points. The protocol requires a drop of at least five points over at most ten retention points, twice the slope of both neighbors and confirmation across seeds. A narrower transition could lie between measurements.

## Training and output checks

| Student | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Mean output tokens at epoch 5 | Unparsed / truncated / repeated at epoch 5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Greedy 50% | 36.6 | **40.2** | 32.2 | 38.2 | 36.8 | 200.7 | 6 / 6 / 10 |
| Random 50% | **27.0** | 25.0 | 16.4 | 13.4 | 10.2 | 172.8 | 0 / 0 / 2 |
| Greedy 30% | 21.4 | **23.0** | 21.2 | 20.8 | 21.6 | 155.9 | 4 / 4 / 16 |
| Random 30% | 7.2 | **11.6** | 7.4 | 5.8 | 7.0 | 108.2 | 3 / 2 / 2 |
| Greedy 10% | **7.4** | 6.0 | 6.0 | 7.0 | 6.2 | 79.7 | 7 / 7 / 17 |
| Random 10% | 1.4 | **6.6** | 6.4 | 5.6 | 6.0 | 35.9 | 1 / 0 / 0 |

Epoch columns show accuracy in percent. Diagnostic counts can overlap. At 50%, the greedy lead was 9.6 points at epoch 1, 15.2 at epoch 2 and 26.6 at epoch 5. Selecting each student's best epoch gives 13.2 points. Random's mean training loss over the last ten updates of each epoch fell from 2.23 to 0.038 as dev accuracy fell. This is consistent with overfitting to damaged traces.

At 10%, early generation failures were severe. Random hit the length limit on 427 of 500 questions in epoch 1 and zero in epoch 5. Greedy went from 127 to seven. At epoch 5, only seven greedy outputs and one random output were unparsed or truncated. The lenient last-number grader gave the same accuracy as strict grading for both. The low final accuracy persists even after most formatting failures disappear.

## Exploratory check on training traces

For each example, compare the full rationale with the pruned rationale before the unchanged answer. Match simple expressions such as `12 + 3 = 15` by their exact operands, operator and result, ignoring whitespace. Across the 1,024 full rationales, 665 contained at least one matchable expression, for 1,777 total. Greedy and the digit-count control at 70% preserved 1,512 and 461 respectively. At 50%, 30% and 10%, greedy preserved **993, 385 and 34**, compared with **11, 1 and 0** for uniform random.

This check measures textual overlap. It misses many equations, can match fragments of larger expressions and does not evaluate arithmetic. Protecting operators doubled the match rate over digit-only random while accuracy rose only 1.2 points. Equation survival is a plausible clue, with limited evidence for a causal effect.

To reproduce the count, pair rows by `idx` from `sft_data/scale_v1/conditions/full_n1024.jsonl` and each stage's `data/conditions/*.jsonl` under the Explorer scratch root. Sum `sum((expressions(full) & expressions(pruned)).values())` over pairs.

```python
import re
from collections import Counter

number = r"[0-9]+(?:\.[0-9]+)?"
op = r"([+*/×÷−-]|\\times|\\div)"
pattern = re.compile(
    rf"(?<![0-9.])({number})\s*{op}\s*({number})\s*=\s*({number})(?![0-9]|\.[0-9])"
)

def expressions(row):
    return Counter(pattern.findall(row["target"][:row["reasoning_chars"]]))
```

## What to measure next

1. **Prioritize 60% retention** to probe the change between 70% and 50%. Add 20% to narrow the low-gain region. A 5% point is less informative while both methods are already close to answer-only at 10%.
2. **Compare greedy with digit-and-operator protection at 70% and 50%** across at least three seeds, checking feasibility at 50%. Keep epoch 5 primary and show the whole training curve. The simpler control is competitive at 70% and untested at 50%.
3. **Test context loss** with the planned loss-masking control around the decline. Keep the full trace visible and supervise the selected tokens and answer. Report the extra compute separately.

## Run verification

Slurm and the 13 logs under `/scratch/zha.j/efficient_reasoning/logs/er_*_128192{48..60}.out` agree on successful completion. The last comparison finished at 04:34:34 ET on 25 December. The eight single-H200 allocations totaled 12.19 GPU-hours, including 9.08 for extending 672 paths. Both builds verified the two tokenizer environments. All nine students logged 183 updates. The 45 new evaluations had zero grader errors and zero decode mismatches.

The reports `stage_b3_12819248/stage_b3.json` and `stage_c_12819251/stage_c.json` cover 76 and 91 prediction files. Both reuse all 61 B_2 summaries unchanged. The historical untouched baseline flags 500 decode mismatches. Its files match the [pinned Stage A hashes](../build_scale.slurm), all 500 texts start with a space, and the [later diagnostic](../eval_student.py) allows that leading space. Grading uses the original generated text. The flag does not enter correctness.
