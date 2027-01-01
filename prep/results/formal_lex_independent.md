# How much accuracy can a shorter answer retain?

**GSM8K dev · 1 January 2027 ET** · [Protocol](../../reproduction_plan.md#independent-formal-lex-29-december-2026) · [Explorer jobs](../../README.md#independent-formal-lex-at-50-and-70) · [Comparison](formal_lex_independent_dev.json) · [Outcomes](formal_lex_independent_dev.csv) · [Replay](../replay_independent_lex.py)

**The clearest gain is at a short output budget.** By 192 generated tokens, independent Formal Lex 50% finished 550 correct responses versus 418 for Greedy 50% across the same 1,500 question–seed pairs. The advantage fell to three responses at 1,536 tokens. At 70% retention, the mean student outscored untouched Mistral while generating less text. That accuracy gain remains uncertain. Full reasoning SFT still has the best full-limit accuracy.

## What changed

[Formal Lex](../formal_lex_gemini.py) deletes tokens in tiers, with late deletion of mathematical symbols, many numbers and separators. It offers no proof or semantic guarantee. The [new builder](../formal_lex.py) derives each target from the original Mistral reasoning length without using a Greedy score or path. All 1,024 training questions and final answers were kept. The same Qwen2.5-7B-Instruct trace within each seed supplied both retention levels. The six Mistral-7B-Instruct-v0.3 fits ran 183 updates each.

| Training rationale kept | Actual pooled range across seeds | Changed texts vs [old version](lexical_dev.md) | Simple equations matched | Decimals matched |
|---|---:|---:|---:|---:|
| 50% | 49.93–49.95% | 427 / 3,072 | 5,288 / 5,300 | 2,672 / 2,675 |
| 70% | 69.86–69.87% | 372 / 3,072 | 5,296 / 5,300 | 2,675 / 2,675 |

The audit compares multisets of detected expressions in the teacher and pruned text. A preserved equation can still occur in a misleading context. Neither cut introduced replacement characters or answer-boundary errors.

## Accuracy and generation cost

Each response contains the whole generated continuation, including the final answer. All 500 questions count, including unparsed or truncated failures. The reported rates average seeds 0–2 for each pruned policy. [Untouched Mistral and full SFT](gsm8k_anchors_dev.csv) each have one prediction per question. Full SFT uses training seed 0.

| Student | Correct by 192 | Mean tokens charged at 192 | Accuracy at 1,536 | Mean tokens at 1,536 | Correct / 1k output tokens |
|---|---:|---:|---:|---:|---:|
| Untouched | 17.80% | 178.1 | 41.80% | 251.9 | 1.659 |
| Full Qwen SFT | 10.40% | 189.3 | **54.00%** | 294.6 | 1.833 |
| Formal Lex 70% | 22.67% | 181.3 | 46.27% | 231.9 | 1.995 |
| Greedy 70% | 22.73% | 179.7 | 46.73% | 233.7 | 1.999 |
| Formal Lex 50% | **36.67%** | **141.7** | 39.13% | 160.7 | **2.436** |
| Greedy 50% | 27.87% | 163.4 | 38.93% | 199.3 | 1.953 |
| Math Guard 50% | 35.00% | 143.5 | 36.53% | 159.0 | 2.298 |
| Protected random 50% | 32.47% | 146.6 | 35.33% | 154.4 | 2.288 |

The 192-token measure replays saved 1,536-token generations. It credits strict successes finished by the cap and charges every attempt the smaller of its length and the cap. It measures neither latency nor responses to a budget instruction.

| Formal Lex minus reference | Full accuracy gap in points [95% interval] | Mean output gap [95% interval] |
|---|---:|---:|
| 50% vs Greedy 50% | +0.20 [−2.53, +3.00] | −38.68 [−48.34, −29.06] |
| 50% vs protected random 50% | +3.80 [+1.13, +6.47] | +6.23 [−1.56, +14.63] |
| 50% vs untouched | −2.67 [−7.53, +2.13] | −91.28 [−104.67, −78.53] |
| 50% vs full SFT | −14.87 [−18.93, −10.80] | −133.89 [−147.12, −120.40] |
| 70% vs Greedy 70% | −0.47 [−3.13, +2.27] | −1.81 [−8.68, +4.88] |
| 70% vs untouched | +4.47 [−0.40, +9.07] | −20.02 [−32.41, −8.64] |
| 70% vs full SFT | −7.73 [−11.73, −3.67] | −62.63 [−73.89, −52.85] |

**Prespecified dev comparison.** For correct completions by 192, Formal Lex 50% gained **8.80 points** [6.07, 11.60] over Greedy 50%. Seed gains were +10.4, +9.4 and +6.6 points. Completion rose from 60.00% to 86.33%. Against Math Guard the gain was only +1.67 [−0.73, +4.13]. At 70%, the gap against Greedy was −0.07 [−2.27, +2.13]. This evidence supports the 50% short-budget result. It cannot isolate the contribution of mathematical symbols alone.

### How the ranking changes with the cap

Each entry gives percent correct by the cap, then mean tokens charged. Caps other than 192 and the original limit are descriptive.

| Cap | Formal Lex 50% | Formal Lex 70% | Untouched | Full Qwen SFT |
|---:|---:|---:|---:|---:|
| 128 | **21.33 / 119.6** | 2.13 / 127.6 | 2.60 / 125.6 | 0.60 / 127.9 |
| 192 | **36.67 / 141.7** | 22.67 / 181.3 | 17.80 / 178.1 | 10.40 / 189.3 |
| 256 | **38.80 / 146.2** | 38.40 / 210.4 | 33.00 / 210.0 | 30.40 / 236.2 |
| 320 | 39.13 / 147.6 | **43.67 / 222.4** | 38.80 / 226.4 | 42.60 / 264.1 |
| 384 | 39.13 / 148.4 | 45.60 / 227.3 | 40.80 / 234.8 | **50.00 / 278.4** |
| 1,536 | 39.13 / 160.7 | 46.27 / 231.9 | 41.80 / 251.9 | **54.00 / 294.6** |

### Where the shorter outputs come from

At 70%, all three fits improved on untouched Mistral in the sample (+3.6, +6.6, +3.2 points) and used fewer tokens (−14.9, −21.9, −23.3). A breakdown by paired outcomes shows where the mean saving of 20.02 tokens arises. Each contribution is the group's share of pairs times its mean length gap.

| Outcome for Formal Lex 70% / untouched | Pairs | Mean lengths | Contribution to mean gap |
|---|---:|---:|---:|
| Correct / correct | 369 | 211.0 / 192.7 | +4.51 |
| Correct / wrong | 325 | 201.7 / 242.4 | −8.81 |
| Wrong / correct | 258 | 243.5 / 240.5 | +0.51 |
| Wrong / wrong | 548 | 258.5 / 302.9 | −16.23 |

The largest saving comes from joint failures. On jointly correct responses, 70% used more tokens than untouched Mistral. At 50%, the 305 jointly correct pairs averaged 131.2 versus 190.4 tokens. These conditional groups change with the model and support descriptive comparisons only.

**Why a ratio needs an accuracy floor.** In the [earlier test results](gsm8k_test.csv), answer-only SFT would win on correct answers per 1,000 generated tokens (70 correct / 11,334 tokens, or 6.18) over full SFT (680 / 395,513, or 1.72), despite 5.31% vs 51.55% accuracy. Use a quality constraint and report the accuracy–cost curve.

## Limits and verification

All comparisons are exploratory on the same dev questions used in design. Anchor comparisons and outcome groups were added after the run. Pointwise intervals jointly resample 500 questions 10,000 times after averaging across seeds within question, with NumPy seed 20261230. They condition on these fits. The design establishes neither noninferiority nor generalization. In the [previous study](gsm8k_test.md), Greedy 70% beat untouched Mistral on dev but trailed it on test. Formal Lex has no test result here.

Job 13130481 passed 22 tests. The CPU build took 745.9 seconds including 620.5 seconds of loading, excluding verification and audit. All six fits saved epoch-5 checkpoint indices. The six allocations took 3:50:01 in aggregate on one H200 each. The remote comparison checked 30 new evaluations and 105 previous evaluations. The scratch manifest passed and the archive and scratch report hashes matched. Local checks covered the 30 new prediction files, their summaries and 3,000 epoch-5 outcomes, with no new model runs or rescoring from text.

The archive is `~/efficient_reasoning/manifests/formal_lex_independent_v1/13130493/`. The SHA-256 of its `formal_lex_dev.json` is `694b7fcf4c87a47530a54b015e033976f6165ab2dcc1c59c138215a771c0bb35`. Run `python prep/replay_independent_lex.py` from the repository root with NumPy to reproduce the epoch-5 comparisons and the anchor analysis. See the [proposed long-reasoning pilot](../../long_reasoning_pilot.md).
