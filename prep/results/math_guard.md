# When pruning changes a number

**GSM8K training split · 29 December 2026** · [Audit code](../audit_math.py) · [Counts](math_guard.json) · [Proposed mask](../math_guard.py) · [Tests](../test_math_guard.py)

**Both policies can drop a decimal point while keeping every digit.** The strongest random control was particularly exposed. At 50% retention it made this change in 609 of 698 training traces containing a decimal. Greedy did so in 21. This gives a concrete reason to strengthen the comparator before attributing the [4.40-point test gap](gsm8k_test.md) to how greedy scores reasoning. The audit cannot estimate how much of the gap the damage explains.

## Direct evidence

The table identifies the training question index and the zero-based character offset in the original reasoning. Each example was checked against the decoded training target. Final answers are outside the pruning region.

| Seed | Train index | Offset | Policy | Source | Surviving text |
|---:|---:|---:|---|---|---|
| 0 | 3966 | 255 | Digit-only at 70%, protected random at 70% and 50% | `$0.2` | `$02` |
| 0 | 64 | 387 | Protected random at 70% | `$2.5/mile` | `$25/mile` |
| 0 | 124 | 398 | Greedy at 50% | `$5.25` | `$525` |
| 2 | 2682 | 366 | Greedy at 70% and 50% | `0.5 pounds` | `05 pounds` |

The tokenizer represents `0.2` as three tokens. The [digit check](../stage_b2.py) concatenates surviving digits, so it accepts both `0.2` and `02`. The [operator list](../stage_b3_c.py) omits the decimal point. [Greedy JOINT](../prune_greedy.py) scores single-token deletions without an arithmetic constraint.

| Policy | Decimal occurrences | Only the point deleted | Traces affected / traces with decimals | Partial deletion of any kind | Entire decimal removed |
|---|---:|---:|---:|---:|---:|
| Digit-only 70%, seed 0 | 867 | 306 | 146 / 232 | 306 | 0 |
| Protected random 70% | 2,675 | 1,057 | 460 / 698 | 1,063 | 0 |
| Greedy 70% | 2,675 | 5 | 4 / 698 | 687 | 118 |
| Protected random 50% | 2,675 | 1,803 | 609 / 698 | 1,812 | 0 |
| Greedy 50% | 2,675 | 36 | 21 / 698 | 875 | 560 |

The four paired rows each cover 1,024 training questions across three seeds, or 3,072 trace instances. There are 2,746 distinct question–reasoning pairs. Reused traces and nested retention levels are correlated. Digit-only has one seed. Each decimal has digits on both sides of the point and may include grouped thousands. The rule excludes leading-dot shorthand such as `.5`. Partial deletions include point-only losses and potentially value-preserving edits such as dropping a trailing zero. Whole removal is omission. These categories measure edits to source spans, with no assumption about the parse of surrounding text.

Of 38 occurrences of `0.2`, protected random deleted only the point 12 times at 70% and 24 times at 50%. Greedy did so zero times at either level. Digits surviving a local edit can also run into another number. At 50%, 2,834 of 6,212 recognized LaTeX commands were partially deleted by protected random and 390 by greedy. The six commands are listed below.

## Smallest useful change

I compared two modifications using the same seeded random orders and realized Mistral length targets. The check compares the ordered list of printed number strings before and after deletion. A number is a run of ASCII digits with optional internal dot, comma or colon followed by more digits. This detects merged runs as well as separator loss. It deliberately flags changes such as `1,000` to `1000` even when the numerical value is unchanged.

| Random policy | Changed number sequence at 70% | Changed number sequence at 50% |
|---|---:|---:|
| Original digit and operator rule | 1,574 / 3,072 | 2,445 / 3,072 |
| Also protect each point between digits | 1,326 / 3,072 | 2,344 / 3,072 |
| Proposed mask | **0 / 3,072** | **0 / 3,072** |

The [Lean reference on numeric literals](https://lean-lang.org/doc/reference/latest/Terms/Numeric-Literals/) treats a decimal part as part of one literal. We borrow that idea for text. Running Lean or translating teacher prose to formal proofs would solve a much larger problem. A syntactically valid new integer can still be the wrong number.

1. Scan the original reasoning once for numeric spans, selected symbols, parentheses, braces, flat fractions and six commands (`\times`, `\div`, `\cdot`, `\frac`, `\sqrt`, `\approx`). Keep the command delimiter too. Preserving flat fractions blocks changes like `\frac{3x}{2}` to `\frac{3}{2}`.
2. Map the protected characters to original tokenizer offsets. Keep overlapping token pieces together. Where two numbers could fuse, preserve one separating token, preferring the last one that the original deletion order would remove.
3. Filter the random deletion order once and use the existing length matcher. Check the number, command and flat-fraction sequences after decoding. Report unreachable targets and actual lengths.

The new random replay preserved all three sequences on all 6,144 outputs. These are lexical checks. A variable outside a protected fraction, a sign's scope, a unit, an operand or the relationship between two steps can still change. The mask also protects some Markdown punctuation. Further special cases should be justified by a measured effect on training.

## Cost and next decision

The mask took about **0.52 seconds** over 3,072 traces with offsets and permutations already available on this Windows machine. The same single local run including construction and Mistral length matching took about 24 seconds with six tokenizer threads. These timings exclude loading the files, reconstructing the original paths, training and inference. The added mask uses linear scans with no model calls. Computing lengths for every prefix still incurs the existing retokenization cost.

The protected share rose from 24.00% to 33.21% of Qwen tokens. Pooled Mistral retention was 69.91% and 49.99%. At 70% all traces were within two tokens of the target. At 50%, 3,063 of 3,072 were within two, and 10 had a minimum above target along the new order. The largest excess was 24 tokens. Keep those traces in the main comparison, report the mismatches and avoid relaxing the constraint silently.

**Recommendation.** First train only the three new random-control students at 50% on the same traces and compare with both existing policies on dev. Report accuracy, output length and completion under a fixed budget. This isolates the change in the control as a package. A benefit would still leave the specific contribution of decimals unresolved. Keep the original test results fixed. Use fresh held-out data for any new confirmatory claim.

**Decision, 29 December.** Greedy stays frozen with its original deletion rule. The [follow-up protocol](../../reproduction_plan.md#frozen-math-guard-study-29-december-2026) adds only the three guarded random students at 50%.

## Reproduction

Run `python prep/audit_math.py ROOT` with the project directory from Explorer as ROOT and Python `tokenizers` installed. It reads the original B1, B2, B3, C, C2 and confirmation directories and both pinned tokenizer JSON files. The audit replays the 13,312 saved training rows, checks decoded targets including unchanged answers and Mistral counts, then constructs both new variants in memory. The 12 primary training files also matched the [held-out evaluation](gsm8k_test.md) input inventory by SHA-256. No test predictions enter the audit. Run `python -m unittest discover -s prep -p test_math_guard.py` for the synthetic checks.
