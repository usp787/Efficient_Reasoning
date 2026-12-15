# Should a reasoning model branch now or share one more step?

**Recommendation · 15 December 2026** — Spend one week on a frozen-model replication and extension. Reserve the remaining three weeks for a result that survives independent sampling. I would skip RL for now.

The [original proposal](literature_review_prompt.md) asks whether we can locate consequential decisions cheaply enough to improve answers. I agree with [Neon](literature_review_Neon.md) and [Opus](literature_review_opus_5.5.md) that prior work covers the core estimator. I would narrow the project to one question.

> **At the same reasoning prefix, if we branch 64 tokens earlier, how often does the extra diversity improve the answer a user actually receives? Can a signal available at that moment tell us when the extra tokens are worth spending?**

There is a precise reason to ask. Your sensitivity $I$ gives the **exact gain in two-candidate coverage** for that local comparison under the assumptions below. Even knowing $I$, answer diversity and the probability of finding a correct answer at every sample count can leave the direction of the voting benefit unknown. Section 2 gives a concrete example.

| Goal | My judgment |
|---|---|
| Demonstrate LLM engineering and research judgment | **Pursue.** Build a reproducible inference and evaluation pipeline. Its most useful output is a trace showing exactly why two policies disagree and what each cost. |
| Claim a new estimator or a new idea of locating important steps | **Drop.** There is direct prior work on both. |
| Produce original empirical research | **Plausible.** Measure the change in returned accuracy caused by moving the fork, isolate the role of repeated wrong answers, and test whether a live policy can use the result. |
| Demonstrate LLM post-training | **Only partially covered.** Frozen rollouts cover data, inference, reward and evaluation. A subsequent controlled update experiment would be separate evidence of training skill. |

## 1. What has already been done?

This is a focused follow-up through **15 December 2026**. I checked the supplied reviews against primary papers and searched arXiv and the web for fork placement, shared prefixes, conditional variance, correlated failures, answer collisions and voting. The table concentrates on work that changes the decision. Venue labels follow proceedings or author records. Other entries are cited as preprints. All model results here are the authors' reports.

| Prior work | What it establishes | What remains to test |
|---|---|---|
| [Sun, Apley & Staum, Operations Research 2011, §2, Eq. 8](https://users.iems.northwestern.edu/~apley/papers/2011%2C%20Efficient%20Nested%20Simulation.pdf#page=3) and [The Variance of Thought, preprint, Def. 1 and §5](https://arxiv.org/pdf/2608.22467#page=2) | Unbiased nested variance estimation is established. Li defines the same policy variance and proposes screening and noise correction. The explicit open problem at the end of §5 concerns **stochastic environments**. | The sampling cost on actual math traces is worth measuring. I would avoid claiming that Li explicitly left this exact math experiment open. |
| [ProbePO, NeurIPS 2026 workshop, Eq. 3, §5.5 and App. F](https://arxiv.org/pdf/2610.24515#page=20) | The authors estimated next-token fork variance **offline** on DeepSeekMath-7B-SFT. Forward entropy had pooled rank correlations of 0.271 on MATH-precalc and 0.268 on GSM8K. The one-position gain over random in Fig. 6b has an interval crossing zero on GSM8K. | Does the result persist within problems, with fresh samples, one consistent decoding policy, and information available before the decision? |
| [Fractured Chain-of-Thought, preprint, §3.1](https://arxiv.org/pdf/2505.12992#page=5) and [Fork-Think, COLM 2026, Algorithm 1](https://arxiv.org/pdf/2606.31484#page=5) | Fractured Sampling varies reasoning depth and solution counts and studies correlated failures. Fork-Think chooses low-confidence locations on a greedy seed path and votes, with 32 branches in its main comparison. | Compare two adjacent branch times from the **same** prefix under unchanged sampling. Separate the local effect from savings against restarting. |
| [EAGer, ICML 2026, Algorithm 1](https://arxiv.org/pdf/2510.11170#page=4) and [DeepLook, EMNLP 2026 workshop, §3](https://arxiv.org/pdf/2607.22602) | Online entropy branching and confidence-based lookahead already exist. EAGer forces two distinct high-probability tokens. DeepLook scores prospective continuations. | Forcing distinct actions changes the sampling distribution. Use it as a separate policy baseline. Charge for every lookahead token. |
| [CIRCUIT, 14 Dec 2026 preprint, §§5.1–5.5](https://arxiv.org/pdf/2612.21581#page=4) | A draft, step replacements and short probes guide routing by change in answer distributions. The reported 98.6% recall is **synthetic**. At 16× budget, macro accuracy is 77.5 vs 76.5 for GUARD across four suites. The setup shares an outcome verifier even though routing itself needs none. | This narrows the opening for a new counterfactual router. Its interventions and family-weighted votes differ from resampling one on-policy block and returning an unweighted vote. |
| [Reasoning Concentrates Errors, preprint, §4 and Table 1](https://arxiv.org/pdf/2609.32035#page=4) and [Reliable Chain-of-Thought via Prefix Consistency, NeurIPS 2026, §3](https://arxiv.org/pdf/2605.07654#page=4) | Repeated wrong answers have been measured across reasoning modes. Regenerating suffixes to reweight votes has also been tried. | Does the tendency to repeat an answer vary with the **quality of the shared block**, and does that explain the effect of moving the fork? |

**What I would replicate.** Start with the direction of [ProbePO Fig. 6](https://arxiv.org/pdf/2610.24515#page=20). Does the highest forward-entropy boundary have greater independently estimated sensitivity than a random boundary in the same trace? Its appendix uses up to five boundaries, six head actions with 32 continuations each and sometimes a tail sample. The backbone, first-action weights and suffixes use different sampling settings. Its [training selector](https://arxiv.org/pdf/2610.24515#page=4) also looks forward on an already generated trace. That is legitimate for training. An inference policy must either generate that lookahead or use the information currently available.

Changing to Qwen3-4B, 64-token blocks and matched sampling makes this a **conceptual replication**. A numerical reproduction would first need the same archived traces, action weighting, entropy convention and grader. A reproduction of ProbePO's RL training gains would require actually training.

## 2. A comparison with a known answer and an open question

Fix prefix $s$, remaining per-path budget, sampler and checker. Draw the next block $A$ with replacement. Let $q_A$ be its probability of eventual correctness, $p=\mathbb E q_A$ and $I=\operatorname{Var}(q_A)$. The signed credit of a particular block is $q_A-p$. Consider two actions.

- **Split now.** Each candidate independently samples its own next block and suffix.
- **Share one more block.** Generate one block, then sample independent suffixes from it. Average over the random shared block.

**Coverage.** With two candidates the probability of seeing at least one correct answer is $1-(1-p)^2$ if we split now and $1-\mathbb E[(1-q_A)^2]$ if we wait. Subtracting gives

$$
\Delta\mathrm{Pass@2}=\mathbb E[(1-q_A)^2]-(1-p)^2=I.
$$

So $I=0.04$ means four percentage points more coverage for this comparison. A checker can measure this offline. A deployed model still has to choose an answer without the key. This sharpens [Opus §2.3](literature_review_opus_5.5.md). At a fixed prefix, the distribution of votes from independent draws depends only on the marginal answer distribution. **Moving** the fork changes which randomness the draws share. This identity compares equal candidate counts. Splitting now costs an extra block in expectation for two candidates, assuming full blocks and identical per-path limits. With three candidates and 64-token blocks, the extra cost is 128 generated tokens on average under the same assumptions. Neither comparison guarantees a gain at equal total cost.

**Returned answer.** Two-way voting with a fair tie break has the same expected accuracy as one sample. Use three candidates to see the problem. Suppose there is one canonical correct answer. Let $P_A$ denote the answer distribution after a block, $P=\mathbb E P_A$, and $C_A=\sum_y P_A(y)^2$ the probability that two suffixes agree. Define $C=\sum_y P(y)^2$ and $J=\mathbb E C_A-C$, the answer-distribution variance from Opus §2.5.

For three independent answers and a uniform tie break, the correct answer wins by appearing at least twice or winning a three-way tie. Its probability of winning is

$$
f(P)=3p^2-2p^3+p\left[(1-p)^2-\sum_{y\ne y^*}P(y)^2\right]=p+p^2-pC.
$$

Subtracting the expected vote after sharing a block gives

$$
\Delta\mathrm{Vote@3}=f(P)-\mathbb E f(P_A)
=pJ-I+\operatorname{Cov}(q_A,C_A).
$$

**A counterexample.** Each row has two equally likely blocks. A triple lists probabilities for (correct, wrong answer X, wrong answer Y).

| Case | Better block | Worse block | Vote if split now | Vote if shared | Gain from splitting |
|---|---|---|---:|---:|---:|
| A | (0.6, 0.4, 0) | (0.2, 0.4, 0.4) | 41.6% | 40.8% | +0.8 pp |
| B | (0.6, 0.2, 0.2) | (0.2, 0.6, 0.2) | 41.6% | 42.4% | −0.8 pp |

Both have $P=(0.4,0.4,0.2)$, $I=0.04$, $J=0.08$, and identical coverage curves for each action at **every** candidate count. In B, the better block spreads mistakes across two different wrong answers, making it easier for the correct one to win. The covariance is 0.016 in A and zero in B.

These are derivations and constructed examples. I checked the identities by exact enumeration, including 200 additional random finite distributions. I found no exact match for this paired experiment in the papers checked. The algebra alone is a weak novelty claim. **The research result would be a reproducible estimate of how much these terms matter on real traces and whether they change which policy you would choose.**

## 3. What the project would show about the LLM pipeline

A strong demo would let someone choose a problem, inspect the exact shared tokens, replay a fork, see the extracted answers and vote, and reconcile the result with a throughput and cost report.

| What you build | What a reviewer can verify |
|---|---|
| Versioned problem splits, prompt template, tokenizer, model revision and sampling configuration | Uninterrupted and resumed generation use identical prefix IDs, sampling settings and remaining budgets. A unit test catches inserted chat delimiters or changed token IDs. |
| Batched, resumable rollout runner with prefix caching, independent seeds and parent IDs | You understand prefill, autoregressive decoding and KV reuse. Benchmark cache on/off on the same workload and report peak memory, time and generated tokens separately. |
| Answer normalization, checker tests and a log of timeout and parsing failures | A manual audit of disagreements reveals how many gains or losses came from grading errors. Gold answers enter only after the inference policy has chosen its output. |
| Paired evaluation with a per-request cost log | A reviewer can tell whether more correct candidates appeared, whether the vote used them, and whether the policy simply spent more. |
| One command to replay the analysis from saved outputs | The central figure and uncertainty estimates can be audited without another GPU run. |

This demonstrates inference systems, experimental design and the reward side of post-training. To show learning under supervision, fit a small regularized predictor of the **signed voting gain** on development problems and compare it with a predictor of $I$ on identical features. A learned controller is evidence of model fitting. It still leaves language-model gradients, optimizer behavior and policy updates untested.

## 4. The first week

**Setup.** Use frozen [Qwen3-4B in thinking mode](https://huggingface.co/Qwen/Qwen3-4B#best-practices), temperature 0.6, top-p 0.95, top-k 20, min-p 0. Start at 8,192 generated tokens per path, including the prefix. On a separate dry run check truncation, parse failures, segmented generation versus uninterrupted sampling, and sustained throughput. If over 15% hit the cap, revise the cap before freezing the design. This threshold is a project choice.

**Sampling.** Randomly draw 48 MATH training problems from levels 3–5, stratified by level. Keep MATH-500 untouched. Draw one fresh, unfiltered trace per problem. Uniformly sample up to four distinct 64-token boundaries before the first boxed answer or end of thinking. Record shorter traces and flag earlier unboxed commitments. This defines an offline population of eligible positions. A live policy cannot know the final trace length.

At each prefix draw **two independent sets of four blocks × four suffixes**. Each set gets new blocks, including natural duplicates. Stop blocks at EOS and treat terminated paths as absorbing. Keep the original token IDs and charge the remaining budget consistently. Count a timeout or missing answer as wrong. For the analytic check use a single invalid-answer category and a unique canonical correct class. Keep the vote independent of the gold key. Report a sensitivity analysis with invalid votes abstaining and evaluate real votes directly if multiple strings pass the grader.

**Use each set three ways.**

1. Estimate $I$ with the [balanced form of Eq. 8](https://users.iems.northwestern.edu/~apley/papers/2011%2C%20Efficient%20Nested%20Simulation.pdf#page=3). For block means $\bar R_i$ and sample variances $S_i^2$ across $m$ suffixes, use the sample variance of the $K$ means minus $\sum_i S_i^2/(Km)$. Keep negative estimates. Your four-rollout product is unbiased by conditional independence, since its conditional mean is $(q_A-q_B)^2/2$. At $p=0.5$ and $I=0$ its standard deviation is 0.25. Even the corrected $4\times4$ estimate has null SD about 0.057. Treat individual labels cautiously.
2. For **split now**, average votes over all triples drawn from three distinct block IDs, one suffix per block. For **share**, average over all triples of distinct suffixes within a block, then over blocks. Score a three-way tie by its expected credit. Their difference estimates the signed effect directly. Do the analogous pair calculation for coverage. Agreement with the variance estimate checks implementation, since the two statistics use the same samples.
3. To explain voting, estimate $J$ by within-block minus cross-block answer agreement. Estimate $\mathbb E[q_A C_A]$ with three distinct suffixes from one block, scoring whether the first is correct and the other two agree. Move the first suffix to a different block to estimate $p\,\mathbb E C_A$. Their difference estimates the covariance. With all three suffixes from distinct block draws, the same statistic estimates $pC$. Subtract that from the two-block statistic to estimate $pJ$. Average over orderings to use each sample symmetrically.

**Validation.** Rank positions with set A and evaluate the chosen position on B against the within-trace mean over all positions. Swap sets and average. Compare the maximum next-token entropy over the current and next seven positions of the original trace, current entropy alone, the earliest eligible position and uniform choice. Shorten the forward window at termination. Use the same candidates throughout. Compute next-token entropy under the actual sampler and record the convention. Keep forward-window scores and best-of-trace rankings offline. Report the following paired differences with 95% bootstrap intervals resampling entire problems. Only traces with at least two eligible positions enter ranking comparisons. Show their count.

- **Replication** — Does forward entropy select higher fresh $I$ than random?
- **Primary extension** — Does selecting by estimated $I$ improve fresh $\Delta\mathrm{Vote@3}$ over uniform placement? Report fresh coverage alongside it. Examine the covariance contribution on independently selected groups.
- **Reliability** — How much does the apparent advantage shrink from A to B? If labels are too noisy, estimate group means by prespecified entropy and position bins. A noisy ranking cannot establish that sensitivity is diffuse.

Two changes to the existing pilots matter. Confirming only the extremes in [Neon §4.2](literature_review_Neon.md) leaves most positions without a validation estimate. Also, 16 independent two-block experiments need 32 fresh block draws. An $8\times8$ table has only eight. In [Opus §§5.3–5.4](literature_review_opus_5.5.md), an offline best position or a future majority can inform analysis. An online policy must pay for any future information it uses.

**Cost and decision.** At most 192 prefixes require 1,536 blocks and 6,144 suffixes. Assuming 4,000 tokens per trunk, 64 per block and 2,000 per suffix, the core study generates about **12.58M tokens**. At a hypothetical sustained 1,000–4,000 output tokens/s this is **0.87–3.49 H200 hours** before startup, dry runs, extra scoring passes or retries. These are planning assumptions. Log actual prefill, decode, retries, wall time and memory. Do not count the many overlapping triples as independent experiments.

- If high estimated $I$ has **no independently confirmed advantage in sensitivity**, stop ranking individual positions at this budget. Check whether the interval still allows useful effects.
- If fresh coverage improves and voting fails to improve, prioritize confirming that difference on new problems. Use the same three candidates for both metrics as a further check against effects of sample count. A precise negative result is useful. Wide intervals mean the question is unresolved.
- Proceed to a live policy only if a prefix-only rule chosen on development data shows positive voting benefit on separate problems with a 95% lower bound above zero, or shows plausible savings with comparable accuracy. Lock a quantitative savings target before the held-out run.

## 5. Weeks two to four, conditional on the pilot

**If the extension looks real**, use new MATH training problems to confirm it at a second block length or on a second model. Prioritize more independent problems if the first intervals are wide. Hold back MATH-500 for a single locked evaluation.

**If a live signal looks useful**, test one intervention per problem. At the first 64-token boundary where the development rule fires, split three ways immediately. The matched control uses the same trigger and shares the next block first. If the trigger never fires, return the base answer. Include a fixed-position fork, random timing, a current-entropy threshold, a single trajectory and independent root sampling with plurality voting. Set the random and fixed rules' timing distributions or thresholds on development data only. Compare with the strongest feasible baseline, especially [matched-cost restarts](https://arxiv.org/pdf/2609.03436#page=3).

Use the same total cap per problem, for example 16,384 generated tokens, with the same path cap and a fixed scheduling and tie rule. Split remaining tokens evenly among active branches, reallocate unused budget by a declared rule, and stop at the cap. Include all discarded continuations, lookahead, restarts and probes. Report actual mean tokens and latency alongside accuracy. Cap-induced changes in suffix lengths make this a different experiment from §2.

**Suggested success criterion.** Beat the delayed control and the strongest development-selected baseline on paired held-out accuracy at the same cap, with both lower confidence bounds above zero. Alternatively target at least 15% fewer actual tokens with the lower accuracy bound above −1 percentage point, prespecified. Be realistic about precision. With 500 independent problems and 20% paired disagreement, a small difference has an approximate 95% half-width of $1.96\sqrt{0.20/500}\approx3.9$ points. Showing one-point noninferiority could require far more data. Never infer equivalence from an inconclusive test.

**When to consider RL.** A gap between coverage and voting alone cannot justify GRPO. First measure how many groups containing both successes and failures a cheap rule can collect per GPU-hour relative to random resets. Check whether the higher-scoring alternatives still do better on fresh continuations. Then compare a small policy update against ordinary GRPO using equal training time and held-out reward. If post-training experience is the primary goal, budget for that comparison explicitly and trim the inference study.

My recommendation is to make the first deliverable **one plot with coverage gain, returned-answer gain and extra tokens for the same decisions**, plus a replayable example. That would show both the engineering and the independent scientific judgment, even if the proposed policy loses.

<details>
<summary>Reproduce the counterexample with standard Python</summary>

The code enumerates the possible votes directly. It prints $p$, $I$, $J$, the covariance, split accuracy, shared accuracy and the difference, then checks the identities on 200 more distributions.

~~~python
from fractions import Fraction as F
from itertools import product
from math import prod

def vote3(v):
    # Class zero is correct. A three-way tie is broken uniformly.
    out = 0
    for xs in product(range(len(v)), repeat=3):
        win = 1 if xs.count(0) >= 2 else F(1, 3) if 0 in xs and len(set(xs)) == 3 else 0
        out += win * prod(v[x] for x in xs)
    return out

def check(rows, weights):
    mean = lambda z: sum(w * x for w, x in zip(weights, z))
    P = [mean(col) for col in zip(*rows)]
    p = P[0]
    C = lambda v: sum(x*x for x in v)
    I = mean((v[0]-p)**2 for v in rows)
    J = mean(C(v) for v in rows) - C(P)
    cov = mean((v[0]-p)*C(v) for v in rows)
    now, wait = vote3(P), mean(vote3(v) for v in rows)
    assert now == p + p*p - p*C(P)
    assert now - wait == p*J - I + cov
    assert mean((1-v[0])**2 for v in rows) - (1-p)**2 == I
    return [float(x) for x in (p, I, J, cov, now, wait, now-wait)]

for pair in [((6,4,0),(2,4,4)), ((6,2,2),(2,6,2))]:
    rows = [[F(i,10) for i in v] for v in pair]
    print(check(rows, [F(1,2)]*2))

from random import Random
rng = Random(6120)

def pvec(m):
    x = [rng.randrange(1, 15) for _ in range(m)]
    return [F(t, sum(x)) for t in x]

for _ in range(200):
    n, m = rng.randrange(2, 7), rng.randrange(2, 6)
    check([pvec(m) for _ in range(n)], pvec(n))
~~~

</details>
