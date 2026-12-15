# Literature review prompt — Statistical credit assignment for efficient reasoning

Conduct a critical literature review to help me decide whether to pursue the following winter-break research project.

> Can we use a model's own samples and a programmatic final-answer checker to identify the few decisions that most affect reasoning success, cheaply enough to improve accuracy at a fixed inference budget?

Treat both the concentration of important decisions and the potential efficiency gain as open questions. Look for evidence that would make me abandon or narrow the idea. A strong replication project is a useful outcome even if the proposed method is already known.

## Project context

I am working alone for roughly four weeks. Assume intermittent access to one H200 with a limited GPU-hour quota. Start with a small open reasoning model such as Qwen3-4B or DeepSeek-R1-Distill-Qwen-7B and math problems with automatically checkable answers. I want to reduce redundant reasoning while preserving useful exploration and self-correction on hard problems.

I am especially interested in statistical estimators and sampling algorithms that avoid expert step labels, stronger teacher models, and a separately trained large critic. Compare against methods that use these resources and explain what they buy. RL training is an option if a cheap diagnostic supports it. Discuss inference frameworks, shared-prefix caching, or kernel optimization only where they materially change feasibility.

## Candidate idea to test

Fix a reasoning prefix $s$, a sampling policy $\pi$, and a remaining token budget. Let $a$ be the next short block of reasoning, initially a fixed number of tokens. Let $R$ be binary final-answer correctness under a specified rule for timeouts and unfinished answers. Define

$$
Q^\pi(s,a)=\mathbb E[R\mid s,a], \qquad
I(s)=\operatorname{Var}_{a\sim\pi(\cdot\mid s)}[Q^\pi(s,a)].
$$

Intuitively, a position is sensitive if plausible next blocks lead to very different success rates. Sample two blocks $A,B$ independently from the same prefix, allowing duplicates. From each block independently sample two completions, yielding $(R_1,R_2)$ from $A$ and $(R_3,R_4)$ from $B$. Consider

$$
\widehat I(s)=\tfrac12(R_1-R_3)(R_2-R_4).
$$

Check the derivation, assumptions, sampling variance, and prior art. Can this estimate a population average yet be too noisy to rank individual prefixes? Compare it with existing nested Monte Carlo, variance-component, and sensitivity estimators. Investigate whether rollout reuse or adaptive sampling reduces cost without introducing unacceptable bias. Do not assume the formula is novel.

Keep three quantities distinct throughout the review.

1. **Decision sensitivity.** How much does the choice of next block matter under the current policy?
2. **Signed credit.** Does a particular block improve expected success relative to the alternatives?
3. **Value of additional computation.** Would spending more tokens here, checking the work, or sampling another branch actually improve the result enough to justify the cost?

Identify evidence connecting these quantities and counterexamples where they diverge. Include the case of a crucial step that the model almost always takes correctly.

## What to investigate

- **Closest prior work.** Search across LLM reasoning, classical RL, and statistics. Cover critical tokens and steps, counterfactual resampling, process rewards, critic-free advantage estimation, and adaptive inference. Explain which parts overlap with PPO or GRPO and which can be evaluated with a frozen model.
- **Evidence for concentration.** How do studies define a decision, measure its importance, and show that a small fraction accounts for most of the effect? Check for noise-induced rankings, position and block-length effects, and final-answer leakage. Distinguish changes in answer distribution from changes in correctness.
- **Practical use.** Can cheap signals available at decision time, such as token entropy or logit margins, predict where extra compute helps? Explain how a deployed policy could act without access to the correct answer. Separate offline data collection, training costs, and online overhead.

Use [VinePPO](https://arxiv.org/abs/2410.01679), [Rewarding Progress](https://arxiv.org/abs/2410.08146), [Thought Anchors](https://arxiv.org/abs/2506.19143), and [S-GRPO](https://arxiv.org/abs/2505.07686) as starting points. Follow citations in both directions and search independently for newer results, competing methods, and negative findings.

## Deliverable

Write a decision-oriented Markdown report. State the search cutoff and scope. Link primary sources near each material claim, distinguish preprints from peer-reviewed papers, and point to the relevant equation, section, or table for close overlaps and quantitative results. Flag claims you could not verify.

1. **Verdict.** Recommend pursuing, narrowing, replicating, or dropping the project. Give separate judgments on research novelty and value as a personal project.
2. **Closest-work comparison.** For each serious competitor, compare the quantity estimated, supervision, sampling cost, models and tasks, strongest baseline, reported result, and remaining difference from this idea.
3. **Technical assessment.** Evaluate the estimator and identify the weakest link between measuring sensitivity and saving compute. State the narrowest defensible contribution, if any.
4. **One-week pilot.** Propose the cheapest frozen-model experiment that could falsify the idea. Specify the dataset, sampling design, independent validation of rankings, uncertainty estimates, and explicit go/no-go criteria. Compare against random positions, simple entropy heuristics, and a fixed-budget policy. Count all generated tokens, including discarded branches and verification. Label assumptions behind any GPU-hour estimates.
5. **Conditional next step.** If the pilot succeeds, recommend one experiment for the remaining weeks that tests actual accuracy versus total cost on held-out problems. Explain what result would justify investing in a larger RL pipeline.
