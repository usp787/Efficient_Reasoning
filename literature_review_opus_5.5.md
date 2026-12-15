# Statistical credit assignment for efficient reasoning: a decision-oriented literature review

*Written for the four-week project scoped in [literature_review_prompt.md](literature_review_prompt.md). Author: Claude Opus 5.5.*

## How to read this

**Search cutoff:** 2026-12-15.

**Scope:**
- rollout-based credit assignment and step importance in LLM reasoning;
- classical RL "critical states";
- variance components, sensitivity analysis and nested Monte Carlo;
- process rewards;
- critic-free and tree-structured RL;
- adaptive inference (early exit; entropy-, confidence- or probe-guided branching; value of computation).

Serving systems and kernels are covered only where they change feasibility.

**Method:**
- 71 PDFs are in [Reference/](Reference/). 34 were already there; 37 were added in this pass, with no duplicates.
- I read the full text of the close competitors myself.
- Two delegated search passes covered (a) credit assignment and interpretability and (b) adaptive inference. They used web search, OpenReview, and Semantic Scholar forward citations of the seed papers and of S-GRPO, DEER, EGB, Beyond 80/20 and EAGer.
- I re-checked every quantitative claim below that cites a table, figure, section or equation against the PDF text, unless it is flagged.

**Tags:**
- **[peer-reviewed: venue]**, **[workshop]** or **[preprint]**, as of the cutoff. Most venue facts come from arXiv comments, OpenReview or Semantic Scholar, as gathered by the search passes. Where I confirmed a venue from the PDF header or a proceedings page, I say so.
- *UNVERIFIED* means I could not check the claim against a primary source.
- **[derived]** is my own algebra; **[sim]** is my own simulation (Appendix A). Neither is a literature claim.

**Notation:**

| Symbol | Meaning |
|---|---|
| $V(s)=\mathbb E[R\mid s]$ | Value of prefix $s$: expected final-answer correctness |
| $Q(s,a)=\mathbb E[R\mid s,a]=V(s\oplus a)$ | Value after appending block $a$ to $s$ |
| $A(s,a)=Q(s,a)-V(s)$ | Advantage (signed credit) of block $a$ |
| $I(s)=\operatorname{Var}_{a\sim\pi}Q(s,a)=\mathbb E_a[A(s,a)^2]$ | Decision sensitivity at $s$ |

---

## 1. Verdict

**Recommendation: narrow the project to a replication and audit. Drop "new estimator" or "new method" framing.**

The project is still worth doing as a personal project, because the 2026 literature leaves a specific, cheap, falsifiable gap.

### 1.1 Research novelty: low

**The quantity is already defined, named and analysed.**
- **Karino et al. 2020** ([arXiv](https://arxiv.org/abs/2008.11332), Eq. 5) define $\operatorname{Var}_a Q(s,a)$ as "state importance".
- **The Variance of Thought** ([Li 2026](https://arxiv.org/abs/2608.22467), Def. 1) defines it as "policy variance" and calls high-variance states "critical forks". It proves the per-trajectory conservation law (Prop. 2), a sample-cost bound for discovering a good alternative (Cor. 8), and a free logit-based screen (Cor. 5).
- **ProbePO** ([Hu et al. 2026](https://arxiv.org/abs/2610.24515), Eq. 3) names it "action-fork variance" and calls it the ideal target for choosing where to probe.
- **BRIAR** ([Yang et al. 2026](https://arxiv.org/abs/2611.34746), Thm 1) proves the same conservation law, $\sum_d\mathbb E[A_d^2]=V(x)(1-V(x))$.
- **Rewarding Progress** ([Setlur et al.](https://arxiv.org/abs/2410.08146), Thm 3.1, Eq. 6) contains it as the "distinguishability" term when prover = base policy.

**The estimator is textbook.** $\tfrac12(R_1-R_3)(R_2-R_4)$ is an unbiased estimator of a between-group variance component. It is equivalently:
- a Sobol' pick-freeze index without common random numbers;
- a one-way random-effects ANOVA estimate;
- the overdispersion (intraclass correlation) of binary data.

The underlying trick is $(\mathbb E z)^2=\mathbb E[zz']$ ([Rainforth et al. 2018](https://arxiv.org/abs/1709.06181), §4.4). A symmetrized version of the same four samples dominates it (§4.2).

**"Where to branch, by probing outcomes" was published in the last month of the window.**
- [TWIN](https://arxiv.org/abs/2612.10605) pairs continuations with shared (Gumbel-coupled) noise and races checkpoints.
- [ValueBranch](https://arxiv.org/abs/2612.10107) races checkpoints by counterfactual intervention value.
- [FLCVA](https://arxiv.org/abs/2611.22778) audits stop-vs-continue value under full cost accounting.
- [Fork-Think](https://arxiv.org/abs/2606.31484) forks at low-confidence tokens and votes.
- In RL, [ProbePO](https://arxiv.org/abs/2610.24515), [Belief-shift branching](https://arxiv.org/abs/2609.11061) and BRIAR place probes or forks by value-curve proxies.

**What remains open (narrow, real):**
1. **Empirical sample cost and reliability of fork detection.** Variance of Thought, a theory paper, calls "fork detection as a variance-decomposition problem with uncharacterized sample cost" its most substantive open problem (§5). ProbePO treats action-fork variance as "a reference target rather than an online selection signal", citing the cost of extra verifier-scored continuations and the risk of post-selection bias (§3.1). I found no paper reporting test–retest reliability of position rankings with fresh samples.
2. **Verifier-free, equal-token tests.** TWIN and ValueBranch score continuations with a 14B LLM verifier at test time. I found no study that tests, at equal total tokens, without a verifier model, and against a matched-budget restart, whether acting on measured or predicted outcome sensitivity beats root-level sampling and confidence-chosen forks.
3. **Whether cheap proxies track outcome sensitivity or only answer diversity.** The evidence is mixed: entropy–$\operatorname{Var}_aQ$ Spearman ≈ 0.27 (ProbePO §5.5); entropy beaten in all 8 panels (Belief-shift Fig. 3); entropy jumps raise the distinct-answer fraction 1.36× (Entropy-Cut MH §3).

### 1.2 Value as a personal project: high, if narrowed

- A one-week frozen-model pilot fits one or two 8-hour H200 jobs (§5).
- It exercises the right skills: nested sampling with prefix caching, variance-component statistics, cross-fitting, and cost accounting.
- It is designed so that a clean negative result is still a deliverable. Several recent papers make claims that your pilot directly checks: Thought Anchors-style concentration, entropy as fork marker, early-legible fates.

### 1.3 The five findings that most constrain the idea

1. **Per-prefix rankings from your 2×2 design are noise.**
   - **[sim]** At 4 completions per prefix, split-half correlation is ≈ 0. Even 128 completions spent as replicated 2×2 pairs give ≈ 0.17. A balanced 8 blocks × 16 completions design at the same 128 gives ≈ 0.6 (§4.3).
   - Thought Anchors used 100 resamples per sentence (§8).
   - A reported re-analysis of the released Thought Anchors rollouts finds strong winner's-curse shrinkage of top-ranked importance on fresh rollouts (*UNVERIFIED*, OpenReview author response; §3.3).
   - Forking Fast attributes most low-sample "dynamics" to multinomial noise.
2. **Sensitivity is not value of computation.**
   - Fork-and-vote from $s$ is unaffected by $I(s)$: every independent branch succeeds with probability $V(s)$ **[derived]**, §2.3.
   - $I(s)$ only bounds gains from *block-level selection*, and that needs a scorer. The papers that make it work use a 14B verifier (TWIN, ValueBranch).
   - FLCVA finds that cheap signals mostly detect "the current answer is wrong", not "more compute will fix it". Entropy AUROC for a beneficial continuation is 0.51 (Qwen3-8B, Table 17).
3. **Under-policy sensitivity misses crucial steps that the model reliably takes.**
   - Thought Branches: critical planning statements "resist removal but have large effects when eliminated" (abstract).
   - $I(s)$ ranks such a step below a mundane 50/50 fork (§2.4).
4. **For RL, $Q^\pi$ changes nothing in expectation.**
   - With prover = base policy, process advantages reproduce the outcome-reward gradient (Rewarding Progress §3.2).
   - Gains come from variance reduction (VinePPO), a different prover (Rewarding Progress), or moving samples toward improvable states (Resets, Thm 1).
   - Random resets do not help: "RRPO is comparable to GRPO" (§5.2).
5. **Difficulty and budget confounds are large.**
   - A trace-blind difficulty proxy reaches AUROC 0.873 on 192K DeepSeek-R1 generations.
   - A published-style early-window probe is at chance *within problem* (0.496).
   - With a matched-budget restart control, only 1 of 178 "breakthrough" cells is genuinely prefix-limited ([It's the Problem, Not the Path](https://arxiv.org/abs/2609.03436), abstract).
   - Any concentration or predictability claim must be made within problem and against a matched-token restart.

### 1.4 Drop rules

Drop the method line if any of these fail in the pilot:
- **G1:** position rankings are not reproducible on fresh samples at about 64 completions per position.
- **G3:** no decision-time signal beats position-only *within problem*.
- **G4:** even oracle positions cannot beat root sampling at equal tokens.

If G1–G2 pass but G3 or G4 fails, finish as a measurement/replication write-up.

---

## 2. Three quantities, and the identities that connect them

### 2.1 Definitions

| Quantity | Definition | Question | Needs the answer key? |
|---|---|---|---|
| Decision sensitivity | $I(s)=\operatorname{Var}_{a\sim\pi}Q(s,a)=\mathbb E_a[A^2]$ | Does the choice of next block matter under $\pi$? | Yes; label-free analog $J$ in §2.5 |
| Signed credit | $A(s,a)=Q(s,a)-V(s)$ | Was *this* block better than the alternatives? | Yes |
| Value of computation (VOC) | Expected accuracy gain of an action at $s$, minus $\lambda\cdot$tokens. Actions: fork-and-vote, block selection, stop vs. continue, think longer / verify | Is spending tokens *here* worth it? | Acting needs a scorer; evaluating needs the key |

How the three relate:
- VinePPO estimates signed credit for the realized step: $\hat A=\hat V(s_{t+1})-\hat V(s_t)$ (Eq. 6, $K=9$).
- Sensitivity is the second moment of that credit across alternative blocks.
- VOC compares *actions*, i.e. changes of policy. Its prototype is the Russell–Wefald VOC used by [Rational Metareasoning](https://arxiv.org/abs/2410.05563) (Eq. 1).

### 2.2 Conservation law (known)

Sample a trajectory on-policy in blocks, with $R$ a deterministic function of the final text. Then $V_t=V(s_t)$ is a Doob martingale with $V_T=R$ and $V_{t+1}=Q(s_t,a_t)$. Its increments are orthogonal, so

$$
\mathbb E\Big[\sum_{t} I(s_t)\Big]=\sum_t\mathbb E[(V_{t+1}-V_t)^2]=\operatorname{Var}(R\mid s_0)=p_0(1-p_0),\qquad \sum_t A(s_t,a_t)=R-p_0 .
$$

This is Variance of Thought Prop. 2 (deterministic transitions, $\gamma=1$) and BRIAR Thm 1, Eq. 1. BRIAR also gives $\operatorname{Var}[V(v)\mid u]\le V(u)(1-V(u))$ (Eq. 2). Consequences:

- **"Few decisions matter" is a claim about quadratic variation.** It says the value path moves in a few jumps rather than as a diffuse random walk. Test it as the share of $\sum_t I(s_t)$ in the top 10% of blocks, cross-fitted.
- **The prompt caps the total.** Problems with $p_0$ near 0 or 1 contain almost no sensitivity. That is why Thought Anchors selected problems solved 25–75% of the time (§2.1) and Phi-4's PTS keeps only $0.2\le p(\text{success})\le0.8$. Your problem filter largely determines how much signal exists.
- **Additivity creates block-length effects.** Splitting a block splits its expected sensitivity, so variable-length units need per-token normalization. Thought Anchors: paragraph resampling loses resolution relative to sentences (Fig. 2).
- **Leakage and commitment.** After the answer is committed, $I=0$, and the answer-writing block absorbs the residual variance. Potential of CoT calls this a "late spike" (0–20% of traces, Table 1) and ties it to guessing. Thought Anchors drops post-convergence sentences, defined as >98% identical answers (§2.1).
- **Timeouts.** A shrinking remaining budget creates sensitivity that is really truncation risk. "It's the Problem, Not the Path" shows that budget fit masquerades as breakthroughs.
- **Free pipeline check.** The Horvitz–Thompson sum of $\widehat I$ over sampled positions should average $p_0(1-p_0)$.

### 2.3 When does sensitivity bound the value of computation? [derived]

| Online action at $s$ | What determines its gain | Role of $I(s)$ |
|---|---|---|
| **Fork $K$ independent branches and vote (or pick by oracle)** | Each branch succeeds with probability $V(s)$, and answers are i.i.d. from $P_s(y)=\mathbb E_aP(y\mid s\oplus a)$. Gain depends on $P_s$ and on the shared prefix tokens saved | **None** |
| **Block-level selection**: sample $K$ blocks, score, keep one | Oracle, $K=2$: $\mathbb E\max(Q_A,Q_B)-V=\tfrac12\mathbb E\lvert Q_A-Q_B\rvert\le\sqrt{I(s)/2}$ | **Upper bound**. If $I=0$, no scorer helps. Label-free scorers are weak or cost $\sim K\cdot n\cdot L_{\text{rem}}$ tokens |
| **Stop vs. continue** | $V(s)-\Pr(\text{correct}\mid\text{forced answer at } s)$ | None. This is what DEER, Dynasor, EAT, S-GRPO and FLCVA target |
| **Think longer / verify here** | $V^{\pi'}(s)-V^{\pi}(s)$, a policy change | None |

Fork-Think is the fork-and-vote row: it picks fork points by low confidence and then votes (COLM 2026). TWIN and ValueBranch are the block-selection row, with a 14B verifier.

**Implication.** If you want a verifier-free inference win, $I(s)$ is the right target only for block selection. For fork-and-vote, the relevant label-free quantity is answer diversity at $s$ ($J$, §2.5).

### 2.4 Counterexamples where the three quantities diverge

| Case | $I(s)$ | Credit of realized block | VOC | Source / comment |
|---|---|---|---|---|
| Crucial step almost always taken correctly ($\Pr=0.99$; $Q=0.8$ vs $0$) | **0.0063**, below a mundane 50/50 fork with $Q\in\{0.6,0.4\}$ ($I=0.010$) **[derived]** | ≈ +0.008 usually; −0.79 for the rare alternative | Oracle 2-branch gain 0.008 | [Thought Branches](https://arxiv.org/abs/2510.27484) "resilience" |
| Coin-flip between two final answers ($Q\in\{0,1\}$) | 0.25 (maximum) | ±0.5 | Oracle 0.25; ≈ 0 for confidence scorers if both look equally sure | Confident-error literature (§3.3) |
| Shift among wrong answers | 0 | 0 | 0 | High answer-distribution KL (Thought Anchors' metric) without correctness change |
| Model would stop, but extra thinking helps | ≈ 0 | ≈ 0 | > 0 | Policy change (s1-style budget forcing); FLCVA: 256 extra tokens repair 26.6% / 18.9% of wrong answers (Table 3) |
| High-entropy formatting or synonym token | ≈ 0 | ≈ 0 | ≈ 0 | Forking Paths finds forks at punctuation and spaces (abstract, l. 24 and 102); Variance of Thought: dispersion is "necessary but not sufficient" (§3.1) |
| Abandoned tangent | moderate | negative | > 0 for early redirect or stop | Potential of CoT: monotone in only 15–45% of traces (Table 1) |

### 2.5 A label-free analog [derived]

Replace $R$ by the one-hot vector of the extracted answer. The same construction then estimates
$$J(s)=\sum_y\operatorname{Var}_aP(y\mid s\oplus a)=\mathbb E_a\lVert P_{s\oplus a}-P_s\rVert_2^2$$
from answer *agreements* alone:

$$
\widehat J=\tfrac12\big(\mathbb 1[Y_1{=}Y_2]-\mathbb 1[Y_1{=}Y_4]-\mathbb 1[Y_3{=}Y_2]+\mathbb 1[Y_3{=}Y_4]\big).
$$

- $I$ is the correct-answer coordinate of $J$, so $J\ge I$.
- I checked unbiasedness by simulation: true $J=0.24$, estimate 0.241, with $I=0.16$.
- $J$ is what Forking Paths and Thought Anchors approximate (via answer-distribution change), and what Entropy-Cut MH's validation tracks (distinct-answer fraction).
- [Stepwise Informativeness](https://arxiv.org/abs/2604.06192) predicts that $J$ and $I$ decouple when problems exceed the model's ability (abstract). The pilot reports their agreement.

---

## 3. Closest-work comparison

### 3.1 Measuring sensitivity or credit (offline analysis or RL training)

| Work [status] | Quantity estimated | Supervision | Sampling cost | Models / tasks | Strongest baseline | Reported result | Remaining difference from your idea |
|---|---|---|---|---|---|---|---|
| **The Variance of Thought** ([2608.22467](https://arxiv.org/abs/2608.22467)) [preprint, theory only] | $\sigma^2_\pi(s)=\operatorname{Var}_aQ$ at token level (Def. 1); critical forks (Def. 3); conservation (Prop. 2) | Terminal reward | Analysis only: discovering advantage $c$ needs $\Omega(c^2/\sigma^2)$ draws (Cor. 8); MC advantage SNR ∝ $\sqrt P$, so cost ∝ $1/P$ (Prop. 9) | None | — | Free screen $\sigma^2\le1-\lVert\pi\rVert_2^2$ (Cor. 5); 4-step detection procedure with bias-corrected plug-in (§5) | **Same estimand.** You would add block level (where the logit screen is vacuous), the U-statistic / ANOVA estimator, and the empirical sample-cost study they list as open |
| **ProbePO** ([2610.24515](https://arxiv.org/abs/2610.24515)) [workshop: NeurIPS 2026, per PDF] | Names $\operatorname{Var}_aQ$ "action-fork variance" (Eq. 3) as ideal probe target but selects by forward-window max entropy (Eq. 4); MC $V$ at pivots with Beta shrinkage; redistributes GRPO advantage | Checker | Probe budget $B$ per group = $B/M$ pivots × $M$ continuations | DeepSeekMath-7B-SFT, R1-Distill-Qwen-1.5B, Qwen3-4B; 6 math benchmarks | GRPO, SPO-tree, TreePO, VinePPO | +1.95 Avg-6 over GRPO at matched training time; beats VinePPO on all six with 76% less time; entropy vs. estimated action-fork variance Spearman 0.271 / 0.268 (§5.5) | They declined to estimate $\operatorname{Var}_aQ$ directly; your estimator is that direct version. Their §5.5 is the closest existing proxy-validity check |
| **BRIAR** ([2611.34746](https://arxiv.org/abs/2611.34746)) [preprint] | Martingale value along a tree, conservation (Thm 1), $\operatorname{Var}[V(v)\mid u]\le V(u)(1-V(u))$; heteroscedastic tree smoothing | Checker | Tree rollouts | Qwen3-1.7/4/8B-Base, R1-Distill-7B; MATH-500, AIME, OlympiadBench, GPQA-D | DAPO, VinePPO, KTAE, SPO, TreeRPO, TreeRL | Accuracy gains with 22.7–28.7% shorter responses (abstract, Fig. 1); edge advantages vs. 256-rollout oracle: Spearman 0.85 (Table 2) | Branches by the bound $\tilde p(1-\tilde p)$, not $\operatorname{Var}_aQ$; RL only |
| **Rewarding Progress** ([2410.08146](https://arxiv.org/abs/2410.08146)) [ICLR 2025] | Advantage under prover $\mu$; policy improvement ≥ $\mathbb E\operatorname{Var}_{a\sim\pi}A^\mu$ + alignment (Thm 3.1, Eq. 6) | Checker; trained PAV | MC rollouts to train PAV; beam search samples 3 next steps per beam | Gemma-2 2B/9B/27B; MATH | ORM best-of-N; $Q$-PRM beam search | >8% more accurate, 1.5–5× more compute-efficient search; 5–6× sample efficiency in RL (abstract) | With $\mu=\pi$, $I(s)$ is their distinguishability term and gives no expected-gradient change (§3.2). Their gains need a *different* prover and a trained verifier |
| **VinePPO** ([2410.01679](https://arxiv.org/abs/2410.01679)) [ICML 2025, per PDF] | Unbiased MC $V(s_t)$ (Eq. 5); $A=\Delta\hat V$ (Eq. 6) | Checker | $K=9$ rollouts per step | DeepSeekMath-7B, RhoMath-1.1B; MATH, GSM8K | PPO, GRPO, RLOO, RestEM, DPO+ | Beats all; up to 3.0× less wall-clock to PPO's peak; PPO value nets near chance at picking the best of 5 next steps (Fig. 8b) | Credit for the realized step only. Its data give *average* $I$ after noise correction, not rankings |
| **Belief-shift branching** ([2609.11061](https://arxiv.org/abs/2609.11061)) [preprint] | Label-free "pivots of the value curve" from answer-belief shifts | Checker for RL; none for placement | Probe ≈ 1% of step compute (math). Validation: 16 MC completions × ≤128 boundaries per chain | Gemma-4-E4B/31B, OLMo-3-7B, OLMo-3.1-32B (validation); RL also with Qwen3-4B, Nemotron; AIME 25–26, GPQA-D, LiveCodeBench | Entropy, structural and LLM-judge fork placement | Ranks first in 8/8 panels against MC value curves (Fig. 3); entropy ≈ blind newline placement; OLMo-3-7B AIME26 12.3 → 15.2 | Tracks realized $\lvert\Delta V\rvert$ (credit), not $\operatorname{Var}_aQ$. **Your "conditional RL step" is largely done here** |
| **Credit Assignment with Resets** ([2605.25507](https://arxiv.org/abs/2605.25507)) [NeurIPS 2026, per OpenReview] | Suffix-group advantages from reset states; CPI with an "improvable state" oracle | Checker; model self-localizes the first error | 8 rollouts per prompt (default: 4 base + 4 suffixes) | Qwen2.5-14B-Instruct, OLMo-3-7B-Instruct; 10 benchmarks; LiveCodeBench | GRPO, SCoRe, SPO-tree | SRPO best on 7/10 and 6/10 tasks; RRPO ≈ GRPO (§5.2, Table 3); in-domain Olympiad 25.5 vs 25.0 (Qwen) | Selects resets by self-localized error; random resets do not help |
| **Tree critic-free RL**: SPO ([2505.23564](https://arxiv.org/abs/2505.23564)) [NeurIPS 2025]; TreeRL ([2506.11902](https://arxiv.org/abs/2506.11902)) [ACL 2025]; TreePO [ICML 2026]; TreeRPO [preprint] | Node values from subtree outcomes; segment advantages | Checker | Shared-prefix trees | SPO: RhoMath-1.1B, R1-Distill-1.5B; GSM8K, MATH500 | PPO, GRPO | SPO: +6–12 pp (GSM8K), +7–11 pp (MATH500) over PPO/GRPO (abstract) | $I(s)$ is a free by-product (sibling variance minus within-node noise). Fork positions come from entropy or fixed segments, not a random sample |
| **Thought Anchors** ([2506.19143](https://arxiv.org/abs/2506.19143)) [preprint; NeurIPS 2025 MI workshop; not accepted at ICLR 2026 main] / **Thought Branches** ([2510.27484](https://arxiv.org/abs/2510.27484)) [ICLR 2026, per PDF] | KL between answer distributions with vs. without a semantically different sentence (§3.2); "resilience" | None for importance; accuracy curves use the key | 100 rollouts per sentence; ≈144 sentences per trace; 40 traces (§2.1) | R1-Distill-Qwen-14B (+Llama-8B); 20 MATH problems | Forced-answer importance | Plan-generation and uncertainty-management sentences most important (Fig. 3) | Measures answer-distribution change ($\approx J$), not $I$; no split-half reliability; no compute use |
| **Forking Paths** ([2412.07961](https://arxiv.org/abs/2412.07961)) [ICLR 2025] / **Forking Fast** ([2608.19611](https://arxiv.org/abs/2608.19611)) [workshop] | Outcome distribution at every token plus change-point detection | None | $S=30$ continuations × ≤10 alternative tokens per position; ≈1M tokens per example | GPT-3.5-turbo-instruct; 7 tasks. FF: Llama-3-8B, R1-Distill-Llama-8B, ≈2B tokens | — | ≥1 change point in 27% (GSM8K), 30% (AQuA), 43% (MMLU) of examples (Table 1). FF: low-$S$ dynamics are mostly sampling noise; smoothing gives 3.3–5× effective samples | Answer distributions ($J$), not correctness |
| **Potential of CoT** ([2602.14903](https://arxiv.org/abs/2602.14903)) [preprint; Semantic Scholar lists ICLR 2026, *UNVERIFIED*] | $V(\text{prefix})$ along a trace (Eq. 3.1) | Checker | $N=128$ per prefix | Qwen2.5-1.5B/7B, Llama-3.1-8B/70B, Qwen3-0.6B/32B; AIME, MATH-500 | — | Insights 36–62%, monotone 15–45%, late spikes 0–20% (Table 1) | Path of $V$, not variance across alternatives |
| **Critical/pivotal/cliff tokens**: cDPO ([2411.19943](https://arxiv.org/abs/2411.19943)) [ICML 2025]; Phi-4 PTS ([2412.08905](https://arxiv.org/abs/2412.08905)) [tech report]; Cliff Tokens ([2606.25524](https://arxiv.org/abs/2606.25524)) [preprint] | cDPO: first token with success 0. PTS: recursive subdivision until $\lvert\Delta p\rvert<p_{gap}$ (§4.3). Cliff: success drop past a z-test threshold | Checker | 64 rollouts per token (cDPO, Cliff) | cDPO: Llama-3-8B/70B, DeepSeekMath-7B. Cliff: 7 models; GSM1K, MATH500, AIME25 | DPO variants | cDPO: critical tokens differ from human-labelled error tokens in 65% (GSM8K) / 87% (MATH) of cases. Cliff: resampling just before the first cliff beats just after | Signed $\Delta V$ on one path, used to build DPO data |
| **MC process labels**: Math-Shepherd ([2312.08935](https://arxiv.org/abs/2312.08935)) [ACL 2024]; OmegaPRM ([2406.06592](https://arxiv.org/abs/2406.06592)) [preprint]; Lessons of PRMs ([2501.07301](https://arxiv.org/abs/2501.07301)) [ACL Findings 2025] | Per-step MC success rate | Checker | $N$ completions per step; OmegaPRM uses binary search (§3.2) | Gemini Pro, Gemma2-27B (OmegaPRM) | ORM; human PRM800K | OmegaPRM: MATH500 51 → 69.4% (Gemini Pro). Lessons: ProcessBench F1 40.1 (MC labels) vs 46.5 (LLM judge) vs 56.5 (PRM800K) | Trains a PRM (a critic). MC value ≠ step correctness, but MC value *is* your target |
| **Karino et al.** ([2008.11332](https://arxiv.org/abs/2008.11332)) [ICANN 2020, per Semantic Scholar] | $\operatorname{Var}_{p(a\mid s)}Q$ with uniform $p$, learned $Q$ (Eqs. 1–5) | Environment reward | None beyond RL training | Grid world, deep-RL baselines | Standard exploration | Exploiting at the top-10% critical states speeds learning (abstract) | Same formula; uniform $p$, learned $Q$, no LLMs |

Classical precedents for "importance" scores:

| Work | Score |
|---|---|
| HIGHLIGHTS (Amir & Amir, AAMAS 2018) | $\max_aQ-\min_aQ$ |
| Huang et al. 2018 ([1810.08174](https://arxiv.org/abs/1810.08174)) | Low policy entropy, or $\max_aQ-\operatorname{mean}_aQ$ |
| EDGE (NeurIPS 2021), StateMask (NeurIPS 2023) | Learned time-step importance |

In max-entropy RL, *low* entropy marks criticality, the opposite of the LLM "high-entropy fork" convention. These details come from the search pass and I did not re-read them.

### 3.2 Inference-time allocation (value of computation)

| Work [status] | Signal or quantity | Supervision at test time | Cost accounting | Models / tasks | Strongest baseline | Reported result | Difference from your idea |
|---|---|---|---|---|---|---|---|
| **TWIN** ([2612.10605](https://arxiv.org/abs/2612.10605)) [preprint, Dec 2026] | Effect of replacing a step, from Gumbel-coupled paired continuations; empirical-Bernstein racing; short probes as control variates | **Qwen2.5-14B verifier** | 32K "7B-equivalent" tokens per problem; verifier tokens count double | Qwen2.5-7B-Instruct; MATH-500, GSM8K, Blocksworld, HumanEval | Self-consistency (SC), uniform tree search, entropy branching, independent-probe racing | Macro 80.4 at 15.8K vs. SC 77.2 at 31.5K and entropy 78.5 at 20.8K (Table 1); top-3 checkpoint recall 82.1% vs. 61.9% for entropy (Table 2) | Needs a verifier model; non-reasoning model. Implements the common-random-numbers idea in §4.2 |
| **ValueBranch** ([2612.10107](https://arxiv.org/abs/2612.10107)) [preprint, Dec 2026] | Counterfactual intervention value per checkpoint; UCB racing | Qwen2.5-14B verifier | 5.0× greedy-equivalent | Qwen2.5-7B, Llama-3.1-8B; 5 benchmarks | SC, beam, ToT, entropy-gated, Chain-in-Tree | 74.8 vs. entropy-gated 73.6 (+1.2, CI [−1.4, 3.8], p = 0.39) vs. SC 70.7 (Table 2) | As TWIN; the gain over entropy is not significant |
| **FLCVA** ([2611.22778](https://arxiv.org/abs/2611.22778)) [EACL 2027, per arXiv comment] | Signed value of 256 more tokens vs. answering now | Label-free signals or a PRM | "Full ledger": every probe, PRM call and trajectory charged | Qwen3-8B, R1-Distill-Qwen-7B (+Llama-8B); GSM8K, MATH-500 | "Current answer wrong?" shortcut; round-robin | Continuation repairs 26.6% / 18.9% of wrong answers and breaks 1.4% / 1.9% of correct ones (Table 3). Entropy AUROC for benefit 0.510 (Qwen3, Table 17). Learned controllers add ≈ 0 over the shortcut (Table 5). Hindsight DP +7.08 / +11.55% | Stop-vs-continue VOC, not branching. **The negative result to beat** |
| **Fork-Think** ([2606.31484](https://arxiv.org/abs/2606.31484)) [COLM 2026, per PDF] | Fork at low-confidence tokens of a seed path, then vote | None | Seed path counted | Qwen3-8B, Phi-4-reasoning, R1 variants; AIME24/25, GPQA-D | Parallel thinking | Up to 30% fewer tokens and 57% less runtime at comparable or better accuracy (abstract) | **The fork-and-vote policy** (§2.3) with a confidence trigger |
| **Entropy-guided branching**: EGB ([2503.21961](https://arxiv.org/abs/2503.21961)) [EACL 2026]; EAGer ([2510.11170](https://arxiv.org/abs/2510.11170)) [ICML 2026]; Entropy-Cut MH ([2605.30327](https://arxiv.org/abs/2605.30327)) [NeurIPS 2026, per arXiv comment] | Entropy thresholds or jumps | EGB: Qwen2.5-Math-PRM-7B. EAGer: has a label-free variant. ECMH: none | EAGer counts all branch tokens | Qwen3-1.7/4/8B (EGB, EAGer); Qwen2.5-Math-7B, Qwen3-8B-Base (ECMH) | Beam search; full parallel; uniform cuts | EAGer: +12% pass@k with 64% fewer tokens vs. full parallel (abstract). ECMH: cuts at top-decile entropy jumps give a 1.36× higher distinct-answer fraction (0.63 vs 0.47, §3) | Entropy tracks answer diversity ($J$). Random-position controls are rare (ECMH has one) |
| **Early exit**: DEER ([2504.15895](https://arxiv.org/abs/2504.15895)) [ICLR 2026]; Dynasor ([2412.20993](https://arxiv.org/abs/2412.20993)) [NeurIPS 2025]; EAT ([2509.26522](https://arxiv.org/abs/2509.26522)) [TMLR]; DeepConf ([2508.15260](https://arxiv.org/abs/2508.15260)) [ICLR 2026]; S-GRPO ([2505.07686](https://arxiv.org/abs/2505.07686)) [NeurIPS 2025] | Trial-answer confidence; certainty; entropy after `</think>`; trace confidence; exit-position rewards (RL) | None (S-GRPO uses the checker in training) | Varies; DEER trial-answer overhead reported separately | Many; S-GRPO: R1-Distill-7B/14B, Qwen3-8B/14B | Vanilla; length penalties | DEER: −19.1% to −80.1% length, +0.3 to +5.0 accuracy. Dynasor: up to 50% compute saved. EAT: −12% to −22% tokens. DeepConf: up to −84.7% tokens. S-GRPO: −35.4% to −61.1% tokens, +0.72 to +6.08 accuracy (Table 1) | They act on *stop value*. These are the efficiency baselines |
| **VOC predictors**: Learning How Hard to Think ([2410.04707](https://arxiv.org/abs/2410.04707)) [ICLR 2025]; ZIP-RC ([2512.01457](https://arxiv.org/abs/2512.01457)) [preprint]; Now-Not-Next ([2612.09641](https://arxiv.org/abs/2612.09641)) [preprint] | Learned marginal reward of more compute, per query or per prefix | Trained probe or head | ZIP-RC: compute + latency cost | Mathstral-7B etc.; Qwen3-1.7B (ZIP-RC) | best-of-k; majority vote | Up to 50% less compute, or up to +10% at fixed budget (LHHT abstract). ZIP-RC AIME24 65.8 vs. majority vote 53.1 at cost 1.43 vs 1.40 (Table 2). Current-correctness supervision beats future-gain supervision | A small trained predictor; per query rather than per position (except ZIP-RC) |
| **Snell et al.** ([2408.03314](https://arxiv.org/abs/2408.03314)) [ICLR 2025] | Compute-optimal strategy per difficulty bin | PRM, revision model | Bins from 2,048 samples per problem (§3) | PaLM-2-S; MATH | Best-of-N | About 4× less test-time compute than best-of-N (§1); benefit shrinks with *predicted* difficulty (§5) | Per-prompt allocation |

### 3.3 Negative and critical findings

| Finding | Source | Status | Implication for you |
|---|---|---|---|
| Breakthroughs are mostly budget artifacts: 1/178 cells prefix-limited; continuing beats restarting in 9/9 matched cases ("compute compression"); early-window probes at chance within problem (0.496) while a difficulty proxy gets 0.873 | [2609.03436](https://arxiv.org/abs/2609.03436), abstract | preprint | Evaluate predictors within problem; include a matched-token restart |
| Cheap signals detect current errors, not repairability; entropy AUROC 0.51 | FLCVA Tables 5, 17 | EACL 2027 (arXiv comment) | G3 must target *benefit*, not error |
| Current-correctness supervision beats future-gain supervision at matched latency | [2612.09641](https://arxiv.org/abs/2612.09641) Tables 4–5 | preprint | Predicting VOC is harder than predicting error |
| Entropy is a weak proxy for $\operatorname{Var}_aQ$: Spearman ≈ 0.27 | ProbePO §5.5 | workshop | Baseline expectation for G3 |
| Entropy ≈ newline placement for locating value pivots; entropy forking hurt on Nemotron | Belief-shift Fig. 3, §6 | preprint | Include belief-shift (answer probe) as a cheap predictor |
| Fewer than 10% of high-entropy tokens are planning tokens; entropy-based step pruning is no better than random | HICRA ([2509.03646](https://arxiv.org/abs/2509.03646)) Fig. 10; [2607.28707](https://arxiv.org/abs/2607.28707) | per search pass; *UNVERIFIED* by me | Same |
| Gains over entropy gating are small once localisation improves: +1.2 (n.s.) and +1.9 | ValueBranch Table 2; TWIN Table 1 | preprints | Expect small deltas; power the test |
| Low-sample forking dynamics are mostly multinomial noise | Forking Fast §3.3 | workshop | Smooth across neighbouring positions; use $n\ge8$ |
| Winner's curse: top Thought Anchors importances shrink from 44.6 to 7.1 pp at 10 rollouts/sentence, and 27.0 → 16.1 at 50, when re-measured on fresh rollouts | ICLR 2027 submission, OpenReview author response (forum xfkwEmPh1z) | *UNVERIFIED* (not readable to me) | Always re-estimate top-k on fresh samples (G1) |
| Re-feeding a prefix vs. resuming the decoder state changes credit at low-margin tokens by 14–28 pp; critical-token sets overlap only at Jaccard 0.34–0.90; vLLM batch-invariant kernels remove it | [2606.15621](https://arxiv.org/abs/2606.15621) abstract | preprint | Use batch-invariant mode, or report the replica noise floor |
| LLM judges of step importance sit far below the split-half noise ceiling of MC advantages | [2609.04194](https://arxiv.org/abs/2609.04194) | COLM 2026 (search pass) | Supports rollout estimates over judges |
| MC labels are a poor proxy for step *correctness* | Lessons of PRMs (ProcessBench) | ACL Findings 2025 | Irrelevant to your target ($V$), but do not call high-$I$ blocks "errors" |
| More thinking can hurt; early-stopping methods do not consistently dominate; randomized exits cause reversals beyond the noise baseline | [2604.10739](https://arxiv.org/abs/2604.10739) [ACL Findings 2026]; [2611.00166](https://arxiv.org/abs/2611.00166) [preprint, ACM TIST format] | — | Include early exit and a hindsight oracle as references |
| Thought Anchors does not report reliability of per-sentence resampling importance; counterfactual importance is high-variance when fewer than 10 resamples differ semantically | Thought Anchors §8, App. I | — | Your G1 fills this gap |

---

## 4. Technical assessment

### 4.1 Derivation and assumptions

Let $A,B\stackrel{iid}{\sim}\pi(\cdot\mid s)$, with two conditionally independent completions from each. Then $(R_1-R_3)\perp(R_2-R_4)\mid A,B$, each with mean $Q_A-Q_B$, so $\mathbb E[\tfrac12(R_1-R_3)(R_2-R_4)]=\tfrac12\mathbb E(Q_A-Q_B)^2=I(s)$. The derivation is correct, and duplicates are allowed. Assumptions that matter:

1. **Same $\pi$ for blocks and completions**, including temperature, top-p and the remaining-budget rule, all matching deployment. A different completion policy is a "prover" and gives a different quantity (Rewarding Progress).
2. **$R$ is deterministic given the text.** Fix the timeout rule before measuring: $R=0$, with forced-answer sensitivity as a secondary analysis.
3. **Conditional independence and exact replay.** Each request needs its own RNG stream. Re-feeding vs. resuming and batch effects add a noise floor ([2606.15621](https://arxiv.org/abs/2606.15621)). Use batch-invariant kernels if available, or report replica disagreement.
4. **Positions chosen independently of the outcomes used to estimate them.** Otherwise you get the winner's curse (§4.4).
5. **On-policy prefixes.** Required for the conservation law and for population claims. Conditioning on correct or incorrect traces shifts the value path (Potential of CoT, Prop. 1).

### 4.2 What it is, in statistics language

- **One-way random effects.** Blocks are groups; completions are replicates. $I/[V(1-V)]$ is the intraclass correlation (ICC) of binary data ([Ridout, Demétrio & Firth 1999](https://doi.org/10.1111/j.0006-341x.1999.00137.x), *Biometrics* 55:137–148 [peer-reviewed]). For $k$ blocks × $n$ completions the unbiased estimator is
  $$\widehat I_{k,n}=S^2_{\hat p}-\frac1k\sum_j\frac{\hat p_j(1-\hat p_j)}{n-1}.$$
  At $k=n=2$ this equals your estimator averaged over both pairings, $\tfrac12(R_1R_2+R_3R_4)-\tfrac14(R_1+R_2)(R_3+R_4)$. That is a Rao–Blackwellization, with 25% lower null variance at $V=0.5$ **[derived; exact enumeration]**. Variance of Thought §5 uses a related bias-corrected plug-in, $\sum_i\pi(a_i)(\hat\mu_i-\bar\mu)^2-\sum_i\pi(a_i)\hat\sigma_i^2/N_i$, at token level.
- **Sobol' pick-freeze.** Owen's "Correlation 2" estimator ([Owen](https://arxiv.org/abs/1204.4763), Eq. 6, Table 1) is your estimator plus *common random numbers*: the two arms share the continuation noise. That is why it wins for small indices (Tables 2–3). Without shared noise, each $R_1-R_3$ has variance ≈ $2V(1-V)$ even when $I=0$, which is the root of the noise problem. TWIN implements exactly this coupling for LMs with Gumbel-max noise, following [Ravfogel et al.](https://arxiv.org/abs/2411.07180) [ICLR 2025, per proceedings page]. TWIN proves the coupled differences are unbiased and lower-variance when paired outcomes correlate positively. In its ablation (Table 3), coupling alone adds +0.4 accuracy and saves 0.3K tokens. It "saves tokens only with variance-adaptive bounds" (abstract).
- **Nested Monte Carlo.** $I$ is degree-2 in an inner expectation, so it has an unbiased non-nested estimator with $O(1/N)$ error (Rainforth §4.4, Eqs. 16–17). Oracle-selection value $\mathbb E\max_kQ$ and EVPI-style VOC are genuinely nested and biased at finite inner samples (Thm 1 there: MSE $O(1/N+1/M)$ for Lipschitz $f$).
- **Tree-GRPO variance.** [2509.24494](https://arxiv.org/abs/2509.24494) [ICML 2026, per search pass] shows by the delta method that increasing thoughts $K$ alone leaves a positive variance floor, while continuations per thought $M$ drive it to zero at rate $1/M$ (abstract). That is the same design lesson as §4.3.

### 4.3 Sampling variance: a population average is easy, ranking individual prefixes is hard

**Exact null [derived].** With $I=0$ and $V=0.5$, one replicate of $\tfrac12(R_1-R_3)(R_2-R_4)$ has SD $V(1-V)=0.25$; the symmetrized version has 0.217. To detect $I=0.01$ (success moves about ±10 points) at one prefix at 2σ, you need about 2,500 replicates. By contrast, a population mean over 1,000 prefixes × 1 replicate has SE ≈ 0.008.

**Designs [derived; normal approximation, which matches the exact 2×2 value].**

$$\operatorname{Var}(\widehat I_{k,n})\approx\frac{2(I+\sigma_w^2/n)^2}{k-1}+\frac{2\sigma_w^4}{n^2k(n-1)},\qquad\sigma_w^2=\mathbb E\,Q(1-Q).$$

Choose $n\gtrsim1/\text{ICC}$ completions per block, and enough blocks $k$ for degrees of freedom. SD of $\widehat I$ at $V=0.5$:

| Completions per prefix | Design | SD at $I=0$ | SD at $I=0.01$ | SD at $I=0.05$ |
|---|---|---|---|---|
| 64 | 16 replicated 2×2 pairs (yours) | 0.063 | 0.063 | 0.063 |
| 64 | ANOVA 8 blocks × 8 completions | 0.018 | 0.022 | 0.040 |
| 64 | ANOVA 4 × 16 | 0.013 | 0.021 | 0.051 |
| 128 | 32 replicated pairs | 0.044 | 0.044 | 0.044 |
| 128 | ANOVA 8 × 16 | 0.009 | 0.014 | 0.033 |
| 256 | ANOVA 16 × 16 | 0.006 | 0.009 | 0.023 |

**Ranking reliability [sim]** (Appendix A; synthetic population in which 10% of positions hold 75% of total sensitivity):

| Completions per prefix | Design | Split-half Pearson | Precision of top 10% (base rate 0.10) |
|---|---|---|---|
| 4 | your 2×2 | 0.00 | 0.17 |
| 64 | replicated 2×2 | 0.09 | 0.34 |
| 64 | ANOVA 8×8 | 0.46 | 0.65 |
| 128 | replicated 2×2 | 0.17 | 0.45 |
| 128 | ANOVA 8×16 | 0.62 | 0.80 |

**Answer to the prompt's question:** yes. The estimator can estimate population averages (by position decile, sentence type or problem) yet be far too noisy to rank individual prefixes at 4–16 completions. Ranking needs about 64–128 completions per position in a k×n design.

This agrees with:
- Thought Anchors: 100 resamples per sentence, with a worst-case 95% CI of about ±10% on accuracy (§8);
- Potential of CoT: $N=128$;
- the Variance of Thought cost bounds (Cor. 8, Prop. 9).

Real forks may be sharper than my synthetic ones; the pilot measures this directly.

### 4.4 Rollout reuse and adaptive sampling: what saves cost and what biases

| Technique | Saves | Bias risk | Verdict |
|---|---|---|---|
| Symmetrize, or pool all pairs (ANOVA / U-statistic) | ≥25% variance | None | Always |
| Reuse completions along one trajectory (completions from $s_t$ that took the realized block also estimate $V(s_{t+1})$) | Moderate | Correlated errors across positions | Valid for $V$ along the realized path; bootstrap by problem |
| VinePPO-style single-branch: $\mathbb E[(\hat V_{t+1}-\hat V_t)^2]$ minus binomial corrections $\hat p(1-\hat p)/(K-1)$ | Reuses credit computations | Unbiased for *average* $I$; one block per state cannot rank | Population curves only |
| Tree-RL by-product (sibling-subtree variance) | Free during RL | Fork points chosen by entropy or segments, not random | Diagnostic only |
| Two-stage adaptive allocation (screen cheaply, then add samples to the top candidates; racing, successive halving) | Large, since most positions are flat | Winner's curse; stopping rules bias naive means | Estimate from **fresh** second-stage samples only (sample splitting). TWIN and ValueBranch race with confidence bounds |
| Smoothing across neighbouring positions (change-point / kernel pooling) | 3.3–5× effective samples (Forking Fast) | Blurs sharp forks if over-smoothed | Use for screening, not final estimates |
| Binary search for the first value drop (OmegaPRM §3.2; cDPO; PTS) | $O(\log T)$ evaluations | Assumes monotone $V$, which holds in only 15–45% of traces (Potential of CoT). "0 of 64" is consistent with $p\le4.7\%$ | For first errors in failed traces only |
| Common random numbers via Gumbel coupling (TWIN) | Lower variance when paired outcomes correlate | None if exact | Optional stretch goal; TWIN reports modest gains |
| Importance-weighting old rollouts to a new policy | Skips resampling | Very high variance for long sequences | Avoid |
| Prefix caching (vLLM APC, SGLang RadixAttention; `n>1` sampling) | Avoids re-prefilling the shared prefix $k\cdot n$ times | None | Use; decode-dominated workloads limit the saving (*assumption*) |

### 4.5 Position, block length, leakage, and answer distribution vs. correctness

- **Position.**
  - Report $I$ against tokens remaining as well as against relative position.
  - Use a position-only model as the null for any predictor.
  - Thought Anchors notes position confounds in its attention analyses (§8, App. C.4).
- **Block length.** Fixed-token blocks for the primary analysis; per-token normalization for any sentence-level view.
- **Leakage.** Analyse separately the blocks after the first explicit candidate answer or after `</think>`. Report the share of $\sum I$ that falls in them.
- **Answer distribution vs. correctness.** Report $I$ and $J$ together. Thought Anchors, Forking Paths and the entropy-jump validation in Entropy-Cut MH all measure $J$-like quantities.
- **Difficulty confound.** Every predictor metric must be within problem: problem fixed effects, or per-problem AUROC averaged ([2609.03436](https://arxiv.org/abs/2609.03436)).

### 4.6 The weakest link between measuring sensitivity and saving compute

**The weakest link is going from "branches here differ in success" to "without the answer key, I can choose here more cheaply than I can sample more complete solutions".** The evidence:

1. **Fork-and-vote does not use $I(s)$** (§2.3). Its competitor is root-level sampling, which maximizes diversity. Fork-Think shows a confidence trigger already saves up to 30% of tokens.
2. **Block selection uses $I(s)$ but needs a scorer.**
   - TWIN and ValueBranch use a 14B verifier and still beat entropy gating by only +1.9 and +1.2 (n.s.).
   - Without a verifier, the scorer is either lookahead rollouts, costing on the order of completions, or self-confidence, which is weak on confident errors (FLCVA; DeepLook loses its advantage on GPQA, per search pass).
3. **Predicting where compute helps is harder than predicting errors.**
   - FLCVA: learned controllers add ≈ 0 over the correctness shortcut.
   - Now-Not-Next: future-gain supervision loses to current-correctness supervision.
   - Problem-not-Path: within-problem predictability vanishes.
4. **In RL, the value of $I$ is training efficiency, not inference efficiency.**
   - **[derived]** $I(s)=\text{ICC}(s)\cdot V(s)(1-V(s))$. The factor $V(1-V)$ measures non-degenerate suffix groups; the ICC measures how much of their reward variance is attributable to the immediate block.
   - That makes $I$ a principled reset or fork score, but ProbePO, Belief-shift and BRIAR already fill that niche with cheaper proxies.

### 4.7 Narrowest defensible contribution

> A pre-registered, cost-accounted **audit** of block-level outcome sensitivity in a small open reasoning model, addressing four questions:
> 1. **Measurable?** Test–retest reliability and fresh-sample confirmation at a stated budget. This is the empirical sample-cost question that Variance of Thought §5 leaves open.
> 2. **Concentrated?** Cross-fitted share of the conserved total, within problem, controlling for position, leakage and budget.
> 3. **Predictable?** Can decision-time signals predict it: entropy, margin, the Gini screen, discourse markers, answer-probe belief shift, label-free $J$? Within problem, against position-only.
> 4. **Exploitable?** Without a verifier, at equal total tokens, does it beat root sampling, Fork-Think-style confidence forks, and early exit?

Supporting pieces:
- the symmetrized k×n estimator and its design rule;
- the conservation check;
- the $I$-vs-$J$ comparison.

This is a replication and measurement contribution, not a method. It is workshop- or blog-level, and it is useful whether or not the answers are positive.

---

## 5. One-week pilot (frozen model)

### 5.1 Setup

| Item | Choice | Why |
|---|---|---|
| Model | **Qwen3-4B, thinking mode**: T = 0.6, top-p 0.95, top-k 20 (model-card defaults). Alternative: R1-Distill-Qwen-7B (T = 0.6, top-p 0.95) | Cheapest real reasoning model; also used by ProbePO and EAGer, which helps comparability |
| Token cap and $R$ | 8,192 generated tokens. $R=0$ if there is no parsable `\boxed{}`. Secondary rule: forced answer at the cap | Bounds cost. If screening truncation exceeds 15%, raise to 12k or switch models |
| Determinism | vLLM with prefix caching, per-request seeds, and batch-invariant kernels if your version supports them. Otherwise run 200 replica pairs to measure the noise floor | [2606.15621](https://arxiv.org/abs/2606.15621) |
| Data | MATH **train**, levels 3–5; checker `math-verify` or equivalent | Keeps MATH-500, AIME 24/25/26 and AMC23 clean for weeks 2–4 |
| Screening | 400 problems × 8 samples; keep 2–6 of 8 correct; select **48 problems**, stratified by level | The total-sensitivity cap ($p_0(1-p_0)$) makes mid-difficulty problems the informative ones |
| Base trace | One **random** screening trace per problem, not conditioned on correctness | On-policy prefixes (§4.1, item 5) |
| Positions | Root plus **15 positions drawn uniformly** from 64-token boundaries (snapped to the next sentence end) before the first committed answer, plus 3 post-commit positions as a leakage control | An unbiased population of positions; heuristics are judged by predictive validity |
| Per-position sampling | **8 blocks × 8 completions = 64**, as two independent 4×8 halves. Plus a stop probe: S-GRPO's exit prompt (§2.1.2), 8 short answers of ≤64 tokens each | Split-half reliability; stop value |
| Decision-time features | Next-token entropy at $s$; mean and max entropy over the previous 64 tokens; top-1 minus top-2 margin; the Gini screen $1-\lVert\pi\rVert_2^2$; discourse markers ("Wait", "Alternatively", "Let me check"); tokens so far; stop-probe answer agreement and belief shift between consecutive positions (as in Belief-shift) | All available online; stop-probe features cost ≤512 tokens |

### 5.2 Estimates and uncertainty

- **Per position:**
  - $\widehat I_{8,8}$ (symmetrized ANOVA) and $\widehat J_{8,8}$ (answer agreements);
  - realized-block credit $\hat A$;
  - stop gap $\hat V(s)-\widehat{\Pr}(\text{correct}\mid\text{stop})$.
- **Uncertainty:** cluster bootstrap over problems, 90% CIs.
- **Pipeline check:** Horvitz–Thompson $\sum\widehat I$ per trace against $\hat p_0(1-\hat p_0)$.

### 5.3 Independent validation of rankings

1. **Split-half reliability.** Spearman correlation between half-1 and half-2 $\widehat I$, both pooled and *within problem*, with the Spearman–Brown correction to 64.
2. **Fresh-sample confirmation.** Per trace, take the top 2 positions by full-sample $\widehat I$ plus 2 random others. Draw **64 new completions** at each and estimate from those only. This measures winner's-curse shrinkage directly.
3. **Held-out problems for predictors.** Fit on 24 problems, test on the other 24, swap and average. Report within-problem AUROC, i.e. the average over problems of AUROC across that problem's positions.

### 5.4 Baselines and offline policy simulation

**Position rules:** random; fixed 25/50/75%; top entropy; top Gini screen; top discourse marker; top belief shift; position-only model; and the oracle ($\widehat I$ from the other half).

**Policies.** Simulate each policy by resampling the logged completions and count every token: shared prefix once, all branches and probes, discarded ones included.
1. **Root self-consistency (fixed-budget baseline):** $K$ complete samples with majority vote. This is also the matched-token restart control.
2. **Fork-and-vote** at the chosen position, Fork-Think style.
3. **Block selection** at the chosen position: oracle upper bound vs. label-free score (block mean log-probability, or stop-probe agreement).
4. **Early stop** at the first position where the stop probe agrees with the continuation majority (EAT/DEER-like).

Plot accuracy vs. total generated tokens. Use a paired bootstrap over problems. The policies are restricted to the sampled positions; that restriction is equal across rules.

### 5.5 Go / no-go criteria (pre-register)

| Gate | Pass if | Otherwise |
|---|---|---|
| **G1 Measurable** | Spearman–Brown split-half reliability ≥ 0.5 (90% CI lower bound > 0.3) within problem, **and** fresh-sample $I$ at selected positions ≥ 2× that at random positions | Stop per-prefix ranking; report population curves only |
| **G2 Concentrated** | Cross-fitted share of pre-commit $\sum I$ in the top 10% of positions ≥ 35% (CI lower bound > 20%), and position-only recovers less than half of that | Report "not concentrated for this model and data" |
| **G3 Predictable** | Some decision-time feature or ≤8-feature logistic model reaches held-out, *within-problem* AUROC ≥ 0.70 for top-decile $I$, beating position-only by ≥ 0.05 (CI excludes 0) | The online pitch fails; write up the audit |
| **G4 Exploitable (upper bound)** | At equal total tokens, a predicted-position policy beats root SC by ≥ 2 points (CI lower bound > 0) or matches it with ≥ 20% fewer tokens, **and** beats confidence-chosen forks; the oracle-position version leaves headroom | If oracle positions cannot beat root SC at equal tokens, sensitivity-guided inference is dead for this setting |

Report regardless of the gates: $I$–$J$ Spearman correlation; share of $\sum I$ post-commit; replica noise floor.

### 5.6 Cost (assumptions labeled)

| Stage | Completions | Generated tokens (assuming mean 2.5k from positions, 4.5k from root) |
|---|---|---|
| Screening | 3,200 | ≈ 14M |
| Stage 1 (48 × 16 × 64) | 49,152 | ≈ 125M |
| Stop probes (48 × 19 × 8, ≤64 tokens each) | 7,296 | ≤ 0.5M |
| Stage 2, fresh (48 × 4 × 64) | 12,288 | ≈ 31M |
| **Total** | | **≈ 170M** |

**Assumption (*UNVERIFIED* for this setup):** vLLM sustains 4–8k generated tokens/s for Qwen3-4B on one H200 at 256–512 concurrent sequences. That gives **≈ 6–12 GPU-hours**, one or two 8-hour jobs with sharded, resumable sampling.
- Benchmark throughput for 10 minutes on day 1 and rescale; halve the number of problems if needed.
- R1-Distill-7B costs about 1.5–2× more (*assumption*).
- Analysis is CPU-only.

### 5.7 Day plan

| Day | Work |
|---|---|
| 1 | Harness (vLLM, checker, budget rule, determinism check); throughput benchmark; screening |
| 2–3 | Stage-1 sampling (one job); feature extraction |
| 4 | Stage-2 fresh samples; reliability and concentration analysis |
| 5 | Predictors (G3); offline policy simulation (G4); go/no-go memo |

---

## 6. Conditional next step (weeks 2–4)

**Run only if G1–G3 pass.**

**Experiment: verifier-free, sensitivity-gated step selection vs. equal-token baselines on held-out problems.**

**Policy:**
1. Generate normally.
2. At each 64-token boundary, compute the G3 predictor $\hat g(s)$.
3. If $\hat g(s)>\tau$ and fewer than $m$ interventions have been used, either fork-and-vote or do block selection, whichever won G4. Block selection: sample 4 candidate blocks, score them label-free, keep the best.
4. Optionally add the early-stop rule.
5. Tune $\tau$ and $m$ on the MATH-train dev pool only.

**Test sets:** MATH-500; AIME 2024+2025 (+2026 if available); AMC23. Use ≥4 seeds on the small sets.

**Baselines at matched total tokens:**
1. single sample;
2. self-consistency;
3. DeepConf-style confidence-filtered voting;
4. Fork-Think (confidence-chosen forks);
5. the same policy with **random** gating;
6. entropy gating;
7. early exit alone (DEER/EAT-style);
8. the FLCVA "current answer wrong?" shortcut as a stop/continue controller.

**Primary comparisons (pre-registered):** gated vs. random-gated, and gated vs. self-consistency, at the token budget where self-consistency reaches 95% of its plateau. Paired bootstrap over problems.

**What justifies an RL pipeline.** Both of the following:
1. On held-out problems, gated selection beats random gating by ≥ 2 points at equal tokens.
2. The pilot data show that suffix groups at predicted-high-$I$ positions yield ≥ 2× more explained reward variance per generated token than random resets (RRPO) and root GRPO groups, **and** more than ProbePO's entropy pivots or belief-shift forks. Explained reward variance per token is $\widehat I$ divided by suffix length.

If both hold, run a small ProbePO- or SRPO-style experiment with $\hat g(s)$ placing pivots: Qwen3-1.7B/4B, checkpointed 8-hour jobs. Otherwise stay with inference, or stop.

Expect modest RL gains:
- Resets: in-domain math +0.5 (Table 3).
- ProbePO: +1.95 Avg-6 over GRPO.
- Belief-shift: +2.6 aggregate on OLMo-3-7B.

---

## 7. Claims I could not verify

1. **Venues reported by the search passes from OpenReview, Semantic Scholar or arXiv comments, which I did not open myself.** The rest of the statuses come from PDF headers or proceedings pages.
   - Rewarding Progress (ICLR 2025); S-GRPO, Dynasor, SPO, KTAE (NeurIPS 2025); cDPO, Overthinking (ICML 2025).
   - DEER, DeepConf (ICLR 2026); EGB (EACL 2026); TreeRL (ACL 2025); Math-Shepherd (ACL 2024).
   - Lessons of PRMs (ACL Findings 2025); When More Thinking Hurts (ACL Findings 2026); EAT, PRIME (TMLR).
   - Thought Anchors (workshop; not accepted to ICLR 2026 main); Resets (NeurIPS 2026); EAGer, EDEN, TreePO, 2509.24494 (ICML 2026).
   - Entropy-Cut MH (NeurIPS 2026); FLCVA (EACL 2027); Karino (ICANN 2020); Legibility ≠ Interpretability (COLM 2026); Forking Fast (workshop).
   - Potential of CoT (listed as ICLR 2026 by Semantic Scholar, but the PDF is a Feb 2026 Apple preprint).
2. Owen's paper as journal version ACM TOMACS 23(2), 2013. This is from memory; the arXiv version was used.
3. The Thought Anchors winner's-curse re-analysis (OpenReview author response, forum xfkwEmPh1z; title not visible).
4. HICRA's "<10% of high-entropy tokens are planning tokens" and [2607.28707](https://arxiv.org/abs/2607.28707) "entropy-based pruning no better than random". Not read by me.
5. DeepLook's loss of advantage on GPQA, and the EMNLP 2026 workshop status. Search pass only.
6. HIGHLIGHTS, Huang et al. 2018, EDGE, StateMask details. Search pass only.
7. The two December 2026 preprints, TWIN and ValueBranch, are very recent, unreviewed and structurally similar: same model pair, "racing", "7B-equivalent tokens". Their numbers are as reported, not reproduced.
8. Throughput, truncation rate and token-length assumptions in §5.6.
9. Martingale Foresight Sampling ([2601.15482](https://arxiv.org/abs/2601.15482)) at EACL 2026, inferred only from its code URL. Its "martingale" quantity is foresight likelihood, not correctness, so it is not a close competitor.

---

## Appendix A. Simulation details

Pure-Python simulation (kept in the session scratchpad, not in the repo).

- **Population:** 2,000 prefixes with $V\sim U(0.15,0.85)$.
  - 10% are forks, with ICC $\rho\sim U(0.1,0.4)$; the rest are flat with $\rho=0.01$.
  - $Q\sim\text{Beta}$ with mean $V$ and $\alpha+\beta=1/\rho-1$, so $I=\rho V(1-V)$.
  - Realized: mean $I$ 0.0074, median 0.0023; forks hold 75% of total $I$.
- **Estimators:** replicated 2×2 pairs (yours), symmetrized 2×2, ANOVA k×n.
- **Metrics:** two independent estimates per prefix give split-half Pearson/Spearman, correlation with truth, and top-10% precision.
- **Exact checks:**
  - null SD of one 2×2 replicate = $V(1-V)$;
  - symmetrized = 0.2165 at $V=0.5$ (variance ratio 0.75);
  - the normal-approximation ANOVA formula reproduces the exact 2×2 value.
- **Label-free check:** $\widehat J$ is unbiased (true 0.24, estimate 0.241, 200k replicates).

## Appendix B. Sources and status

**Seed papers**
- VinePPO [2410.01679](https://arxiv.org/abs/2410.01679) — ICML 2025 (PDF header)
- Rewarding Progress [2410.08146](https://arxiv.org/abs/2410.08146) — ICLR 2025 (search pass)
- Thought Anchors [2506.19143](https://arxiv.org/abs/2506.19143) — preprint; NeurIPS 2025 MI workshop (search pass)
- S-GRPO [2505.07686](https://arxiv.org/abs/2505.07686) — NeurIPS 2025 (search pass)

**Same estimand or conservation law**
- Variance of Thought [2608.22467](https://arxiv.org/abs/2608.22467) — preprint
- ProbePO [2610.24515](https://arxiv.org/abs/2610.24515) — NeurIPS 2026 workshop (PDF)
- BRIAR [2611.34746](https://arxiv.org/abs/2611.34746) — preprint
- Karino et al. [2008.11332](https://arxiv.org/abs/2008.11332) — ICANN 2020 (Semantic Scholar)

**Where-to-branch / VOC**
- TWIN [2612.10605](https://arxiv.org/abs/2612.10605) — preprint
- ValueBranch [2612.10107](https://arxiv.org/abs/2612.10107) — preprint
- FLCVA [2611.22778](https://arxiv.org/abs/2611.22778) — EACL 2027 (arXiv comment)
- Fork-Think [2606.31484](https://arxiv.org/abs/2606.31484) — COLM 2026 (PDF)
- Belief-shift [2609.11061](https://arxiv.org/abs/2609.11061) — preprint
- Branch-and-Commit [2611.13003](https://arxiv.org/abs/2611.13003) — preprint (RL agents; dispersion gating keeps 69% of the lift with 48% of the branching calls)
- Now-Not-Next [2612.09641](https://arxiv.org/abs/2612.09641) — preprint
- ZIP-RC [2512.01457](https://arxiv.org/abs/2512.01457) — preprint
- Learning How Hard to Think [2410.04707](https://arxiv.org/abs/2410.04707) — ICLR 2025
- Adaptive Inference-Time Compute [2410.02725](https://arxiv.org/abs/2410.02725) — preprint
- Rational Metareasoning [2410.05563](https://arxiv.org/abs/2410.05563) — preprint plus workshops
- Snell et al. [2408.03314](https://arxiv.org/abs/2408.03314) — ICLR 2025

**Step importance / interpretability**
- Thought Branches [2510.27484](https://arxiv.org/abs/2510.27484) — ICLR 2026 (PDF)
- Forking Paths [2412.07961](https://arxiv.org/abs/2412.07961) — ICLR 2025
- Forking Fast [2608.19611](https://arxiv.org/abs/2608.19611) — workshop
- Potential of CoT [2602.14903](https://arxiv.org/abs/2602.14903) — preprint
- Legibility ≠ Interpretability [2609.04194](https://arxiv.org/abs/2609.04194) — COLM 2026 (search pass)
- Stepwise Informativeness [2604.06192](https://arxiv.org/abs/2604.06192) — preprint

**Critical tokens and process labels**
- cDPO [2411.19943](https://arxiv.org/abs/2411.19943) — ICML 2025
- Phi-4 PTS [2412.08905](https://arxiv.org/abs/2412.08905) — technical report
- Cliff Tokens [2606.25524](https://arxiv.org/abs/2606.25524) — preprint
- Selective CFT [2510.10974](https://arxiv.org/abs/2510.10974) — preprint
- Math-Shepherd [2312.08935](https://arxiv.org/abs/2312.08935) — ACL 2024
- OmegaPRM [2406.06592](https://arxiv.org/abs/2406.06592) — preprint
- Lessons of PRMs [2501.07301](https://arxiv.org/abs/2501.07301) — ACL Findings 2025
- PRIME [2502.01456](https://arxiv.org/abs/2502.01456) — TMLR
- Not All Tokens Deserve Equal Credit [2607.27888](https://arxiv.org/abs/2607.27888) — preprint
- IBPO [2605.16302](https://arxiv.org/abs/2605.16302) — preprint

**Critic-free and tree RL**
- DeepSeekMath/GRPO [2402.03300](https://arxiv.org/abs/2402.03300) — preprint
- SPO [2505.23564](https://arxiv.org/abs/2505.23564) — NeurIPS 2025
- TreeRL [2506.11902](https://arxiv.org/abs/2506.11902) — ACL 2025
- TreePO [2508.17445](https://arxiv.org/abs/2508.17445) — ICML 2026
- TreeRPO [2506.05183](https://arxiv.org/abs/2506.05183) — preprint
- Why Tree-Style Branching Matters [2509.24494](https://arxiv.org/abs/2509.24494) — ICML 2026
- Resets [2605.25507](https://arxiv.org/abs/2605.25507) — NeurIPS 2026
- Beyond 80/20 [2506.01939](https://arxiv.org/abs/2506.01939) — NeurIPS 2025 (PDF)
- MRT [2503.07572](https://arxiv.org/abs/2503.07572) — ICML 2025

**Entropy / confidence inference**
- EGB [2503.21961](https://arxiv.org/abs/2503.21961) — EACL 2026
- EAGer [2510.11170](https://arxiv.org/abs/2510.11170) — ICML 2026
- EDEN [2605.09745](https://arxiv.org/abs/2605.09745) — ICML 2026
- Entropy-Cut MH [2605.30327](https://arxiv.org/abs/2605.30327) — NeurIPS 2026
- DeepLook [2607.22602](https://arxiv.org/abs/2607.22602) — workshop
- Learning Adaptive Decoding [2603.09065](https://arxiv.org/abs/2603.09065) — workshop
- Apprehensive entropy [2503.01688](https://arxiv.org/abs/2503.01688) — preprint
- Know When You're Wrong [2603.06604](https://arxiv.org/abs/2603.06604) — preprint

**Early exit / overthinking**
- DEER [2504.15895](https://arxiv.org/abs/2504.15895) — ICLR 2026
- Dynasor [2412.20993](https://arxiv.org/abs/2412.20993) — NeurIPS 2025
- EAT [2509.26522](https://arxiv.org/abs/2509.26522) — TMLR
- DeepConf [2508.15260](https://arxiv.org/abs/2508.15260) — ICLR 2026
- Overthinking [2412.21187](https://arxiv.org/abs/2412.21187) — ICML 2025
- Answer Convergence [2506.02536](https://arxiv.org/abs/2506.02536) — EMNLP 2025
- Thought Calibration [2505.18404](https://arxiv.org/abs/2505.18404) — EMNLP 2025
- Probing correctness [2504.05419](https://arxiv.org/abs/2504.05419) — COLM 2025
- short-m@k [2505.17813](https://arxiv.org/abs/2505.17813) — preprint
- Does Thinking More Always Help [2506.04210](https://arxiv.org/abs/2506.04210) — NeurIPS 2025 (search pass)
- When More Thinking Hurts [2604.10739](https://arxiv.org/abs/2604.10739) — ACL Findings 2026
- Early-Stopping Audit [2611.00166](https://arxiv.org/abs/2611.00166) — preprint

**Confounds and replay**
- Problem-not-Path [2609.03436](https://arxiv.org/abs/2609.03436) — preprint
- Re-feeding ≠ Replaying [2606.15621](https://arxiv.org/abs/2606.15621) — preprint
- How LMs Fail [2606.06635](https://arxiv.org/abs/2606.06635) — preprint

**Statistics**
- Owen [1204.4763](https://arxiv.org/abs/1204.4763) — arXiv (journal version *UNVERIFIED*)
- Rainforth et al. [1709.06181](https://arxiv.org/abs/1709.06181) — ICML 2018 (PDF)
- Ridout et al. 1999 — *Biometrics*
- Ravfogel et al. [2411.07180](https://arxiv.org/abs/2411.07180) — ICLR 2025 (proceedings page)
- Martingale Foresight Sampling [2601.15482](https://arxiv.org/abs/2601.15482) — see §7
