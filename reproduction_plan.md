# Reproducing greedy token pruning on GSM8K

**Plan as of 15 December 2026 · One researcher, four weeks, intermittent access to one H200**

First reproduce the Qwen-to-Mistral experiment in [Singh and Hakkani-Tür, ACL 2026, Figure 6b](https://aclanthology.org/2026.acl-long.1419.pdf#page=18). Then extend the same pruning paths below 70% retention. The main question is whether the student loses the benefit of reasoning supervision gradually or abruptly as the traces get shorter.

**What the paper resolves.** [Figure 2b](https://aclanthology.org/2026.acl-long.1419.pdf#page=5) uses Llama-2-7B-Chat as the student. Figure 6b repeats the experiment with Mistral-7B-Instruct-v0.3. Both show student accuracy at 90%, 80% and 70% reasoning retention, plus full-trace and zero-shot references. Mistral's greedy curve is about 69–73% across those three points, read visually. Its zero-shot accuracy is 31.46% in Table 2. The broader horizontal axes in [Figures 3](https://aclanthology.org/2026.acl-long.1419.pdf#page=6) and [5](https://aclanthology.org/2026.acl-long.1419.pdf#page=8) concern token categories and pruning ranks. **Student accuracy below 70% remains unresolved by these figures.**

**Scope.** Here 10% means retaining about one tenth of each rationale, keeping the same questions and final answers. Reducing the number of demonstrations is a separate experiment. The primary reproduction covers one published panel and a subset of baselines. The sparse sweep is an extension. No Explorer job, install, model download or training run was performed for this plan.

> **Explorer submissions.** Follow [AGENTS.md](AGENTS.md). Submit authorized jobs normally while official confirmation of MGHPCC cooling recovery remains outstanding. Leave pending jobs queued. Stop and report failures without automatic retries, requeueing, partition changes or fallback jobs.

### Parallel long-reasoning pilot, 1 January 2027

This round supersedes the initial [pilot proposal](long_reasoning_pilot.md) where settings differ. Run R1-Distill-Qwen-1.5B and Qwen3-4B in parallel. Use one shared Qwen3-30B-A3B-Thinking-2507 candidate teacher. GPU jobs of at most two hours request one H200 on `gpu-short`, with d4053 allowed. Save telemetry every five seconds and flag 12 consecutive samples with utilization at least 90% and SM clock at most 450 MHz. Follow [AGENTS.md](AGENTS.md) on failure or severe downclocking. No automatic recovery.

**Routing.** [Freeze](prep/long_pilot.py) shuffled, disjoint IDs with seed 20270101. Read only GSM8K train/dev and MATH-lighteval train. Two samples per question, same user instruction, native thinking prefix, temperature 0.6, top-p 0.95 and top-k 20. If either student's mean single-draw correctness on 128 GSM8K dev questions is at least 90%, switch both students and teacher to MATH Level 5 without Asymptote prompts, with one parseable boxed gold. Otherwise keep GSM8K. No official test examples supply supervision or selection.

**Teacher eligibility.** On the chosen domain, use 192 new questions for the teacher and both students, two draws per question at an 8,192-token output cap. Grade the unique balanced box after the closing thinking tag with Math-Verify. Missing, malformed and truncated outputs count as failures. Require a teacher gain of at least two absolute points and a positive 2.5th percentile of paired differences resampled by question 10,000 times. This is a one-sided 2.5% threshold per student for two comparisons. Report pass rates and truncation. Only use external trajectories for students clearing this check. Preselect no alternative teacher. Permit both self-distillation arms regardless of the comparison.

**Pilot.** Reserve 128 other dev questions with two draws and a 16,384-token cap for untouched and trained checks. Sample two fixed-order candidates on 384 disjoint training questions per source at 8,192 tokens, sharing the teacher pool. Select up to 256 IDs per student with eligible trajectories, keeping the first correct complete trace per source that fits. Match IDs and order across active arms. Compare intact and 70% Formal Lex supervision within source. Preserve the full post-thinking response. Report aggregate generated and thinking lengths, budget curves and strict performance. No 50% sweep, new seeds, nonmath scoring or test evaluation in this pilot.

**Training details frozen before the fits.** Use one seed, 20270101. Require at least 16 thinking tokens, no invalid text, one closing tag, a matched boxed answer and at most 8,192 total training tokens in the student tokenizer, including prompt and EOS. Select the first up to 256 eligible questions from the randomized pool, intersecting sources within each qualified student. If fewer than 64 are available, report the shortfall and skip that student's fits. The [builder](prep/long_targets.py) orders deletions with the existing seeded tier rule. It stops before core tiers 3 and 4, searches the possible cuts by bisection plus six positions to either side and records actual retention and deviations. The search does not guarantee the nearest cut. Check decoded targets and identical answer IDs. The inference prefix already includes the thinking opener.

Use [LoRA](prep/long_train.py) on Q/V projections only (rank 16, alpha 32, no dropout), frozen BF16 base, FP32 adapter parameters, AdamW without decay, learning rate up to 0.0001, 10% warmup then cosine, gradient clipping at 1, gradient checkpointing, micro-batch one, effective batch up to 16 and two epochs. The loss averages over all continuation tokens in the update. One H200 job handles one student and one treatment (intact or shortened). Train the self arm first, then independently initialize a teacher arm only when eligible. Persist adapters and merged weights, score each final model on the reserved development IDs, report paired question intervals and keep the all-questions denominator. The [second submission](prep/submit_long_fit.sh) checks the frozen screening bundle and links to its jobs. Primary pilot comparisons are S-lex against S-full and T-lex against T-full where admitted. A 20% mean output saving with at most two points of accuracy loss is a descriptive screen, not a formal noninferiority claim.

## 1. A first check using released data

I replayed the deletion order in the [authors' 100 Qwen/Qwen JOINT demonstration traces](https://github.com/iamjanvijay/greedy-token-pruner/blob/6c7e75a66051b8c354755659e02a5993d406447c/docs/data/category-prompt-response-qwen-2.5-7b-qwen-2.5-7b-reason-answer-gsm8k-train.jsonl). All 100 IDs were unique. Each trace had a permutation of deletion steps from 1 through its length. Of 24,492 annotated tokens, 6,044 were labeled `SYMBOLIC_MATH`.

| Reasoning kept | Original symbolic math tokens surviving, pooled | Traces with none left, out of 100 | Expected empty traces with uniform pruning |
|---:|---:|---:|---:|
| 70% | 91.7% | 0 | <0.01 |
| 50% | 73.9% | 0 | <0.01 |
| 30% | 45.7% | 1 | <0.01 |
| 20% | 30.5% | 1 | 0.03 |
| 10% | 13.4% | 5 | 1.00 |
| 5% | 5.4% | 21 | 7.65 |

At 5%, greedy retains slightly more symbolic math overall than a uniform draw would, yet more questions lose every such token. This is why the study should measure both average accuracy and how many traces lose a whole class of content. The demo uses the authors' token positions, before Mistral retokenization. Its selection and category labels limit generalization. This check provides **no student accuracy or evidence of a collapse threshold**.

<details>
<summary>Replay the table without a GPU from the pinned authors' repository root</summary>

~~~python
import json
from math import comb
from pathlib import Path

path = Path("docs/data/category-prompt-response-qwen-2.5-7b-qwen-2.5-7b-reason-answer-gsm8k-train.jsonl")
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
assert len(rows) == len({x["question_id"] for x in rows}) == 100
for pct in (70, 50, 30, 20, 10, 5):
    total = kept = empty = 0
    expected = 0.0
    for row in rows:
        tokens = row["reason_tokens_json"]
        n = len(tokens)
        k = n * pct // 100
        assert sorted(t["deleted_step"] for t in tokens) == list(range(1, n + 1))
        math = [t for t in tokens if t["category"] == "SYMBOLIC_MATH"]
        survivors = sum(t["deleted_step"] > n - k for t in math)
        total += len(math)
        kept += survivors
        empty += survivors == 0
        expected += comb(n - len(math), k) / comb(n, k)
    print(pct, round(100 * kept / total, 1), empty, round(expected, 2))
~~~

</details>

## 2. Reuse on NEU Explorer

I checked directory entries, symlinks, model configurations, package metadata, Slurm and an existing container log over read-only SSH on 15 December. Paths below use `$SCRATCH` for the user's Explorer scratch directory. The inspection did not establish weight integrity, successful imports or GPU availability.

| Asset observed | Decision |
|---|---|
| `$SCRATCH/cs6120/containers/vllm.sif`, 8.3 GiB. The pull script and a prior job log indicate **vLLM 0.19.1**, torch 2.10.0. | First choice for generation and scoring. Reuse the isolation settings `PYTHONNOUSERSITE=1` and empty `PYTHONPATH` from `~/cs6120/CS6120_Final_Project/slurm/demo_apptainer.slurm`. Do not reuse its multi-job demo launcher. |
| `$SCRATCH/gemma4/venvs/vllm_host` and `$SCRATCH/gemma4/venvs/train` | Both point to an executable Python 3.12.14 and list torch 2.10.0 and Transformers 5.13.1. The first lists vLLM 0.19.1. The latter lists PEFT 0.21.0 and Accelerate 1.15.0. Use as references or for a smoke test. Create a separate pinned Axolotl training environment. Leave existing projects intact. |
| `$SCRATCH/gemma4/models/Qwen3.8-27B` (18 shards, about 52 GiB) and `Qwen3-Coder-30B-A3B-Instruct` (16 shards) | The CS6120 27B entry is a symlink to the same files. The directory named Qwen3.8 declares the Qwen3.5 architecture. Verify provenance before any extension. Neither matches the paper's teacher. |
| `$SCRATCH/gemma4/models/gemma-4-31b-it-qat-w4a16-ct` (one 22 GiB weights file and tokenizer) | Optional later teacher comparison. The corresponding E4B and 12B directories were empty. Avoid introducing quantization and a different model family in the first experiment. |
| `~/on_policy_distillation/` | The phase-one adapter references Qwen3-4B-Instruct-2507. Phase two also has adapter files. The merged directory had an index but no weight shards. Existing MATH and AIME files do not supply the required GSM8K rollouts. The CS6120 and Gemma data directories contained unrelated tasks. |
| Slurm on the login node | `gpu` showed an eight-hour limit and `gpu-short` two hours. Four nodes advertised H200 hardware. One GPU-partition node was listed as unresponsive, with no demonstrated cause. No allocation was attempted. Split work into resumable shards. |

**Acquire separately.** I did not locate the paper's Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3, Llama-2-7B-Chat, GSM8K split or matching teacher trajectories in the locations checked. Use a dedicated `$SCRATCH/efficient_reasoning/` for model snapshots, environments, Hugging Face cache, immutable inputs and outputs. The login shell's configured `$HF_HOME` directory was absent. Persist small manifests and results outside scratch.

**vLLM decision.** Keep 0.19.1 initially. Its documentation lists the [model families](https://docs.vllm.ai/en/v0.19.1/models/supported_models/) and [prompt log-probabilities](https://docs.vllm.ai/en/v0.19.1/api/vllm/sampling_params/). Test the exact weights and scoring behavior below. [v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) is a newer candidate only if a verified compatibility or throughput issue warrants a separate benchmark. Log the exact image, runtime and package versions. Check `datasets`, `math_verify`, `jsonlines`, `json_repair` and plotting dependencies separately.

## 3. Reproduce the published result first

Use [Appendices B.1–B.5](https://aclanthology.org/2026.acl-long.1419.pdf#page=13) as the protocol and [commit 6c7e75a](https://github.com/iamjanvijay/greedy-token-pruner/tree/6c7e75a66051b8c354755659e02a5993d406447c) as the implementation reference. Save the repository revision, dataset and model snapshot hashes, prompts, tokenizers, generation settings, software versions, seeds and example IDs with the run.

1. **Freeze the split.** Use the paper's [GSM8K release](https://huggingface.co/datasets/greedy-token-pruner/gsm8k). The scripts refer to [iamjanvijay/gsm8k, main](https://huggingface.co/datasets/iamjanvijay/gsm8k/blob/main/README.md) with 6,973 train, 500 dev and 1,319 test. Compare normalized question hashes before treating them as interchangeable. Check for split overlap. Do all sizing, tuning and checkpoint selection on train/dev. Keep test labels sealed until the comparison is locked.
2. **Generate once.** Use [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) as both teacher and pruner. Use the Appendix B.2 GSM8K prompt, native chat template, numeric JSON answer, 10 samples per training question, temperature 0.7 and top-p 1.0. Start with the code's 1,536-token limit. Retain all raw samples and parse flags, then select one uniformly at random from the verified correct samples with a fixed seed. Drop questions with no correct candidate. Reconcile filtering against the reported 6,650 accepted examples without forcing that count. Freeze this manifest before making variants.
3. **Implement JOINT greedy pruning.** For each remaining reasoning token, delete that token alone and score the resulting reasoning plus the unchanged answer under teacher forcing, conditional on the question. Remove the token with the highest resulting summed log-probability, break ties by original index, and recompute scores after every deletion. Preserve prompt and answer IDs. Batch candidates, save the deletion order and resume from the last completed step. Reuse one nested path per trace across all retention targets. The ANS pruning ablation scores just the answer. It is distinct from training an answer-only student.
4. **Match student token counts.** Rank deletions in Qwen token space. Decode and retokenize each candidate snapshot with the Mistral tokenizer. Target the floor of the requested fraction of the original student reasoning length. Choose the nearest reachable greedy snapshot by absolute count error, preferring fewer deletions on ties. Match controls to the realized count per example. Log any mismatch, malformed text, answer-boundary change or replacement character. Report exact-match coverage and a matched subset analysis if necessary. Never compare a nominal Qwen fraction with an unmeasured Mistral fraction.
5. **Train independent students.** Use [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3), the published Figure 6 student. It avoids making access to [Llama-2-7B-Chat](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf) a dependency. The original models are already instruction-tuned. Start each condition from the same clean checkpoint. For the full-size reproduction use Axolotl SFT, cosine decay, learning rate `5e-6`, effective batch 28, 1,200 optimizer updates and best dev checkpoint. Use assistant-only loss including the final answer, BF16 compute with FP32 master weights (decided 15 December 2026) and full-parameter updates as explicit implementation choices where the paper is underspecified. Test memory first. A LoRA or smaller-student run is a feasibility study, and must be labeled separately.
6. **Evaluate unaided.** Give the student the question and task prompt only. Use greedy decoding, one answer, top-p 1.0, the same output cap and grader across conditions. Record normalized exact accuracy, JSON parse rate, truncation, repeated text, output tokens and paired per-question changes. Count unparseable and truncated outputs as failures. Audit disagreements with a more permissive numeric extractor to identify formatting failures.

### What needs adapting in the release

- [Sampling launcher](https://github.com/iamjanvijay/greedy-token-pruner/blob/6c7e75a66051b8c354755659e02a5993d406447c/code/scripts/sample_teacher.sh) uses test, temperature 0 and one sample. [Python sampler](https://github.com/iamjanvijay/greedy-token-pruner/blob/6c7e75a66051b8c354755659e02a5993d406447c/code/sample_teacher.py#L234-L263) writes the first success or an incorrect fallback. Implement the training protocol explicitly. Never train on these test outputs.
- [Pruner](https://github.com/iamjanvijay/greedy-token-pruner/blob/6c7e75a66051b8c354755659e02a5993d406447c/code/prune_with_greedy.py#L298-L321) expects different source filenames, excludes short reasoning under 100 characters and applies a percentile filter (argument default 99). Track counts at every filter and apply them once to all arms. The [example commands](https://github.com/iamjanvijay/greedy-token-pruner/blob/6c7e75a66051b8c354755659e02a5993d406447c/code/scripts/prune_with_greedy.sh) run shard 0 of 4 and specify pruner-side ratios. Merge all shards and verify unique IDs. Script settings alone cannot establish a published accuracy point.
- The [evaluation script](https://github.com/iamjanvijay/greedy-token-pruner/blob/6c7e75a66051b8c354755659e02a5993d406447c/code/evaluate_reasoning.py#L60-L95) conditions on supplied reasoning. It is useful for debugging pruning. Supply a separate student training config, snapshot materializer and question-only evaluation harness.
- Before scaling, score 8 short cases with both vLLM `prompt_logprobs=1` and independent Transformers teacher forcing. Inspect individual token offsets, marker removal, end-of-turn tokens and selected deletions. Require agreement on all unambiguous winners. Recheck near-ties in higher precision and test interrupted vs uninterrupted pruning.

## 4. Test for collapse

| Stage | Conditions on the same training examples | Decision |
|---|---|---|
| A. Establish learnability | Untouched student, answer-only SFT, full-trace SFT | Full SFT should beat both controls on dev. If the advantage over answer-only is indistinguishable from noise, increase data or fix the training/evaluation pipeline first. |
| B. Reproduce | JOINT, uniform random deletion and surprisal at 70%, 80%, 90%. Start with 70%. | Compare the direction and size of the greedy advantage with Figure 6b. Add TokenSkip and H2O for a complete panel if affordable. Report disagreement rather than tuning to match the plot. |
| C. Extend | Continue JOINT and uniform to 50%, 30%, 20%, 10%, 5%. Reuse the 0% answer-only and 100% full endpoints. | Start with 30% and 10%. Add midpoints around the largest dev drop. Confirm the selected interval with new seeds and locked test data. |
| D. Diagnose | At the two points surrounding a possible drop, compare physical deletion against full context with loss only on the selected reasoning and final answer. | Check how much is lost when the omitted context disappears. Masking retains context and its compute cost. Report remaining student tokens, loss weights and answer-token share. |

Define the reasoning gain retained as

$$
G(\rho) = \frac{A_{\rho}-A_{\mathrm{answer}}}{A_{\mathrm{full}}-A_{\mathrm{answer}}}.
$$

Report raw accuracy and paired percentage-point changes first. A zero-token rationale still provides answer supervision. If the full-minus-answer gap is weak or its interval includes zero, leave the ratio uninterpreted. Allow values below 0 or above 1.

**Proposed decision rule, to freeze before testing.** Call a region a candidate cliff if losing at most 10 percentage points of retention costs at least 5 points of accuracy and its local slope is at least twice the absolute slope in both neighboring intervals. Confirm a positive drop with a paired 95% interval excluding zero and consistent direction across at least three seeds. If a neighbor is missing, collect another point or leave the shape unresolved. Separately report where at most 10% of the reasoning gain remains. A steep decline, loss of the full-trace advantage and a parsing failure are different outcomes.

Use paired bootstrap resampling over questions, including all conditions for each question, and show seed-specific results. Repeat trace selection and uniform masks in confirmation runs. Keep sample exposure, update schedule, example order and grading fixed for the primary comparison. Compare equal training-token budgets separately near the suspected transition. Include actual GPU-hours for generation, pruning, training and evaluation.

**Optional comparison.** At equal total rationale-token budget, train on full explanations for a random subset of questions and answer-only targets for the rest. Compare against short explanations on every question. This tests whether distributing supervision across more problems matters.

### Frozen B_3 and C screening protocol, 22 December 2026

Use the same 1,024 examples, Qwen teacher responses, Mistral initialization, order, seed 0 and 183 updates as B_1 and B_2. Each condition starts from the original weights. Compare epoch 5 on the same 500 dev questions. Report the best of five epochs separately, breaking ties in favor of the earliest. The 1,319 test questions stay sealed. The [implementation](prep/stage_b3_c.py) and [job graph](prep/submit_stage_b3_c.py) use independent B_3 and C directories.

**B_3 asks how much of the 70% gap persists after controlling digit retention.** B_2's digit-protected random control gained 17.4 points over uniform random and trailed greedy by 5.0 points at epoch 5. The gap to greedy was only 2.0 points when selecting each model's best dev epoch. These single-seed comparisons motivate three new controls.

| Condition | Deletion rule | Main comparisons |
|---|---|---|
| `math_random_70` | Follow B_1's random order, skipping Qwen tokens whose individual decoding contains ASCII digits or any of `+-*/=%^×÷−` | Digit-only protection, greedy |
| `number_surprisal_70` | Skip digit-bearing tokens in the fixed B_1 surprisal order | Original surprisal, digit-protected random |
| `matched_random_70` | Remove digits in the seeded random order to match greedy's per-example ASCII digit count, then remove non-digit tokens in that order | Greedy, uniform random, digit-protected random |

All three controls match the realized Mistral reasoning length of greedy for each example as closely as the constrained order allows. Save count errors and verify the digit constraints. Digit counts do not identify which numbers survive. Decimal points and separators remain vulnerable. The operator rule applies to individually decoded tokens and may miss a symbol split across tokens. Treat differences as comparisons of deletion policies. They do not isolate a causal fraction of greedy's advantage.

**C screens for a loss of reasoning benefit.** Reuse 256 complete pilot orders and 96 complete B_1 orders. Extend the other 672 from their saved prefixes in four balanced H200 shards. Stop scoring at one remaining token and append the forced last index for snapshot selection. Verify the old prefixes and reproduce the 70% greedy and random datasets row by row. Use nested 50%, 30% and 10% cuts for both methods, holding answers fixed. Match student lengths as in Section 3. Reserve the 20% and 5% points and any other refinements for follow-up after reviewing the coarse curve.

Report greedy minus random, adjacent retention drops within each method, differences from the three anchors and retained gain. Use 10,000 paired bootstrap draws over questions. Intervals are pointwise within seed 0. Apply the decision rule above only when spacing and neighboring slopes allow it. A 20-point interval can identify where to sample next but cannot establish a cliff. Inspect parse failures, truncations, lengths and repeat flags before selecting confirmation points. Additional seeds and the loss-masking study are separate runs.

### Frozen C follow-up, confirmation and Stage D, 25 December 2026

All five experiments use 1,024 training questions and the B_3/C student recipe. Each student starts from the original weights, trains for 183 updates and gets five unaided dev evaluations. Epoch 5 is primary. Compare predictions by question with 10,000 paired bootstrap draws, reporting seed-specific intervals. Keep the test split sealed. The [job plan](prep/submit_stage_c2.py) separates the seed-0 comparisons from confirmation so that fresh pruning cannot delay the first report.

1. **60% midpoint.** Train greedy and uniform random. Compare both against their respective 70% and 50% scores and against each other.
2. **Protected random at 50%.** Extend B_3's digit-and-operator rule. Compare with greedy and uniform random at 50% and with the protected 70% student. Keep the closest feasible length per trace and log errors.
3. **20% midpoint.** Train greedy and uniform random, compare with 30% and 10%, and evaluate retained gain against the full and answer-only anchors. Midpoints are exploratory until confirmed across seeds.
4. **Three seeds for the policy comparison.** Pair greedy and protected random at both 70% and 50%. Reuse seed 0 and train four students for each of seeds 1 and 2. Report the two policy gaps and both 70-to-50 drops separately per seed. These comparisons do not confirm the location of a cliff. For each fixed question, draw uniformly from the original ten samples that were correct, finished, had at least 100 reasoning characters and met the frozen seed-0 length caps. Seed the draw with the original selection seed plus the run seed and the question hash. The frozen question set already satisfies the question cap. Use the original random permutation seed plus the run seed, and the run seed for training order. The answer follows the selected trace. Share pruning paths only for identical inputs including the split between reasoning and answer. Extend fresh paths to the first exact 50% Mistral count or to one remaining token if skipped. Use the closest cut along the scored order. Eight shards split the unique new traces by predicted cost.
5. **Stage D at 70% and 50%.** Compare full-context masked loss with the corresponding seed-0 greedy deletion student. Keep the original assistant text. Project the saved Qwen deletion indices onto character offsets, marking a character deleted if any covering token is deleted. Supervise a Mistral reasoning token if at least half its in-rationale characters survive. Count mixed spans and always supervise tokens overlapping the answer, including boundary straddles, and EOS. Use the same token mean over active labels per update. Report realized reasoning supervision, answer share and context size separately. Retokenization can change the label count, so this control approximates matching the supervised content.

The [builder](prep/stage_c2.py) must reproduce each previous greedy and uniform cut at 70%, 50%, 30% and 10% and the protected random cut at 70%. Both tokenizer environments must agree byte for byte. [Confirmation](prep/stage_confirm.py) uses the same cut rules and [masking](prep/stage_mask.py) verifies the trainer's rendered IDs before training. Record actual elapsed GPU time separately from allocated limits.

### Frozen GSM8K test protocol, 28 December 2026

Following the [dev analyses](prep/results/stage_confirm.md), use one held-out evaluation of 17 fixed conditions on all 1,319 questions in the pinned `greedy-token-pruner/gsm8k` test split. [The runner](prep/gsm8k_final.py) fixes the training jobs and directories. Evaluate the original Mistral-7B-Instruct-v0.3, the seed-0 full and answer-only students, seed-0 uniform random at 70% and 50%, and greedy JOINT and digit-and-operator-protected random at both levels for seeds 0, 1 and 2. All students saw 1,024 training questions. Use epoch 5 (update 183) throughout. No retraining, checkpoint selection, prompt changes or new thresholds based on test outcomes.

Run the existing Mistral question-only prompt with one greedy BF16 vLLM completion, temperature 0, top-p 1, a 1,536-token cap and the dev sampling settings. Only questions enter the prompts. Use the authors' parser and matching rule. Unparsed and truncated answers count as failures. Check question identities, reference answers, grading errors, decoding and file completeness before comparison. Record output length, repetition, truncation and last-number diagnostics. Preserve paired predictions and input manifests separately from dev.

**Two primary contrasts.** At each retention level, subtract protected random strict correctness from greedy strict correctness within each question and seed. Average the three differences for that question, then average over questions. Use 10,000 paired question bootstrap draws (NumPy `default_rng(20261228)`, same draws across all arms). Report pointwise 95% percentile intervals and Bonferroni-adjusted two-sided 97.5% intervals for the two mean contrasts (1.25th and 98.75th percentiles). Use only the adjusted intervals for the primary directional conclusions. An interval touching zero leaves the direction unresolved. The intervals condition on these fitted seeds. There is no equivalence margin.

**Secondary analyses.** Report per-seed paired differences, 70% minus 50% for each policy, seed-0 comparisons against uniform, the full and answer-only anchors, untouched Mistral and paired changes in generated token count. Secondary intervals are pointwise and descriptive. No threshold-location claim follows from these two retention levels. The [job graph](prep/submit_gsm8k_final.sh) first checks the inputs, runs the two GPU groups after success and compares only after both groups succeed.

### Frozen math guard study, 29 December 2026

**Decision.** Freeze Greedy JOINT and the earlier protected random control, including all training data, deletion paths, weights and predictions. Greedy may remove arithmetic symbols under its original scoring rule. The only new students are `guarded_random_50` for seeds 0, 1 and 2. No additional teacher generation, greedy scoring, formal prover, rule search or test evaluation. This is a dev follow-up to the [training audit](prep/results/math_guard.md).

**Training data.** Reuse each seed's 1,024 question IDs, chosen Qwen traces, unchanged final answers, random permutation, realized greedy Mistral length targets and update plan. Apply the [fixed lexical mask](prep/math_guard.py) once to the original reasoning. Follow the filtered permutation to the closest student token count, resolving ties in favor of fewer deletions. Keep every example including all ten with a minimum above target. Report exact matches, excesses, actual lengths and protected positions. Require the three [audited fingerprints](prep/stage_guard.py), preserved numeric spans, command and flat-fraction sequences, no new replacement characters and correct answer boundaries. Rebuild under both tokenizer environments and check all files byte for byte.

**Training and evaluation.** Start each Mistral-7B-Instruct-v0.3 student from the original weights with [the same full-parameter recipe](prep/train_sft.py), 183 updates and five dev evaluations. Use the existing question-only greedy decoding and strict grader on all 500 dev questions, capped at 1,536 tokens. Epoch 5 is primary. Preserve earlier scores as diagnostics. Use the saved 30 baseline evaluations at 50% from `stage_confirm_recovery_13037498`. Verify the manifest, question IDs, gold answers and summaries before comparing the 45 evaluations.

**Primary estimate.** Subtract original protected random accuracy from new guarded random accuracy in percentage points. Average differences over the three seeds within each question. Report the mean, the seed-specific differences and pointwise 95% percentile intervals from 10,000 paired question bootstrap draws with NumPy seed 20261229. Intervals condition on the fitted students. Secondary comparisons use the same draws against frozen greedy and for generated length, completion and strict correctness by 192 tokens, and mean tokens charged up to 192. The short budget replays saved lengths on dev. It does not change decoding. These analyses are exploratory. Do not interpret a zero-crossing interval as equivalence or assign effects to the decimal rule alone.

**Stopping point.** [Submit](prep/submit_guard.sh) one CPU build, three independent H200 fits on `gpu` after build success and one CPU comparison after all fits succeed. Allow two hours per fit, exclude d4053 and stage checkpoints locally as in the previous successful jobs. Persist final weights to scratch and archive small files separately. [The wrapper](prep/stage_guard.slurm) disables requeue. Stop at the comparison regardless of direction. Any failure requires the user's direction before recovery.

### Independent Formal Lex, 29 December 2026

**Question.** Does [tiered lexical deletion](prep/formal_lex_gemini.py) retain its short-budget behavior when it chooses target lengths independently of Greedy? This follow-up uses the same dev set that motivated the design. Treat the results as exploratory. Do not use test data.

**Construction.** The [CPU builder](prep/formal_lex.py) uses the same 1,024 questions, teacher traces, answers, within-tier deletion orders and training plans for seeds 0, 1 and 2. For each seed, build nested 70% and 50% cuts from a single deletion order. Use the floor of original Mistral reasoning length times the selected fraction. Count each prefix after decoding, choose the closest attainable length and break ties in favor of fewer deletions. No Greedy path or score enters target construction. Retain every example. Check answer boundaries and training labels, reject new replacement characters, report actual retention, errors, decimal and equation matches, and verify files byte-for-byte across the training and evaluation environments. Record wall time from tokenizer and source loading through output writing separately from verification and the comparison with old training targets. Report the number of changed targets and changed training texts against the original length-matched Formal Lex for each cell.

**Training.** Use six independent full-parameter Mistral-7B-Instruct-v0.3 fits from original weights with the [unchanged trainer](prep/train_sft.py), 183 updates and five dev evaluations each. Save the final weights. Use epoch 5 for every contrast. Evaluate all 500 dev questions with the existing question-only decoding, original 1,536-token limit and strict grader. Freeze prior Formal Lex, Greedy JOINT and protected random at both levels plus Math Guard at 50%. Check the 30 new and 105 existing evaluation files by manifest, summaries, question hashes, gold answers and strict scoring flags.

**Primary dev estimate.** Compare independent Formal Lex 50% minus Greedy 50% on the fraction of all questions answered strictly correctly within 192 generated tokens. Replay the 1,536-token generations, without a new prompt or decode. Secondary outcomes include full-limit accuracy, output length, completion by 192 and mean tokens charged through 192. Report all three seed gaps and pointwise 95% percentile intervals by averaging within question and jointly resampling 500 questions 10,000 times with NumPy seed 20261230. Intervals condition on the fitted models. Report the other matched comparisons at each retention level as diagnostics. Do not use the earlier study to claim equivalence, independent confirmation or measured latency savings.

**Stopping rule.** [Submit](prep/submit_formal_lex.sh) one CPU build with verification and audit, six dependent one-H200 jobs on `gpu` for up to two hours each excluding d4053, and one CPU comparison dependent on all six. Use [no requeue](prep/formal_lex.slurm), local checkpoint staging and separate archives. Stop after comparison or report a failure and await direction. No new teacher generation, Greedy scoring, test evaluation or additional fits.

## 5. Schedule and cost controls

The first GPU allocation should answer a feasibility question. [Appendix B.5](https://aclanthology.org/2026.acl-long.1419.pdf#page=16) reports about 20 hours on eight H100s to prune 8,000 GSM8K samples from 100% to 70% retention. That is **160 H100 GPU-hours for pruning alone**. A proportional estimate for 256 similarly distributed examples is 5.12 H100 GPU-hours. It is not an H200 benchmark. Extra student training, longer prompts and the sparse sweep are additional costs.

For a trace with $n$ pruner tokens, stopping at $k$ requires $[n(n+1)-k(k+1)]/2$ candidate scores. At 250 reasoning tokens, stopping at 175 takes 15,975 candidates. Going to 25 takes 31,050 total. Shorter candidates are cheaper, so measure wall time by length bucket. Score shared deletion paths once and store compact ranks. The 0% endpoint needs no pruning.

| Week | Work and stopping point |
|---|---|
| 1 | Freeze software, source revisions, data splits and grading tests. Test 32 examples across length buckets, including 8 scoring parity cases. Benchmark generation, pruning to 70% and 10%, and a short SFT run. Forecast total cost using measured rates and remaining quota. |
| 2 | Start with a fixed 256-example subset stratified by trace length. Establish the controls and compare greedy with uniform at 70%. For this small pilot use about five passes over the data, roughly 46 updates at batch 28. Running 1,200 updates on 256 examples would badly change the exposure. Check learning before scaling. |
| 3 | If affordable, scale toward the paper's data and schedule. Otherwise freeze one feasible sample size, rerun controls at that size, label the result a scaled replication, and spend remaining budget on the sparse points. Keep subset membership constant across the curve. |
| 4 | Confirm the largest candidate drop, run the context control and report the locked test results. If capacity or quota is insufficient, finish with measured costs, completed comparisons and explicit unknowns. |

For every shard save the last completed example, in-progress deletion order, RNG state, input hash and timing. Save optimizer, scheduler and adapter or model state for training. Reserve enough time to checkpoint before wall time. Keep original projects and environments read-only.

**Deliverable.** One figure of student accuracy versus actual retained reasoning fraction with zero-shot, answer-only and full-SFT references. Beside it show retained gain, format failures, symbolic-content loss and total GPU cost. Release a run manifest, paired predictions, data construction and scoring tests, and a few before/after examples. A smooth curve or a failure to detect a threshold is a valid result.
