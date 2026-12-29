"""Formal-lexical tiered pruning (formal_lex_gemini): O(n) CPU-only, tokenizer-agnostic.

Standalone experiment isolated from shared stage scripts. Builds 70% and 50% retention
conditions across seeds 0, 1, 2 on the frozen 1,024 GSM8K traces (matched to realized
greedy Mistral reasoning token counts), audits lexical/equation preservation, and
compares paired 3-seed dev results against frozen greedy and math_random evaluations.
"""
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_snapshots as bs
import eval_student as es
import stage_b1 as b
import stage_confirm as sc
from bench_prune import fingerprint, read, save

B1 = "stage_b1_12735355"
C = "stage_c_12819251"
CONF = "stage_confirm_12919122"
REC = "stage_confirm_recovery_13037498"
SEEDS = (0, 1, 2)
LEVELS = (70, 50)
ARM_PREFIX = "formal_lex_gemini"
ARMS = tuple(f"{ARM_PREFIX}_{p}" for p in LEVELS)
BOOT = 10000
BOOT_SEED = 20261228

# Closed formal-math lexical patterns (domain-general arithmetic/algebra/LaTeX).
_LIST_HEADER_RE = re.compile(r"(?m)^[ \t]*\d+\.(?=[ \t]+(?![=+\-*/<>^%×÷−≤≥≠≈]))")
_BULLET_RE = re.compile(r"(?m)^[ \t]*-(?=[ \t]+)")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)%?")
_OP_RE = re.compile(r"[+*/=<>^%×÷−≤≥≠≈·]|(?<![A-Za-z])-(?![A-Za-z])")
_LATEX_CMD_RE = re.compile(
    r"\\(?:times|div|cdot|frac|dfrac|tfrac|sqrt|pm|mp|le|leq|ge|geq|ne|neq|approx|"
    r"equiv|sim|propto|sum|prod|left|right|implies|iff)\b"
)
_MATH_ENV_RE = re.compile(r"\\\[.*?\\\]|\\\(.*?\\\)|(?<!\\)\$[^$\n]+?(?<!\\)\$", re.DOTALL)
_CURRENCY_RE = re.compile(r"\\?\$(?=\s*(?:\d|\.\d))")
_VAR_ADJ_DIGIT_RE = re.compile(r"(?<=\d)([A-Za-z])(?![A-Za-z])")
_VAR_NEAR_OP_RE = re.compile(
    r"(?<![A-Za-z0-9_\\])([A-Za-z])(?![A-Za-z0-9_])"
)
_EQ_NUMBER = r"[0-9]+(?:\.[0-9]+)?"
_EQ_OP = r"([+*/×÷−-]|\\times|\\div)"
_EQ_PATTERN = re.compile(
    rf"(?<![0-9.])({_EQ_NUMBER})\s*{_EQ_OP}\s*({_EQ_NUMBER})\s*=\s*({_EQ_NUMBER})(?![0-9]|\.[0-9])"
)
_LEAD_ZERO_RE = re.compile(r"(?<![.\d:])0[1-9]\d*")
_DECIMAL_RE = re.compile(r"\d+\.\d+")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def token_char_spans(tokens, text, decode):
    """Map every token index to its exact (start, end) character span in text, handling split UTF-8."""
    spans = [None] * len(tokens)
    groups = []
    pos = 0
    buf_idx, buf_ids = [], []
    for i, tid in enumerate(tokens):
        buf_idx.append(i)
        buf_ids.append(tid)
        piece = decode(buf_ids)
        if text.startswith(piece, pos) and ("\ufffd" not in piece or text[pos:pos + len(piece)] == piece):
            end = pos + len(piece)
            for j in buf_idx:
                spans[j] = (pos, end)
            groups.append(tuple(buf_idx))
            pos = end
            buf_idx, buf_ids = [], []
    require(not buf_idx and pos == len(text), f"token-to-char alignment failed at {pos}/{len(text)}")
    return spans, groups


def _subtract_ranges(spans, excluded):
    if not excluded:
        return spans
    out = []
    for s, e in spans:
        if any(xs <= s and e <= xe for xs, xe in excluded):
            continue
        out.append((s, e))
    return out


def classify_chars(text):
    """Return (core_spans, wrap_spans) as non-overlapping sorted character spans.

    core_spans -> Tier 3 (atomic numeric literals, operators, core LaTeX ops, math grouping, vars)
    wrap_spans -> Tier 1 (paired math-mode delimiters and currency prefix before numbers)
    """
    n = len(text)
    list_headers = [(m.start(), m.end()) for m in _LIST_HEADER_RE.finditer(text)]
    bullets = [(m.start(), m.end()) for m in _BULLET_RE.finditer(text)]

    wrap_mask = [False] * n
    math_regions = []
    for m in _MATH_ENV_RE.finditer(text):
        s, e = m.start(), m.end()
        seg = text[s:e]
        if seg.startswith("\\[") or seg.startswith("\\("):
            dlen = 2
            inner = text[s + 2:e - 2]
            is_math = True
        else:
            dlen = 1
            inner = text[s + 1:e - 1]
            # Distinguish inline LaTeX math ($x + 1 = 3$) from two currency amounts ($20 ... $10).
            is_math = bool(_OP_RE.search(inner) or _LATEX_CMD_RE.search(inner)) and len(inner.split()) <= 24
        if is_math:
            math_regions.append((s + dlen, e - dlen))
            for k in range(s, s + dlen):
                wrap_mask[k] = True
            for k in range(e - dlen, e):
                wrap_mask[k] = True
    for m in _CURRENCY_RE.finditer(text):
        for k in range(m.start(), m.end()):
            wrap_mask[k] = True

    core_atoms = []
    for m in _NUMBER_RE.finditer(text):
        s, e = m.start(), m.end()
        # Exclude bare line-initial list numbers like "1." followed by prose.
        if any(ls <= s and e <= le for ls, le in list_headers):
            continue
        core_atoms.append((s, e))

    for m in _OP_RE.finditer(text):
        s, e = m.start(), m.end()
        if any(bs_ <= s and e <= be_ for bs_, be_ in bullets):
            continue
        if wrap_mask[s]:
            continue
        core_atoms.append((s, e))

    for m in _LATEX_CMD_RE.finditer(text):
        core_atoms.append((m.start(), m.end()))

    # Algebraic single-letter variables adjacent to digits or operators/relations.
    for m in _VAR_ADJ_DIGIT_RE.finditer(text):
        core_atoms.append((m.start(1), m.end(1)))

    core_mask = [False] * n
    for s, e in core_atoms:
        for k in range(s, e):
            core_mask[k] = True

    # Single-letter variables directly adjacent (ignoring spaces) to an operator/relation (e.g., x + 5, n = 10).
    op_chars = set("+-*/=<>^×÷−≤≥≠≈·")
    for m in _VAR_NEAR_OP_RE.finditer(text):
        s, e = m.start(1), m.end(1)
        ch = text[s]
        if core_mask[s]:
            continue
        # Look left and right skipping spaces (not newlines).
        l = s - 1
        while l >= 0 and text[l] in " \t":
            l -= 1
        r = e
        while r < n and text[r] in " \t":
            r += 1
        left_op = l >= 0 and text[l] in op_chars and not any(bs_ <= l < be_ for bs_, be_ in bullets)
        right_op = r < n and text[r] in op_chars and not any(bs_ <= r < be_ for bs_, be_ in bullets)
        # Require operator adjacency; for English 'a'/'I', require '=' or math-region membership.
        if left_op or right_op:
            if ch in ("a", "I"):
                in_math = any(ms <= s and e <= me for ms, me in math_regions)
                near_eq = (l >= 0 and text[l] == "=") or (r < n and text[r] == "=")
                if not (in_math or near_eq):
                    continue
            core_atoms.append((s, e))
            core_mask[s] = True

    # Balanced grouping delimiters () [] {} that enclose or attach to math atoms (not prose parentheticals or \text{}).
    pairs = {"(": ")", "[": "]", "{": "}"}
    stacks = {k: [] for k in pairs}
    close_to_open = {v: k for k, v in pairs.items()}
    for i, ch in enumerate(text):
        if wrap_mask[i]:
            continue
        if ch in pairs:
            stacks[ch].append(i)
        elif ch in close_to_open:
            o = close_to_open[ch]
            if stacks[o]:
                oi = stacks[o].pop()
                # Skip \text{...} prose braces.
                if o == "{" and oi >= 5 and text[oi - 5:oi] == "\\text":
                    continue
                inner_has_core = any(core_mask[k] for k in range(oi + 1, i))
                if inner_has_core:
                    # For parens/brackets, require at least one operator/LaTeX cmd or math-region membership
                    # OR numeric literal with no long prose (>3 words) inside.
                    inner = text[oi + 1:i]
                    in_math = any(ms <= oi and i < me for ms, me in math_regions)
                    has_op = bool(_OP_RE.search(inner) or _LATEX_CMD_RE.search(inner))
                    short_num = len(inner.split()) <= 3
                    if o == "{" or in_math or has_op or short_num:
                        core_atoms.append((oi, oi + 1))
                        core_atoms.append((i, i + 1))
                        core_mask[oi] = True
                        core_mask[i] = True

    # Merge overlapping/adjacent spans inside core_atoms into atomic units?
    # Keep distinct atoms (numbers stay intact; individual ops stay separate atoms if ever forced into Tier 3).
    core_atoms = sorted(set(core_atoms))
    wrap_spans = []
    i = 0
    while i < n:
        if wrap_mask[i] and not core_mask[i]:
            j = i + 1
            while j < n and wrap_mask[j] and not core_mask[j]:
                j += 1
            wrap_spans.append((i, j))
            i = j
        else:
            i += 1
    return core_atoms, wrap_spans


def would_collide(prev_text, next_text):
    """True if concatenating prev_text and next_text directly fuses two lexemes."""
    if not prev_text or not next_text:
        return False
    ca, cb = prev_text[-1], next_text[0]
    if ca.isspace() or cb.isspace():
        return False
    alnum_dot = lambda c: c.isalnum() or c in "._"
    if alnum_dot(ca) and alnum_dot(cb):
        return True
    if ca == "%" and alnum_dot(cb):
        return True
    if ca in ")]}" and (alnum_dot(cb) or cb in "([{"):
        return True
    return False


def assign_tiers(tokens, text, decode):
    """Assign each token index a tier in {0, 1, 2, 3} plus atomic group IDs.

    Tier 3: CORE_MATH (atomic numbers, operators, LaTeX math cmds, math grouping, math vars)
    Tier 2: LEX_SEP   (minimal 1-token newline or non-collision separator between adjacent Tier-3 spans)
    Tier 1: MATH_WRAP (paired math-mode delimiters and currency prefix)
    Tier 0: PROSE     (natural-language comments/boilerplate)
    """
    n = len(tokens)
    spans, utf8_groups = token_char_spans(tokens, text, decode)
    core_atoms, wrap_spans = classify_chars(text)

    tiers = [0] * n
    atom_id = [None] * n

    # Mark Tier 1 first, then Tier 3 overrides.
    for ws, we in wrap_spans:
        for i, (ts, te) in enumerate(spans):
            if ts < we and ws < te:
                tiers[i] = max(tiers[i], 1)

    for aid, (cs, ce) in enumerate(core_atoms):
        for i, (ts, te) in enumerate(spans):
            if ts < ce and cs < te:
                tiers[i] = 3
                if atom_id[i] is None:
                    atom_id[i] = aid

    # Propagate max tier across any multi-token split-UTF8 byte group.
    for grp in utf8_groups:
        if len(grp) > 1:
            t_max = max(tiers[i] for i in grp)
            for i in grp:
                tiers[i] = t_max

    # Tier 4 (COLLISION_GUARD) & Tier 2 (NEWLINE_SEP) between maximal Tier-3 runs:
    # - If direct concatenation of adjacent Tier-3 spans would fuse lexemes (e.g. '400'+'3.5' -> '4003.5'),
    #   promote 1 canonical separator token (preferring '\n', then pure whitespace) to Tier 4 so it is
    #   never deleted while both flanking Tier-3 atoms survive.
    # - Otherwise, if the gap crosses a line break, promote 1 '\n' token to Tier 2.
    runs = []
    i = 0
    while i < n:
        if tiers[i] == 3:
            j = i + 1
            while j < n and tiers[j] == 3:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1

    tok_texts = [text[s:e] for s, e in spans]
    for (_, a_end), (b_start, _) in zip(runs, runs[1:]):
        if b_start <= a_end:
            continue
        gap = list(range(a_end, b_start))
        prev_txt = tok_texts[a_end - 1]
        next_txt = tok_texts[b_start]
        nl_toks = [k for k in gap if "\n" in tok_texts[k]]
        if would_collide(prev_txt, next_txt):
            pure_ws = [k for k in gap if tok_texts[k].isspace() and tok_texts[k]]
            has_ws = [k for k in gap if any(c.isspace() for c in tok_texts[k])]
            chosen = nl_toks[0] if nl_toks else (pure_ws[0] if pure_ws else (has_ws[0] if has_ws else gap[0]))
            tiers[chosen] = max(tiers[chosen], 4)
        elif nl_toks:
            tiers[nl_toks[0]] = max(tiers[nl_toks[0]], 2)

    return tiers, utf8_groups, atom_id


def formal_lex_order(ex, decode, seed=0):
    """Total deletion permutation: Tier 0 -> Tier 1 -> Tier 2 -> Tier 3 -> Tier 4.

    Within each tier, uses the seeded random permutation (bs.RANDOM_SEED + seed).
    Multi-token split-UTF8 groups stay adjacent; Tier-3 atomic lexemes stay grouped
    so decimal numbers are never sheared in half even under extreme compression.
    """
    reason = ex["reason"]
    text = ex["response_reason"]
    n = len(reason)
    rand = bs.random_order(ex["idx"], n, bs.RANDOM_SEED + seed)
    rank = {i: r for r, i in enumerate(rand)}
    tiers, utf8_groups, atom_id = assign_tiers(reason, text, decode)

    # Build atomic units: Tier 3 groups by atom_id (merging split UTF-8), others group by UTF-8 byte group.
    units_by_tier = {0: [], 1: [], 2: [], 3: [], 4: []}
    visited = set()
    utf8_map = {i: grp for grp in utf8_groups for i in grp}

    # Group Tier 3 by atom_id
    t3_atoms = {}
    for i in range(n):
        if tiers[i] == 3:
            key = ("a", atom_id[i]) if atom_id[i] is not None else ("u", utf8_map[i])
            t3_atoms.setdefault(key, []).append(i)
            visited.add(i)
    for idxs in t3_atoms.values():
        idxs_sorted = sorted(idxs, key=rank.__getitem__)
        units_by_tier[3].append((min(rank[i] for i in idxs_sorted), idxs_sorted))

    for grp in utf8_groups:
        rem = [i for i in grp if i not in visited]
        if not rem:
            continue
        t = max(tiers[i] for i in rem)
        rem_sorted = sorted(rem, key=rank.__getitem__)
        units_by_tier[t].append((min(rank[i] for i in rem_sorted), rem_sorted))

    order = []
    for t in (0, 1, 2, 3, 4):
        for _, idxs in sorted(units_by_tier[t], key=lambda x: x[0]):
            order.extend(idxs)
    require(len(order) == n and len(set(order)) == n, "formal_lex_order is not a permutation")
    return order, tiers


def equations(text):
    return Counter(_EQ_PATTERN.findall(text))


def digits_only(text):
    return "".join(re.findall(r"[0-9]", text))


def decimal_numbers(text):
    return _DECIMAL_RE.findall(text)


def audit_pruned_text(full_text, pruned_text):
    full_eq = equations(full_text)
    pruned_eq = equations(pruned_text)
    matched_eq = sum((full_eq & pruned_eq).values())
    total_eq = sum(full_eq.values())
    full_dec = Counter(decimal_numbers(full_text))
    pruned_dec = Counter(decimal_numbers(pruned_text))
    matched_dec = sum((full_dec & pruned_dec).values())
    total_dec = sum(full_dec.values())
    lead0_new = max(0, len(_LEAD_ZERO_RE.findall(pruned_text)) - len(_LEAD_ZERO_RE.findall(full_text)))
    return dict(
        digits_exact=digits_only(pruned_text) == digits_only(full_text),
        eq_matched=matched_eq,
        eq_total=total_eq,
        dec_matched=matched_dec,
        dec_total=total_dec,
        new_lead_zero=lead0_new,
    )


def load_seed_inputs(root, seed):
    """Load the exact 1,024 frozen traces and realized greedy Mistral targets for a seed."""
    b1_states, b1_sha = b.load(root / B1)
    by_idx = {ex["idx"]: ex for ex in b1_states}
    if seed == 0:
        g70 = b.indexed(root / B1 / "data/conditions/greedy_70.jsonl", b.N)
        g50 = b.indexed(root / C / "data/conditions/greedy_50.jsonl", b.N)
        examples = sorted(b1_states, key=lambda x: x["idx"])
        plan = read(root / b.PREVIOUS / "train/full_n1024_s0/plan.json")
        src_sha = b1_sha
    else:
        info, conf_sha = sc.load(root / CONF)
        require(info["source_sha"] == b1_sha, "stage_confirm source_sha drift")
        g70 = b.indexed(root / CONF / f"s{seed}/data/conditions/greedy_70.jsonl", b.N)
        g50 = b.indexed(root / CONF / f"s{seed}/data/conditions/greedy_50.jsonl", b.N)
        examples = []
        for ch in info["choices"][str(seed)]:
            i, key = ch["idx"], ch["trace"]
            ref = by_idx[i]
            if key == ref["key"]:
                ex = ref
            else:
                ex = dict(info["work"][key], key=ref["key"])
            examples.append(ex)
        examples.sort(key=lambda x: x["idx"])
        plan = read(root / CONF / f"plan{seed}.json")
        src_sha = conf_sha
    require(len(examples) == b.N, f"wrong example count for seed {seed}")
    computed_plan, _ = b.train_sft.update_plan([ex["key"] for ex in examples], 5, 28, seed)
    require(computed_plan == plan and len(plan) == 183, f"training plan mismatch for seed {seed}")
    targets = {}
    for ex in examples:
        i = ex["idx"]
        require(g70[i]["question"] == ex["question"] and g50[i]["question"] == ex["question"], f"question drift {i}")
        require(g70[i]["mistral_full_tokens"] == ex["full_count"], f"full_count drift {i}")
        targets[i] = {70: g70[i]["mistral_reasoning_tokens"], 50: g50[i]["mistral_reasoning_tokens"]}
    return examples, targets, plan, src_sha


def build_seed(root, run, seed, qt, mt, verify):
    examples, targets, plan, src_sha = load_seed_inputs(root, seed)
    rows = {arm: [] for arm in ARMS}
    selections = []
    tier_totals = Counter()
    audit_totals = {arm: Counter() for arm in ARMS}

    def count(texts):
        return [len(x) for x in mt(texts, add_special_tokens=False)["input_ids"]]

    for ex in examples:
        i = ex["idx"]
        order, tiers = formal_lex_order(ex, qt.decode, seed=seed)
        tier_totals.update(tiers)
        curve = bs.count_curve(ex["reason"], order, qt.batch_decode, count)
        require(curve[0] == ex["full_count"], f"full_count mismatch {ex['key']}")
        sel = dict(key=ex["key"], idx=i, n=ex["n"], full_count=ex["full_count"],
                   tier_counts={str(t): tiers.count(t) for t in range(5)}, cuts={})
        prev_m = 0
        for p in LEVELS:
            arm = f"{ARM_PREFIX}_{p}"
            target = targets[i][p]
            m = bs.nearest(curve, target)
            require(m >= prev_m, f"non-nested cut {arm} {ex['key']}")
            prev_m = m
            row = bs.make_row(
                ex, arm, order, m, target, curve[m], ex["full_count"], qt.decode, count,
                lambda q, r, a: bs.render_stats(mt, q, r, a),
                lambda q, t: b.boundary_problems(mt, "mistral", b.GSM8K_SYSTEM, q, t),
            )
            require(not row["boundary_problems"], f"boundary problem {arm} {ex['key']}")
            pruned_text = row["target"][:row["reasoning_chars"]]
            aud = audit_pruned_text(ex["response_reason"], pruned_text)
            deleted_tiers = Counter(tiers[idx_] for idx_ in order[:m])
            sel["cuts"][arm] = dict(
                deleted=m, kept=curve[m], matched_to=target,
                deleted_by_tier={str(t): deleted_tiers[t] for t in range(5)},
                **aud,
            )
            audit_totals[arm]["digits_exact"] += int(aud["digits_exact"])
            audit_totals[arm]["eq_matched"] += aud["eq_matched"]
            audit_totals[arm]["eq_total"] += aud["eq_total"]
            audit_totals[arm]["dec_matched"] += aud["dec_matched"]
            audit_totals[arm]["dec_total"] += aud["dec_total"]
            audit_totals[arm]["new_lead_zero"] += aud["new_lead_zero"]
            audit_totals[arm]["touched_tier3"] += int(deleted_tiers[3] > 0)
            audit_totals[arm]["touched_tier2"] += int(deleted_tiers[2] > 0)
            rows[arm].append(row)
        selections.append(sel)

    summary = bs.summarize(rows, [])
    summary.pop("_curves", None)
    total_toks = sum(tier_totals.values())
    tier_shares = {str(t): tier_totals[t] / total_toks for t in range(5)}
    audit_report = {}
    for arm in ARMS:
        c = audit_totals[arm]
        audit_report[arm] = dict(
            digits_exact_examples=c["digits_exact"],
            eq_matched=c["eq_matched"],
            eq_total=c["eq_total"],
            eq_rate=c["eq_matched"] / c["eq_total"] if c["eq_total"] else 1.0,
            dec_matched=c["dec_matched"],
            dec_total=c["dec_total"],
            dec_rate=c["dec_matched"] / c["dec_total"] if c["dec_total"] else 1.0,
            new_lead_zero=c["new_lead_zero"],
            touched_tier3_examples=c["touched_tier3"],
            touched_tier2_examples=c["touched_tier2"],
        )
        summary[arm]["lexical_audit"] = audit_report[arm]

    inputs = dict(seed=seed, random_seed=bs.RANDOM_SEED + seed, source_sha=src_sha,
                  conditions=list(ARMS), tier_shares=tier_shares,
                  tier_counts={str(t): tier_totals[t] for t in range(5)})
    files = bs.outputs(rows, selections, summary, inputs)
    files["plan.json"] = (json.dumps(plan) + "\n").encode("utf-8")

    dest = run / f"s{seed}" / "data"
    if verify:
        for name, blob in files.items():
            require((dest / name).read_bytes() == blob, f"tokenizer mismatch s{seed}/{name}")
        print(f"VERIFIED s{seed} identical in both tokenizer environments", flush=True)
    else:
        tmp = run / f"s{seed}" / "data.partial"
        tmp.mkdir(parents=True)
        (tmp / "conditions").mkdir()
        for name, blob in files.items():
            (tmp / name).write_bytes(blob)
        tmp.rename(dest)
        print(f"BUILT s{seed} tier_shares={ {k: round(v, 4) for k, v in tier_shares.items()} }", flush=True)
        for arm in ARMS:
            s = summary[arm]
            a = audit_report[arm]
            print(f"  {arm}: retained={s['retained_pooled']:.4f} exact={s['exact_count']}/{b.N} "
                  f"max_err={s['abs_error_max']} FFFD={s['examples_with_new_replacement_chars']} "
                  f"eq={a['eq_rate']:.3f} dec={a['dec_rate']:.3f} lead0={a['new_lead_zero']} "
                  f"t3_touch={a['touched_tier3_examples']}", flush=True)
    return summary, tier_shares


def build_all(root, run, verify):
    from transformers import AutoTokenizer
    qt = AutoTokenizer.from_pretrained(root / "models" / bs.QWEN, local_files_only=True)
    mt = b.student(root)
    overall = {}
    for seed in SEEDS:
        summary, tier_shares = build_seed(root, run, seed, qt, mt, verify)
        overall[f"s{seed}"] = dict(tier_shares=tier_shares, summary=summary)
    if not verify:
        save(run / "build_audit.json", overall)


def eval_label(arm, seed, epoch=5):
    return f"{arm}_n1024_s{seed}_e{epoch}"


def paired_contrasts(correct, lengths, draws=BOOT, seed=BOOT_SEED):
    import numpy as np
    arms_needed = ("greedy", "math_random", ARM_PREFIX)
    n = len(next(iter(correct.values())))
    idx = np.random.default_rng(seed).integers(0, n, size=(draws, n))

    def interval(vec):
        samples = vec[idx].mean(axis=1)
        return dict(estimate=float(vec.mean()), ci95=np.percentile(samples, [2.5, 97.5]).tolist())

    out = dict(n_questions=n, resamples=draws, bootstrap_seed=seed, primary_3seed={}, per_seed={}, token_gaps={})
    for p in LEVELS:
        for base in ("greedy", "math_random"):
            diffs, tok_diffs = [], []
            for s in SEEDS:
                a_lbl = eval_label(f"{ARM_PREFIX}_{p}", s)
                b_lbl = eval_label(f"{base}_{p}", s)
                d = np.asarray(correct[a_lbl], dtype=float) - np.asarray(correct[b_lbl], dtype=float)
                td = np.asarray(lengths[a_lbl], dtype=float) - np.asarray(lengths[b_lbl], dtype=float)
                out["per_seed"][f"{a_lbl}:{b_lbl}"] = dict(
                    interval(100 * d), a_only=int((d > 0).sum()), b_only=int((d < 0).sum()),
                    token_gap=interval(td),
                )
                diffs.append(d)
                tok_diffs.append(td)
            out["primary_3seed"][f"{ARM_PREFIX}_{p}:{base}_{p}"] = interval(100 * np.mean(diffs, axis=0))
            out["token_gaps"][f"{ARM_PREFIX}_{p}:{base}_{p}"] = interval(np.mean(tok_diffs, axis=0))
    # 70 -> 50 drops
    for arm in arms_needed:
        drops = []
        for s in SEEDS:
            a_lbl = eval_label(f"{arm}_70", s)
            b_lbl = eval_label(f"{arm}_50", s)
            d = np.asarray(correct[a_lbl], dtype=float) - np.asarray(correct[b_lbl], dtype=float)
            out["per_seed"][f"{a_lbl}:{b_lbl}"] = dict(
                interval(100 * d), a_only=int((d > 0).sum()), b_only=int((d < 0).sum()),
            )
            drops.append(d)
        out["primary_3seed"][f"{arm}_70_to_50_drop"] = interval(100 * np.mean(drops, axis=0))
    return out


def compare(root, run):
    ev_new = run / "eval"
    ev_ref = root / REC / "eval"
    all_summaries = {}
    correct, lengths = {}, {}
    lead0_counts = {}

    def load_eval(folder, lbl):
        p = folder / f"{lbl}.jsonl"
        s = read(folder / f"{lbl}.summary.json")
        require(s["sha256"] == sha_bytes(p.read_bytes()), f"sha mismatch {lbl}")
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        require(len(rows) == 500 and not s["grader_errors"] and not s["decode_mismatches"], f"bad eval {lbl}")
        return rows, s

    by_seed = {str(s): {} for s in SEEDS}
    for s in SEEDS:
        for base in ("greedy", "math_random", ARM_PREFIX):
            folder = ev_new if base == ARM_PREFIX else ev_ref
            for p in LEVELS:
                arm = f"{base}_{p}"
                accs = []
                for e in range(1, 6):
                    lbl = eval_label(arm, s, e)
                    rows, st = load_eval(folder, lbl)
                    all_summaries[lbl] = st
                    accs.append(st["accuracy"])
                    if e == 5:
                        correct[lbl] = [r["correct"] for r in rows]
                        lengths[lbl] = [r["n_tokens"] for r in rows]
                        lead0_counts[lbl] = sum(bool(_LEAD_ZERO_RE.search(r["text"])) for r in rows)
                by_seed[str(s)][arm] = accs

    contrasts = paired_contrasts(correct, lengths)
    report = dict(
        design="formal_lex_gemini paired dev comparison vs greedy and math_random, 3 seeds, epoch 5 primary",
        by_seed=by_seed,
        contrasts=contrasts,
        lead0_output_counts_e5=lead0_counts,
        summaries=all_summaries,
    )
    save(run / "formal_lex_gemini_dev.json", report)
    print("3-SEED PRIMARY (pp):", json.dumps(contrasts["primary_3seed"], indent=2))
    print("3-SEED TOKEN GAPS:", json.dumps(contrasts["token_gaps"], indent=2))
    print("LEAD0 E5 COUNTS:", json.dumps(lead0_counts, indent=2))


if __name__ == "__main__":
    task, root, run = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if task == "build":
        build_all(root, run, verify=False)
    elif task == "verify":
        build_all(root, run, verify=True)
    elif task == "compare":
        compare(root, run)
    else:
        raise SystemExit("Expected build, verify or compare")
