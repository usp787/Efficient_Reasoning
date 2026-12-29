"""CPU-only audit of frozen GSM8K training cuts and an optional guarded random replay.

Run python prep/audit_math.py ROOT > audit.json with tokenizers installed.
ROOT holds the original stage directories and the Qwen and Mistral tokenizer.json files.
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from math_guard import COMMAND, FRACTION, NUMBER, protected_positions
from stage_b3_c import B2, OPERATORS, PROTECTED
from stage_c2 import B3, C, SOURCE, b, bs, old_order, paths, read, require
from stage_confirm import ARMS, load

DECIMAL = re.compile(r"(?<![0-9])(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)\.[0-9]+")
SEED_ZERO = {"greedy_70": SOURCE, "greedy_50": C, "math_random_70": B3,
             "math_random_50": "stage_c2_12919117", PROTECTED: B2}


def damage(text, offsets, deleted):
    """Attribute changes to source positions, even if the same decimal occurs repeatedly."""
    live = bytearray(b"\1" * len(text))
    for i in deleted:
        a, b = offsets[i]
        live[a:b] = bytes(b - a)
    out = Counter(rows=1, removed_whole=0, partial=0, only_dot_removed=0)
    out["0.2_to_02"] = 0
    for m in DECIMAL.finditer(text):
        flags = live[m.start():m.end()]
        out["decimals"] += 1
        out["source_0.2"] += int(m[0] == "0.2")
        if not any(flags):
            out["removed_whole"] += 1
        elif not all(flags):
            out["partial"] += 1
            if not flags[m[0].index(".")] and flags.count(0) == 1:
                out["only_dot_removed"] += 1
                out["0.2_to_02"] += int(m[0] == "0.2")
    for m in COMMAND.finditer(text):
        flags = live[m.start():m.end()]
        out["commands"] += 1
        out["command_partial"] += int(any(flags) and not all(flags))
        out["command_removed"] += int(not any(flags))
    for key in ("decimals", "partial", "only_dot_removed", "0.2_to_02"):
        out[key + "_rows"] = int(out[key] > 0)
    return out


def examples(root, conf):
    states, sha = b.load(root / SOURCE)
    source = {x["idx"]: x for x in states}
    files = paths(root, sha)
    info, confirm_sha = load(conf)
    require(sha == info["source_sha"], "wrong source")
    records = {k: conf / f"shard{j}/{k}.json" for j, group in enumerate(info["groups"]) for k in group}
    for seed in (0, 1, 2):
        folders = ({arm: conf / f"s{seed}" for arm in ARMS} if seed
                   else {arm: root / path for arm, path in SEED_ZERO.items()})
        rows = {arm: b.indexed(folder / f"data/conditions/{arm}.jsonl", b.N)
                for arm, folder in folders.items()}
        choices = {r["idx"]: r["trace"] for r in info["choices"].get(str(seed), [])}
        require(not seed or choices.keys() == source.keys(), "missing trace choice")
        for idx, original in sorted(source.items()):
            key = choices.get(idx, original["key"])
            if key == original["key"]:
                ex, order = original, old_order(root, files, original, sha)
            else:
                ex, rec = info["work"][key], read(records[key])
                require(rec["done"] and rec["key"] == key and rec["states_sha"] == confirm_sha
                        and ex["idx"] == idx, "invalid confirmation path")
                order = b.greedy_order(ex, rec)
            yield seed, ex, order, {arm: table[idx] for arm, table in rows.items()}


def replay(text, ids, order, rows, qt, lengths):
    curve = bs.count_curve(ids, order, qt.decode_batch, lengths)
    previous = 0
    for pct in (70, 50):
        target = rows[f"greedy_{pct}"]["mistral_reasoning_tokens"]
        n = bs.nearest(curve, target)
        require(n >= previous, "non-nested cuts")
        previous = n
        kept = qt.decode(bs.kept_ids(ids, order, n))
        stats = Counter(locked=len(ids)-len(order), original=len(ids), full=curve[0], kept=curve[n],
                        exact=int(curve[n] == target), within_two=int(abs(curve[n] - target) <= 2),
                        above_budget=int(min(curve) > target),
                        number_sequence_changed=int(NUMBER.findall(text) != NUMBER.findall(kept)),
                        command_sequence_changed=int(COMMAND.findall(text) != COMMAND.findall(kept)),
                        flat_fraction_changes=int(FRACTION.findall(text) != FRACTION.findall(kept)),
                        replacement=int("\ufffd" in kept))
        yield pct, order[:n], stats


def audit(root):
    from tokenizers import Tokenizer
    qt, mt = (Tokenizer.from_file(str(root / "models" / name / "tokenizer.json"))
              for name in (bs.QWEN, bs.MISTRAL))
    piece = lru_cache(None)(lambda i: qt.decode([i]))
    counts = defaultdict(Counter)

    def lengths(texts):
        return [len(x.ids) for x in mt.encode_batch_fast(texts, add_special_tokens=False)]

    for seed, ex, greedy, rows in examples(root, root / "stage_confirm_12919122"):
        text, ids, idx = ex["response_reason"], ex["reason"], ex["idx"]
        enc = qt.encode(text, add_special_tokens=False)
        require(enc.ids == ids, f"changed IDs at {seed}/{idx}")
        offsets = enc.offsets
        perm = bs.random_order(idx, len(ids), bs.RANDOM_SEED + seed)
        digit = [i for i in perm if not re.search("[0-9]", piece(ids[i]))]
        math = [i for i in digit if not any(c in OPERATORS for c in piece(ids[i]))]
        for arm, row in rows.items():
            order = greedy if arm.startswith("greedy") else digit if arm == PROTECTED else math
            n = row["qwen_deleted"]
            kept = qt.decode(bs.kept_ids(ids, order, n))
            require(len(kept) == row["reasoning_chars"] and kept + ex["response_answer"] == row["target"]
                    and lengths([kept])[0] == row["mistral_reasoning_tokens"], f"cut mismatch {seed}/{idx}/{arm}")
            stats = damage(text, offsets, order[:n])
            stats["number_sequence_changed"] = int(NUMBER.findall(text) != NUMBER.findall(kept))
            counts[f"s{seed}/{arm}"].update(stats)
            counts[arm].update(stats)

        dots = {m.start() for m in re.finditer(r"(?<=[0-9])\.(?=[0-9])", text)}
        locked = protected_positions(text, offsets, perm)
        variants = {"extra_dot": [i for i in math if dots.isdisjoint(range(*offsets[i]))],
                    "guarded_random": [i for i in perm if i not in locked]}
        for variant, order in variants.items():
            for pct, deleted, stats in replay(text, ids, order, rows, qt, lengths):
                require(stats["full"] == ex["full_count"], "full count mismatch")
                stats.update(damage(text, offsets, deleted))
                stats["old_locked"] = len(ids)-len(math)
                counts[f"{variant}_{pct}"].update(stats)
    return counts


if __name__ == "__main__":
    os.environ.setdefault("RAYON_NUM_THREADS", "6")
    print(json.dumps(audit(Path(sys.argv[1]).resolve()), indent=2, sort_keys=True))
