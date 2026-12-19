"""Offline CPU checks for build_snapshots.py: count targets, nearest cuts, random orders, input checks, conditions,
and the straddle/trim logic on a tiny BPE tokenizer with Mistral's assistant-turn rendering."""
import json
import tempfile
import unittest
from fractions import Fraction
from math import floor
from pathlib import Path

import build_snapshots as bs
from bench_prune import fingerprint

PIECES = ["Let", " us", " add", " 2", " and", " 3", ".", " So", " 5", ".\n\n"]  # toy Qwen vocabulary, id = index
ANSWER = '{"answer": 5}'


def decode(ids):
    return "".join(PIECES[i] for i in ids)


def decode_many(batch):
    return [decode(ids) for ids in batch]


def count_many(texts):  # toy Mistral length: whitespace-separated words, so deleting " " merges two words
    return [len(t.split()) for t in texts]


def example(idx, order):
    reason = list(range(len(PIECES)))
    return dict(key=f"i{idx}", idx=idx, shard=0, question=f"q{idx}?", gold="5", n=len(reason), reason=reason,
                order=order, response_reason=decode(reason), response_answer=ANSWER)


def fake_stats(question, reasoning, answer):
    return dict(supervised_tokens=len((reasoning + answer).split()) + 1, straddle=False,
                trimmed_leading=reasoning != reasoning.lstrip())


class ArithmeticTests(unittest.TestCase):
    def test_floor_pct_is_exact(self):
        self.assertEqual(int(90 * 0.7), 62)  # why floats are not used: 0.7 is stored as 0.69999...
        self.assertEqual(bs.floor_pct(90, 70), 63)
        for n in range(1, 600):
            for p in bs.PCTS:
                self.assertEqual(bs.floor_pct(n, p), floor(Fraction(n * p, 100)))

    def test_nearest_prefers_exact_then_fewer_deletions(self):
        counts = [10, 9, 9, 7, 8, 5]  # not monotone, as Mistral retokenization can be
        self.assertEqual(bs.nearest(counts, 8), 4)
        self.assertEqual(bs.nearest(counts, 6), 3)  # 7 and 5 are both one away
        self.assertEqual(bs.nearest(counts, 9), 1)
        self.assertEqual(bs.nearest(counts, 0), 5)

    def test_random_order_is_fixed_by_index(self):
        self.assertEqual(bs.random_order(0, 12), [10, 3, 6, 8, 11, 7, 9, 4, 1, 2, 0, 5])
        self.assertEqual(bs.random_order(704, 8), [0, 6, 3, 4, 7, 2, 1, 5])
        self.assertNotEqual(bs.random_order(1, 12), bs.random_order(0, 12))
        self.assertEqual(sorted(bs.random_order(3, 300)), list(range(300)))

    def test_kept_ids_keep_original_order(self):
        self.assertEqual(bs.kept_ids([10, 11, 12, 13], [2, 0, 3, 1], 2), [11, 13])
        self.assertEqual(bs.kept_ids([10, 11], [1, 0], 2), [])


class BuildTests(unittest.TestCase):
    def build(self, exs):
        return bs.build(exs, decode, decode_many, count_many, fake_stats, lambda q, t: [])

    def test_conditions_targets_and_matching(self):
        tail_first = list(range(len(PIECES)))[::-1]
        exs = [example(1, tail_first), example(2, bs.random_order(99, len(PIECES)))]
        rows, selection = self.build(exs)
        self.assertEqual(set(rows), set(bs.CONDITIONS))
        for i, ex in enumerate(exs):
            full = rows["full"][i]
            self.assertEqual(full["target"], ex["response_reason"] + ANSWER)
            self.assertEqual(full["mistral_reasoning_tokens"], count_many([ex["response_reason"]])[0])
            self.assertEqual(rows["answer"][i]["target"], ANSWER)
            self.assertEqual(rows["answer"][i]["qwen_deleted"], ex["n"])
            for p in bs.PCTS:
                g, r = rows[f"greedy_{p}"][i], rows[f"random_{p}"][i]
                self.assertTrue(g["target"].endswith(ANSWER) and r["target"].endswith(ANSWER))
                self.assertEqual(g["matched_to"], bs.floor_pct(full["mistral_reasoning_tokens"], p))
                self.assertEqual(g["count_error"], g["mistral_reasoning_tokens"] - g["matched_to"])
                self.assertEqual(r["matched_to"], g["mistral_reasoning_tokens"])
                lv = selection[i]["levels"][str(p)]
                self.assertEqual((g["qwen_deleted"], r["qwen_deleted"]), (lv["greedy_m"], lv["random_m"]))
        # Deleting from the end: 8 words, target floor(8 * 0.7) = 5, first reached after 5 deletions.
        g70 = rows["greedy_70"][0]
        self.assertEqual((g70["mistral_full_tokens"], g70["matched_to"]), (8, 5))
        self.assertEqual((g70["mistral_reasoning_tokens"], g70["qwen_deleted"]), (5, 5))
        self.assertEqual(g70["target"], "Let us add 2 and" + ANSWER)

    def test_cuts_are_nested_when_counts_fall(self):
        exs = [example(3, bs.random_order(7, len(PIECES)))]
        _, selection = self.build(exs)
        lv = selection[0]["levels"]
        for kind in ("greedy_m", "random_m"):
            ms = [lv[str(p)][kind] for p in bs.PCTS]
            self.assertEqual(ms, sorted(ms))

    def test_outputs_are_deterministic(self):
        exs = [example(4, bs.random_order(5, len(PIECES)))]
        a = bs.outputs(*self.build(exs), bs.summarize(*self.build(exs)), {"x": 1})
        b = bs.outputs(*self.build(exs), bs.summarize(*self.build(exs)), {"x": 1})
        self.assertEqual(a, b)
        self.assertEqual(sorted(a), sorted([f"conditions/{c}.jsonl" for c in bs.CONDITIONS]
                                           + ["selection.jsonl", "summary.json"]))


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.n_examples, bs.N_EXAMPLES = bs.N_EXAMPLES, 2

    def tearDown(self):
        bs.N_EXAMPLES = self.n_examples

    def write_run(self, d, tamper=None, ensure_ascii=True):
        exs = [example(1, list(range(len(PIECES)))[::-1]), example(2, bs.random_order(1, len(PIECES)))]
        states = dict(states=[dict(key=e["key"], idx=e["idx"], n=e["n"], reason=e["reason"], pre=[0], post=[1],
                                   shard=0) for e in exs], levels=list(bs.PILOT_LEVELS))
        states["sha256"] = fingerprint(states)
        lines = []
        for e in exs:
            n = e["n"]
            levels = [dict(keep_ratio=k, reasoning=decode(bs.kept_ids(e["reason"], e["order"], n - int(n * k))))
                      for k in bs.PILOT_LEVELS]
            lines.append(dict(key=e["key"], idx=e["idx"], shard=0, question=e["question"], gold="5", n=n,
                              response_reason=e["response_reason"], response_answer=ANSWER,
                              deletion_order=e["order"], levels=levels))
        if tamper:
            tamper(states, lines)
        (d / "states.json").write_text(json.dumps(states), encoding="utf-8")
        (d / "snapshots.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=ensure_ascii) + "\n" for x in lines), encoding="utf-8")

    def load(self, tamper=None, ensure_ascii=True):
        with tempfile.TemporaryDirectory() as t:
            self.write_run(Path(t), tamper, ensure_ascii=ensure_ascii)
            return bs.load_examples(Path(t), decode)

    def test_loads_consistent_run(self):
        exs, _ = self.load()
        self.assertEqual([e["key"] for e in exs], ["i1", "i2"])

    def test_loads_unicode_line_separators(self):
        q = "Line 1.\u2028Line 2.\u2029Line 3.\u0085"
        def add_sep(states, lines):
            lines[0]["question"] = q
        exs, _ = self.load(add_sep, ensure_ascii=False)
        self.assertEqual(exs[0]["question"], q)

    def test_rejects_changed_states(self):
        def tamper(states, lines):
            states["states"][0]["reason"][0] = 1
        with self.assertRaisesRegex(ValueError, "changed after freeze"):
            self.load(tamper)

    def test_rejects_bad_order(self):
        def tamper(states, lines):
            lines[0]["deletion_order"][0] = lines[0]["deletion_order"][1]
        with self.assertRaisesRegex(ValueError, "permutation"):
            self.load(tamper)

    def test_rejects_snapshot_that_does_not_reproduce(self):
        def tamper(states, lines):
            lines[1]["levels"][4]["reasoning"] += "!"
        with self.assertRaisesRegex(ValueError, "differs from the pilot export"):
            self.load(tamper)

    def test_rejects_missing_example(self):
        def tamper(states, lines):
            del lines[1]
        with self.assertRaisesRegex(ValueError, "exactly the frozen"):
            self.load(tamper)


class RenderTests(unittest.TestCase):
    """A one-word BPE (no pre-tokenizer) whose only merge is "x{", so a token can cross the answer boundary."""

    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast
        text = bs.GSM8K_SYSTEM + "[INST] [/INST]\n abcxyq?{}\"answer:5 "
        vocab = {c: i for i, c in enumerate(sorted(set(text)))}
        vocab["x{"] = len(vocab)
        tk = Tokenizer(models.BPE(vocab=vocab, merges=[("x", "{")]))
        tk.add_special_tokens(["<s>", "</s>"])
        cls.tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>")
        cls.tok.chat_template = ("{{ bos_token }}{% for m in messages %}{% if m['role'] == 'user' %}"
                                 "{{ '[INST] ' + m['content'] + '[/INST]' }}{% else %}"
                                 "{{ ' ' + m['content']|trim + eos_token }}{% endif %}{% endfor %}")

    def stats(self, reasoning, answer='{"answer": 5}'):
        return bs.render_stats(self.tok, "q?", reasoning, answer)

    def test_token_across_boundary_is_flagged(self):
        self.assertTrue(self.stats("abc x")["straddle"])
        self.assertFalse(self.stats("abc x\n")["straddle"])
        self.assertFalse(self.stats("abc x", answer="5")["straddle"])  # no merge exists for "x5"

    def test_trim_shifts_the_boundary(self):
        s = self.stats("  \nabc x")
        self.assertTrue(s["straddle"])
        self.assertTrue(s["trimmed_leading"])
        self.assertFalse(self.stats("abc x\n")["trimmed_leading"])

    def test_answer_only_has_no_boundary(self):
        s = self.stats("")
        self.assertFalse(s["straddle"])
        self.assertEqual(s["supervised_tokens"], len(' {"answer": 5}') + 1)  # one token per character, plus eos
        self.assertFalse(self.stats("  ")["straddle"])

    def test_supervised_tokens_count_the_merge(self):
        self.assertEqual(self.stats("abc x")["supervised_tokens"], len(' abc x{"answer": 5}') - 1 + 1)


if __name__ == "__main__":
    unittest.main()
