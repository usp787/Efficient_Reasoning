"""Offline CPU checks for eval_student.py: the prompt matches training, grading rules, the lenient and repetition
checks, the paired bootstrap and the comparison report. vLLM is not needed. With ER_ROOT set to the project root,
the authors' grader, the dev split and the real Mistral prompt are checked too."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import eval_student as es
import train_sft as ts
from test_train_sft import toy_row, toy_tokenizer


def fake_parse(dataset, text):
    if '{"answer": "' not in text:
        return "", "", "", False
    i = text.rindex('{"answer": "')
    return text[i + 12:].split('"')[0], text[:i], text[i:], True


def fake_match(dataset, pred, gold):
    if pred == "boom":
        raise RuntimeError("grader failure")
    return pred == gold


class PromptTests(unittest.TestCase):
    def test_prompt_is_the_masked_part_of_the_training_text(self):
        tok = toy_tokenizer()
        row = toy_row(tok, 4, "4 + 2 = 6.\n\n{\"answer\": \"6\"}")
        ids, labels = ts.encode(tok, row)
        p = es.prompt_ids(tok, row["question"])
        self.assertEqual(p, ids[:sum(x == -100 for x in labels)])
        self.assertEqual(p.count(tok.bos_token_id), 1)


class GradeTests(unittest.TestCase):
    def grade(self, text, finish="stop", gold="18"):
        return es.grade(text, finish, gold, fake_parse, fake_match)

    def test_rules(self):
        g = self.grade('9 + 9 = 18.\n\n{"answer": "18"}')
        self.assertTrue(g["parsed"] and g["matched"] and g["correct"] and g["lenient"])
        g = self.grade('{"answer": "18"} and then more and more', finish="length")
        self.assertTrue(g["matched"] and g["truncated"])
        self.assertFalse(g["correct"])
        g = self.grade("The answer is 18.")
        self.assertFalse(g["parsed"] or g["correct"])
        self.assertIsNone(g["answer"])
        self.assertTrue(g["lenient"])  # the audit catches the formatting failure
        g = self.grade('{"answer": "boom"}')
        self.assertFalse(g["correct"])
        self.assertIn("grader failure", g["error"])

    def test_lenient(self):
        self.assertTrue(es.lenient_correct("so 1,234 apples", "1234"))
        self.assertTrue(es.lenient_correct("pays $3.50 each, total -7", "-7"))
        self.assertTrue(es.lenient_correct("3.50", "3.5"))
        self.assertFalse(es.lenient_correct("18 then 19", "18"))
        self.assertFalse(es.lenient_correct("no numbers", "18"))
        self.assertEqual(es.last_number('x 12,000, then {"answer": "12000"}.'), "12000")

    def test_decode_mismatch_allows_one_leading_space(self):
        self.assertFalse(es.decode_mismatch("Each pet", " Each pet"))  # what every Stage A output looked like
        self.assertFalse(es.decode_mismatch("Each pet", "Each pet"))
        self.assertTrue(es.decode_mismatch("Each pet", "  Each pet"))
        self.assertTrue(es.decode_mismatch("Each pet", " Each pet "))
        self.assertTrue(es.decode_mismatch("Each pat", " Each pet"))

    def test_repetition_flag(self):
        block = list(range(16))
        self.assertTrue(es.repeated([99] + block * 3))
        self.assertFalse(es.repeated(block * 2 + [99]))
        self.assertFalse(es.repeated(block[:10]))

    def test_summary_counts(self):
        rows = []
        for text, finish in (('{"answer": "18"}', "stop"), ('{"answer": "18"}', "length"), ("18", "stop"),
                             ('{"answer": "17"}', "stop")):
            rows.append(dict(n_tokens=len(text), repeated=False, decode_mismatch=False,
                             **self.grade(text, finish)))
        s = es.summarize(rows)
        self.assertEqual((s["n"], s["correct"], s["parsed"], s["truncated"]), (4, 1, 3, 1))
        self.assertEqual((s["matched_but_truncated"], s["lenient_correct"], s["lenient_not_strict"]), (1, 3, 2))
        self.assertEqual(s["accuracy"], 0.25)


class CompareTests(unittest.TestCase):
    def test_bootstrap(self):
        a = {i: True for i in range(50)}
        b = {i: i < 20 for i in range(50)}
        r = es.bootstrap(a, b, "a:b", boot=2000)
        self.assertAlmostEqual(r["diff"], 0.6)
        self.assertEqual((r["a_only"], r["b_only"]), (30, 0))
        self.assertLess(r["lo"], 0.6)
        self.assertGreater(r["hi"], 0.6)
        self.assertGreater(r["lo"], 0.3)
        self.assertEqual(r, es.bootstrap(a, b, "a:b", boot=2000))
        same = es.bootstrap(a, a, "a:a", boot=500)
        self.assertEqual((same["diff"], same["lo"], same["hi"]), (0, 0, 0))
        with self.assertRaises(ValueError):
            es.bootstrap(a, {i: True for i in range(49)}, "x")

    def test_compare_report_and_gate(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for label, right in (("full", range(0, 80)), ("answer", range(0, 40)), ("untouched", range(30, 60))):
                rows = [dict(idx=i, correct=i in right, n_tokens=10) for i in range(100)]
                (d / f"{label}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                (d / f"{label}.summary.json").write_text(json.dumps(dict(
                    n=100, accuracy=len(right) / 100, parse_rate=1.0, truncated=0, repeated=0,
                    lenient_correct=len(right), lenient_not_strict=0, output_tokens=dict(mean=10))))
            out = d / "compare.json"
            es.compare(d, out, ["full:answer", "full:untouched", "answer:untouched"], ["full:answer", "full:untouched"])
            res = json.loads(out.read_text())
            self.assertEqual(res["verdict"], "PASS")
            self.assertAlmostEqual(res["pairs"]["full:answer"]["diff"], 0.4)
            es.compare(d, out, ["answer:untouched"], ["answer:untouched"])
            self.assertEqual(json.loads(out.read_text())["verdict"], "FAIL")

    def test_compare_preserves_unicode_line_separators(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for label, right in (("full", range(0, 80)), ("untouched", range(0, 40))):
                rows = [dict(idx=i, correct=i in right, text="step 1\u2028step 2\u2029\u0085", n_tokens=10)
                        for i in range(100)]
                (d / f"{label}.jsonl").write_text(
                    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
                (d / f"{label}.summary.json").write_text(json.dumps(dict(
                    n=100, accuracy=len(right) / 100, parse_rate=1.0, truncated=0, repeated=0,
                    lenient_correct=len(right), lenient_not_strict=0, output_tokens=dict(mean=10))))
            out = d / "compare.json"
            es.compare(d, out, ["full:untouched"], ["full:untouched"])
            res = json.loads(out.read_text())
            self.assertEqual(res["verdict"], "PASS")
            self.assertAlmostEqual(res["pairs"]["full:untouched"]["diff"], 0.4)


@unittest.skipUnless(os.environ.get("ER_ROOT"), "set ER_ROOT to check the authors' grader, the dev split and the real prompt")
class ProjectTests(unittest.TestCase):
    root = Path(os.environ.get("ER_ROOT", "."))

    def test_authors_grader_on_clear_cases(self):
        parse, match = es.load_grader(self.root)
        g = lambda text, finish="stop": es.grade(text, finish, "18", parse, match)
        self.assertTrue(g('9 + 9 = 18.\n\n{"answer": "18"}')["correct"])
        self.assertTrue(g('9 + 9 = 18.\n\n{"answer": 18}')["correct"])
        self.assertFalse(g('{"answer": "17"}')["correct"])
        self.assertTrue(g('{"answer": "17"}')["parsed"])
        self.assertFalse(g("The answer is 18.")["parsed"])
        self.assertFalse(g('{"answer": "18"}', finish="length")["correct"])

    def test_dev_split(self):
        dev = es.load_dev(self.root)
        self.assertEqual(len(dev), 500)
        self.assertEqual(len({r["qhash"] for r in dev}), 500)
        self.assertTrue(all(r["gold"] for r in dev))

    def test_real_prompt(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(self.root / ts.MODEL)
        q = es.load_dev(self.root)[0]["question"]
        p = es.prompt_ids(tok, q)
        self.assertEqual(p[0], tok.bos_token_id)
        self.assertEqual(tok.convert_ids_to_tokens(p[-1]), "[/INST]")
        row = toy_row(tok, 0, '{"answer": "1"}', question=q)
        ids, labels = ts.encode(tok, row)
        self.assertEqual(p, ids[:sum(x == -100 for x in labels)])


if __name__ == "__main__":
    unittest.main()
