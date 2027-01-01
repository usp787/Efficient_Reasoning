"""Offline checks for domain choice, answer boundaries and the teacher eligibility rule."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import long_pilot as p


def examples(n):
    return [dict(key=i, samples=[dict(correct=i<n,think=10,final=3,n=14,well_formed=True,
                                      answer="1",finish="stop",repeated=False)]*2) for i in range(192)]


class Protocol(unittest.TestCase):
    def test_qualification(self):
        self.assertTrue(p.qualify(examples(170),examples(130))["qualified"])
        self.assertFalse(p.qualify(examples(130),examples(170))["qualified"])
        self.assertFalse(p.qualify(examples(130),examples(130))["qualified"])
        self.assertFalse(p.qualify(examples(132),examples(130))["qualified"])
        with self.assertRaises(ValueError):
            p.qualify(examples(155),list(reversed(examples(120))))

    def test_overlap(self):
        a,b = examples(100),examples(95)
        for row in b:
            row["samples"][0]["correct"] = row["key"] >= 97
        self.assertFalse(p.qualify(a,b)["qualified"])

    def test_route(self):
        for n, expected in [(180,"math"),(150,"gsm")]:
            with patch.object(p,"outcomes",side_effect=[examples(120),examples(n)]), patch.object(p,"save") as save:
                p.route()
                self.assertEqual(save.call_args.args[1]["domain"], expected)

    def test_boxes(self):
        self.assertEqual(p.box(r"Answer \boxed{\frac{1}{2}}."),r"\frac{1}{2}")
        self.assertIsNone(p.box(r"\boxed{1} or \boxed{2}"))
        self.assertIsNone(p.box(r"\boxed{3"))
        self.assertIsNone(p.box("42"))

    def test_phase_boundaries(self):
        for role in p.STUDENTS:
            if not p.model_path(role).exists():
                self.skipTest("needs the pinned tokenizers")
            tok=p.tokenizer(role)
            p.prompt(tok,"What is 2 + 3?")
            def grade(text, finish="stop"):
                ids=tok.encode(text,add_special_tokens=False)+[tok.eos_token_id]
                return p.score(tok,ids,finish,"5")["correct"]
            self.assertTrue(grade(r"Think \boxed{4}</think>So \boxed{5}"))
            self.assertFalse(grade(r"Think \boxed{5}</think>So \boxed{4}"))
            self.assertFalse(grade(r"\boxed{5}"))
            self.assertFalse(grade(r"x</think>\boxed{5}", "length"))


if __name__=="__main__":
    unittest.main(verbosity=2)
