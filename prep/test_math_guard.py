import unittest

from audit_math import damage
from math_guard import COMMAND, NUMBER, protected_positions


def chars(text):
    return [(i, i + 1) for i in range(len(text))]


class GuardTests(unittest.TestCase):
    def test_original_position_counts(self):
        text = "0.2 0.2 0.2 0.2"
        stats = damage(text, chars(text), [1, 4, 5, 6, 8])
        self.assertEqual(stats["decimals"], 4)
        self.assertEqual(stats["0.2_to_02"], 1)
        self.assertEqual(stats["partial"], 2)
        self.assertEqual(stats["removed_whole"], 1)

    def test_every_prefix_and_two_orders(self):
        text = r"1. Step 2 costs $1,234.50 at 12:30. 5 / 8 = 0.625 and 0.2 \times apples"
        for order in [list(range(len(text))), list(reversed(range(len(text))))]:
            locked = protected_positions(text, chars(text), order)
            self.assertNotIn(text.index("costs") + 2, locked)
            remaining = list(text)
            for i in order:
                if i not in locked:
                    remaining[i] = ""
                self.assertEqual(NUMBER.findall("".join(remaining)), NUMBER.findall(text))
                self.assertEqual(COMMAND.findall("".join(remaining)), [r"\times"])

    def test_no_accidental_fusion(self):
        for text in ["3 and 5", "1. 2", "3, 10", "1..2", "1.2   3.4"]:
            lock = protected_positions(text, chars(text), range(len(text)))
            self.assertEqual(NUMBER.findall("".join(text[i] for i in sorted(lock))), NUMBER.findall(text))

    def test_fraction_and_overlapping_tokens(self):
        text = r"\frac{16}{4v_s} ÷ 0.2"
        pos = text.index("÷")
        offsets = chars(text)
        offsets.insert(pos, (pos, pos + 1))
        lock = protected_positions(text, offsets, range(len(offsets)))
        self.assertTrue({pos, pos + 1} <= lock)
        self.assertTrue(set(range(len(r"\frac{16}{4v_s}"))) <= lock)
        self.assertIn(text.rindex(".") + 1, lock)

    def test_gap_choice_and_missing_offset(self):
        text = "3 or 5"
        offsets = [(0, 1), (1, 4), (4, 5), (5, 6)]
        self.assertEqual(protected_positions(text, offsets, [1, 0, 3, 2]), {0, 2, 3})
        with self.assertRaises(ValueError):
            protected_positions(text, offsets[:-1], range(3))


if __name__ == "__main__":
    unittest.main()
