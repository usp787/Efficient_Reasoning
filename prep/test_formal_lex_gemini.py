"""Offline unit tests for formal_lex_gemini lexical protection, UTF-8 safety, and paired contrasts."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_snapshots as bs
import formal_lex_gemini as flg


class FakeByteTokenizer:
    """Mimics Qwen-style digit splitting and optional multi-byte UTF-8 token splits."""
    def __init__(self, pieces):
        # pieces: list of bytes objects representing vocab
        self.id_to_bytes = list(pieces)
        self.bytes_to_id = {b: i for i, b in enumerate(pieces)}

    def encode_pieces(self, byte_list):
        ids = []
        for b in byte_list:
            if b not in self.bytes_to_id:
                self.bytes_to_id[b] = len(self.id_to_bytes)
                self.id_to_bytes.append(b)
            ids.append(self.bytes_to_id[b])
        return ids

    def decode(self, ids):
        return b"".join(self.id_to_bytes[i] for i in ids).decode("utf-8", errors="replace")


def qwen_like_split(text):
    """Split text into Qwen-like tokens: digits individually, words with leading space, punctuation separately."""
    import re
    parts = re.findall(r"\n+| ?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]|\s+", text)
    assert "".join(parts) == text
    return [p.encode("utf-8") for p in parts]


class TestFormalLexGemini(unittest.TestCase):
    def test_decimal_and_latex_atomic_protection(self):
        text = (
            "Let's carefully break down this word problem step-by-step so every part is clear:\n"
            "1. First we calculate 20% of the initial $2,000 balance in the account:\n"
            "\\[\n0.20 \\times 2000 = 400\n\\]\n"
            "2. Next we subtract 3.5 pounds from the starting 10 pounds of supplies:\n"
            "10 - 3.5 = 6.5\n"
            "- Finally note that tripling the combined allowance gives (20 + 10) * 3 = 90.\n"
        )
        raw_pieces = qwen_like_split(text)
        tok = FakeByteTokenizer(raw_pieces)
        ids = tok.encode_pieces(raw_pieces)
        ex = dict(idx=7, reason=ids, response_reason=text)

        order, tiers = flg.formal_lex_order(ex, tok.decode, seed=0)
        self.assertEqual(sorted(order), list(range(len(ids))))

        # Delete 50% of tokens: all decimals, operators, LaTeX commands, and digits must survive intact
        # with zero lexical collisions.
        m = len(ids) // 2
        kept = tok.decode(bs.kept_ids(ids, order, m))
        for must_have in ("20%", "2,000", "0.20", "\\times", "2000", "400", "3.5", "6.5", "(20 +", "10)", "90"):
            self.assertIn(must_have, kept, f"Missing {must_have!r} in:\n{kept}")
        for must_not in ("2,0000.20", "4003.5", "1010", "020"):
            self.assertNotIn(must_not, kept, f"Collision {must_not!r} in:\n{kept}")
        aud = flg.audit_pruned_text(text, kept)
        self.assertEqual(aud["dec_matched"], aud["dec_total"])
        self.assertEqual(aud["new_lead_zero"], 0)
        self.assertEqual(aud["eq_matched"], aud["eq_total"])

    def test_list_header_and_prose_hyphen_not_tier3(self):
        text = "1. Step-by-step calculation:\n- First item: 4 + 5 = 9\n2. Final answer."
        raw_pieces = qwen_like_split(text)
        tok = FakeByteTokenizer(raw_pieces)
        ids = tok.encode_pieces(raw_pieces)
        tiers, _, _ = flg.assign_tiers(ids, text, tok.decode)
        # List number "1" and "." at index 0,1 should NOT be Tier 3
        self.assertEqual(tiers[0], 0)
        self.assertEqual(tiers[1], 0)
        # Prose hyphen in "Step-by-step" should NOT be Tier 3
        spans, _ = flg.token_char_spans(ids, text, tok.decode)
        for i, (s, e) in enumerate(spans):
            if text[s:e] == "-" and s > 0 and text[s - 1].isalpha():
                self.assertEqual(tiers[i], 0)
            if text[s:e] == "-" and s == text.index("\n-") + 1:
                self.assertEqual(tiers[i], 0)

    def test_non_collision_separator_prevents_number_fusion(self):
        text = "There are 2000 apples and 2 oranges and 15 pears."
        raw_pieces = qwen_like_split(text)
        tok = FakeByteTokenizer(raw_pieces)
        ids = tok.encode_pieces(raw_pieces)
        ex = dict(idx=42, reason=ids, response_reason=text)
        order, tiers = flg.formal_lex_order(ex, tok.decode, seed=0)
        # Delete ALL Tier 0 tokens: 2000, 2, 15 must NOT fuse into 20002 or 215!
        n_t0 = tiers.count(0)
        kept = tok.decode(bs.kept_ids(ids, order, n_t0))
        self.assertNotIn("20002", kept)
        self.assertNotIn("215", kept)
        self.assertIn("2000", kept)
        self.assertIn("15", kept)
        self.assertEqual(flg.digits_only(kept), "2000215")

    def test_split_utf8_multibyte_char_never_corrupted(self):
        # Simulate '×' (b'\xc3\x97') and '—' (b'\xe2\x80\x94') split across separate byte tokens.
        text = "Wait—calculate 4 × 5 = 20 now."
        pieces = [
            b"Wait", b"\xe2", b"\x80", b"\x94", b"calculate", b" ", b"4", b" ",
            b"\xc3", b"\x97", b" ", b"5", b" ", b"=", b" ", b"2", b"0", b" now", b"."
        ]
        tok = FakeByteTokenizer(pieces)
        ids = tok.encode_pieces(pieces)
        ex = dict(idx=3, reason=ids, response_reason=text)
        order, tiers = flg.formal_lex_order(ex, tok.decode, seed=1)
        # Both bytes of '×' must be Tier 3; all three bytes of '—' must be Tier 0 and adjacent in order.
        self.assertEqual(tiers[8], 3)
        self.assertEqual(tiers[9], 3)
        self.assertEqual([tiers[1], tiers[2], tiers[3]], [0, 0, 0])
        pos_dash = sorted(order.index(i) for i in (1, 2, 3))
        self.assertEqual(pos_dash, [pos_dash[0], pos_dash[0] + 1, pos_dash[0] + 2])
        # After deleting all Tier-0 tokens, '4 × 5 = 20' survives with zero replacement chars.
        kept = tok.decode(bs.kept_ids(ids, order, tiers.count(0)))
        self.assertNotIn("\ufffd", kept)
        self.assertIn("×", kept)
        self.assertIn("20", kept)

    def test_latex_text_prose_not_protected(self):
        text = "\\[ \\text{Weekly Earnings} = 2 \\times 5 = 10 \\]"
        raw_pieces = qwen_like_split(text)
        tok = FakeByteTokenizer(raw_pieces)
        ids = tok.encode_pieces(raw_pieces)
        tiers, _, _ = flg.assign_tiers(ids, text, tok.decode)
        spans, _ = flg.token_char_spans(ids, text, tok.decode)
        for i, (s, e) in enumerate(spans):
            if text[s:e].strip() in ("Weekly", "Earnings"):
                self.assertEqual(tiers[i], 0)

    def test_paired_contrasts_shape_and_determinism(self):
        correct, lengths = {}, {}
        n = 50
        for s in flg.SEEDS:
            for p in flg.LEVELS:
                for arm, base_acc, base_len in (("greedy", 25, 200), ("math_random", 20, 160), (flg.ARM_PREFIX, 26, 195)):
                    lbl = flg.eval_label(f"{arm}_{p}", s)
                    correct[lbl] = [1 if i < base_acc + s else 0 for i in range(n)]
                    lengths[lbl] = [base_len + (i % 10) for i in range(n)]
        r1 = flg.paired_contrasts(correct, lengths, draws=500)
        r2 = flg.paired_contrasts(correct, lengths, draws=500)
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1["primary_3seed"]["formal_lex_gemini_50:greedy_50"]["estimate"], 2.0)
        self.assertAlmostEqual(r1["primary_3seed"]["formal_lex_gemini_50:math_random_50"]["estimate"], 12.0)
        self.assertAlmostEqual(r1["token_gaps"]["formal_lex_gemini_50:greedy_50"]["estimate"], -5.0)


if __name__ == "__main__":
    unittest.main()
