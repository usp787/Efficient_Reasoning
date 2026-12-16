"""Offline CPU checks with a tiny random Qwen2 model, no weights or GPU required."""
import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from bench_torch import reference, score


class PrefixTests(unittest.TestCase):
    def test_matches_independent_teacher_forcing(self):
        torch.manual_seed(23)
        torch.set_num_threads(1)
        config = Qwen2Config(vocab_size=101, hidden_size=48, intermediate_size=96,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             attn_implementation="sdpa")
        model = Qwen2ForCausalLM(config).eval()
        for p, n, a in [(1, 1, 1), (8, 4, 2), (7, 32, 9), (8, 33, 1), (3, 71, 6)]:
            def tokens(size):
                return torch.randint(0, config.vocab_size, (size,)).tolist()
            pre, reason, post = tokens(p), tokens(n), tokens(a)
            state = dict(pre=pre, reason=reason, post=post)
            seqs = [pre + reason[:j] + reason[j + 1:] + post for j in range(n)]
            expected = torch.tensor(reference(model, state, seqs), dtype=torch.double)
            for shared, tile in [(False, 32), (True, 1), (True, 16), (True, 32)]:
                with self.subTest(p=p, n=n, a=a, shared=shared, tile=tile):
                    got = torch.tensor(score(model, state, seqs, shared=shared, tile=tile), dtype=torch.double)
                    torch.testing.assert_close(got, expected, rtol=0, atol=3e-5)
                    self.assertEqual(got.argmax(), expected.argmax())


if __name__ == "__main__":
    unittest.main()
