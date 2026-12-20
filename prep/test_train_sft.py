"""Offline CPU checks for train_sft.py: input checks, labels, update plan, learning-rate schedule, the loss and
gradient of one accumulated update, gradient clipping and the bf16 checkpoint layout. A tiny random Mistral and a
character-level tokenizer with a Mistral-like template stand in for the real ones. With ER_ROOT set to the project
root, the labels are also checked with the real Mistral tokenizer."""
import contextlib
import json
import math
import os
import string
import tempfile
import unittest
from pathlib import Path

import train_sft as ts
from chat_format import GSM8K_SYSTEM, build_messages

# Mistral-7B-Instruct-v0.3's logic in brief: the system message goes into the last user turn, the assistant turn is
# rendered as " " + content|trim + eos.
TOY_TEMPLATE = (
    "{{ bos_token }}{% if messages[0]['role'] == 'system' %}{% set system = messages[0]['content'] %}"
    "{% set msgs = messages[1:] %}{% else %}{% set msgs = messages %}{% endif %}"
    "{% for m in msgs %}{% if m['role'] == 'user' %}"
    "{% if loop.last and system is defined %}{{ '[INST] ' + system + '\\n\\n' + m['content'] + '[/INST]' }}"
    "{% else %}{{ '[INST] ' + m['content'] + '[/INST]' }}{% endif %}"
    "{% else %}{{ ' ' + m['content']|trim + eos_token }}{% endif %}{% endfor %}")


def toy_tokenizer():
    """One token per character, plus the single merge "x{" so that a token can cross the answer boundary."""
    from tokenizers import Tokenizer, decoders, models
    from transformers import PreTrainedTokenizerFast
    chars = sorted(set(string.printable) | set(GSM8K_SYSTEM))
    vocab = {c: i for i, c in enumerate(chars)}
    vocab["x{"] = len(vocab)
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[("x", "{")]))
    tk.decoder = decoders.Fuse()
    tk.add_special_tokens(["<s>", "</s>"])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>")
    tok.chat_template = TOY_TEMPLATE
    return tok


def supervised_count(tok, question, target):
    """Independent of train_sft: tokens of the rendered training text after the rendered prompt."""
    prompt = tok.apply_chat_template(build_messages("mistral", GSM8K_SYSTEM, question), tokenize=False,
                                     add_generation_prompt=True)
    full = tok.apply_chat_template(build_messages("mistral", GSM8K_SYSTEM, question, target), tokenize=False)
    return len(tok(full, add_special_tokens=False)["input_ids"]) - len(tok(prompt, add_special_tokens=False)["input_ids"])


def toy_row(tok, idx, target, condition="full", question=None):
    question = question or f"What is {idx} plus 2?"
    return dict(key=f"i{idx}", idx=idx, condition=condition, question=question, target=target,
                supervised_tokens=supervised_count(tok, question, target), boundary_problems=[])


class InputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = toy_tokenizer()

    def write(self, rows, ensure_ascii=True):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = Path(d.name) / "c.jsonl"
        p.write_text("".join(json.dumps(r, ensure_ascii=ensure_ascii) + "\n" for r in rows), encoding="utf-8")
        return p

    def test_rows_come_back_in_index_order(self):
        rows = [toy_row(self.tok, i, f"{i} + 2 = {i + 2}.\n\n{{\"answer\": \"{i + 2}\"}}") for i in (5, 1, 3)]
        self.assertEqual([r["idx"] for r in ts.load_rows(self.write(rows), n=3)], [1, 3, 5])

    def test_load_rows_preserves_unicode_line_separators(self):
        q = "Part 1.\u2028Part 2.\u2029Part 3.\u0085"
        row = dict(toy_row(self.tok, 899, '{"answer": "12"}'), question=q)
        loaded = ts.load_rows(self.write([row], ensure_ascii=False), n=1)
        self.assertEqual(loaded[0]["question"], q)

    def test_rejections(self):
        good = [toy_row(self.tok, i, '{"answer": "1"}') for i in range(3)]
        with self.assertRaises(ValueError):
            ts.load_rows(self.write(good[:2]), n=3)
        with self.assertRaises(ValueError):
            ts.load_rows(self.write(good[:2] + [dict(good[2], key="i0")]), n=3)
        with self.assertRaises(ValueError):
            ts.load_rows(self.write(good[:2] + [dict(good[2], condition="answer")]), n=3)
        with self.assertRaises(ValueError):
            ts.load_rows(self.write(good[:2] + [dict(good[2], boundary_problems=["x"])]), n=3)

    def test_labels_mask_the_prompt_and_keep_eos(self):
        row = toy_row(self.tok, 7, "  7 + 2 = 9.\n\n{\"answer\": \"9\"}")  # leading spaces are trimmed by the template
        ids, labels = ts.encode(self.tok, row)
        n_prompt = sum(x == -100 for x in labels)
        self.assertEqual(labels[:n_prompt], [-100] * n_prompt)
        self.assertEqual(labels[n_prompt:], ids[n_prompt:])
        self.assertEqual(ids[-1], self.tok.eos_token_id)
        self.assertEqual(self.tok.decode(ids[n_prompt:], skip_special_tokens=True), " " + row["target"].strip())
        self.assertEqual(len(ids) - n_prompt, len(" " + row["target"].strip()) + 1)

    def test_merge_across_the_boundary_is_counted(self):
        row = toy_row(self.tok, 1, 'so x{"answer": "3"}')
        ids, labels = ts.encode(self.tok, row)
        self.assertEqual(sum(x != -100 for x in labels), len(' so x{"answer": "3"}') - 1 + 1)

    def test_answer_only_is_supervised(self):
        ids, labels = ts.encode(self.tok, toy_row(self.tok, 2, '{"answer": "4"}', condition="answer"))
        self.assertEqual(sum(x != -100 for x in labels), len(' {"answer": "4"}') + 1)

    def test_wrong_recorded_count_is_rejected(self):
        row = toy_row(self.tok, 3, '{"answer": "5"}')
        with self.assertRaises(ValueError):
            ts.encode(self.tok, dict(row, supervised_tokens=row["supervised_tokens"] + 1))


class PlanTests(unittest.TestCase):
    keys = [f"i{i}" for i in range(256)]

    def test_shape_and_epoch_ends(self):
        updates, ends = ts.update_plan(self.keys, 5, 28, seed=0)
        self.assertEqual([len(u) for u in updates], [28] * 45 + [20])
        self.assertEqual(ends, {1: 10, 2: 19, 3: 28, 4: 37, 5: 46})
        stream = [k for u in updates for k in u]
        for e in range(5):
            self.assertEqual(sorted(stream[256 * e:256 * (e + 1)]), sorted(self.keys))
        for e, u in ends.items():  # the first update at which e whole epochs have been seen
            self.assertGreaterEqual(28 * u, 256 * e)
            self.assertLess(28 * (u - 1), 256 * e)

    def test_scaling_sizes(self):
        """scale_sft.slurm's sizes: (updates, last update's size, epoch ends, warm-up updates)."""
        expect = {1024: (183, 24, {1: 37, 2: 74, 3: 110, 4: 147, 5: 183}, 19),
                  2048: (366, 20, {1: 74, 2: 147, 3: 220, 4: 293, 5: 366}, 37),
                  4096: (732, 12, {1: 147, 2: 293, 3: 439, 4: 586, 5: 732}, 74),
                  6659: (1190, 3, {1: 238, 2: 476, 3: 714, 4: 952, 5: 1190}, 119)}
        for n, (total, last, ends, warmup) in expect.items():
            keys = [f"i{i}" for i in range(n)]
            updates, got_ends = ts.update_plan(keys, 5, 28, seed=0)
            self.assertEqual((len(updates), len(updates[-1]), got_ends), (total, last, ends))
            self.assertTrue(all(len(u) == 28 for u in updates[:-1]))
            self.assertEqual(ts.warmup_updates(total, 0.1), warmup)

    def test_examples_argument_reaches_load_rows(self):
        tok = toy_tokenizer()
        rows = [toy_row(tok, i, '{"answer": "1"}') for i in range(3)]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in rows))
            out = Path(d) / "run"
            with self.assertRaisesRegex(ValueError, "expected 256 distinct examples"):  # the default is the pilot's
                ts.main([d, str(p), str(out)])
            from unittest import mock
            from transformers import AutoTokenizer
            with mock.patch.object(AutoTokenizer, "from_pretrained", side_effect=RuntimeError("tokenizer reached")):
                with self.assertRaisesRegex(RuntimeError, "tokenizer reached"):  # the count check passed
                    ts.main([d, str(p), str(out), "--examples", "3"])
            self.assertFalse(out.with_name("run.partial").exists())

    def test_order_depends_only_on_keys_seed_and_epoch(self):
        a, _ = ts.update_plan(self.keys, 5, 28, seed=0)
        self.assertEqual(a, ts.update_plan(list(self.keys), 5, 28, seed=0)[0])
        self.assertNotEqual(a, ts.update_plan(self.keys, 5, 28, seed=1)[0])
        stream = [k for u in a for k in u]
        self.assertNotEqual(stream[:256], stream[256:512])  # reshuffled every epoch
        self.assertEqual(stream[:256], [k for u in ts.update_plan(self.keys, 1, 28, seed=0)[0] for k in u])

    def test_schedule_matches_transformers(self):
        import torch
        from transformers import get_cosine_schedule_with_warmup
        total, warmup, peak = 46, ts.warmup_updates(46, 0.1), 5e-6
        self.assertEqual(warmup, 5)
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=peak)
        sched = get_cosine_schedule_with_warmup(opt, warmup, total)
        for step in range(total):
            self.assertAlmostEqual(opt.param_groups[0]["lr"], ts.lr_at(step, total, warmup, peak), delta=1e-15)
            opt.step()
            sched.step()
        self.assertEqual(ts.lr_at(5, total, warmup, peak), peak)


def tiny_model(vocab):
    import torch
    from transformers import MistralConfig, MistralForCausalLM
    torch.manual_seed(0)
    cfg = MistralConfig(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                        tie_word_embeddings=False, bos_token_id=vocab - 2, eos_token_id=vocab - 1)
    return MistralForCausalLM(cfg).float().train()


class UpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = toy_tokenizer()
        targets = ["1 + 2 = 3.\n\n{\"answer\": \"3\"}", '{"answer": "7"}', "Add them: 40 + 2 = 42.\n\n{\"answer\": \"42\"}"]
        cls.seqs = [ts.encode(cls.tok, toy_row(cls.tok, i, t)) for i, t in enumerate(targets)]

    def reference(self, model):
        """Token-mean loss over all supervised tokens of all sequences, and its gradient, computed directly."""
        import torch
        import torch.nn.functional as F
        model.zero_grad(set_to_none=True)
        losses, n = [], 0
        for ids, labels in self.seqs:
            logits = model(input_ids=torch.tensor([ids])).logits[0, :-1]
            losses.append(F.cross_entropy(logits, torch.tensor(labels[1:]), ignore_index=-100, reduction="sum"))
            n += sum(x != -100 for x in labels[1:])
        loss = sum(losses) / n
        loss.backward()
        grads = {k: p.grad.clone() for k, p in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        return loss.item(), grads

    def test_accumulated_update_is_the_token_mean_gradient(self):
        import torch
        model = tiny_model(len(self.tok))
        ref_loss, ref_grads = self.reference(model)
        before = {k: p.detach().clone() for k, p in model.named_parameters()}
        opt = torch.optim.SGD(model.parameters(), lr=123.0)
        loss, norm = ts.run_update(model, opt, self.seqs, lr=1.0, max_grad_norm=1e9, device="cpu",
                                   autocast=contextlib.nullcontext)
        self.assertAlmostEqual(loss, ref_loss, places=5)
        self.assertEqual(opt.param_groups[0]["lr"], 1.0)  # the schedule's value, not the constructor's
        ref_norm = math.sqrt(sum(float((g ** 2).sum()) for g in ref_grads.values()))
        self.assertAlmostEqual(norm, ref_norm, places=4)
        for k, p in model.named_parameters():
            torch.testing.assert_close(before[k] - p.detach(), ref_grads[k], rtol=1e-4, atol=1e-6)
            self.assertIsNone(p.grad)

    def test_clipping(self):
        import torch
        model = tiny_model(len(self.tok))
        before = [p.detach().clone() for p in model.parameters()]
        opt = torch.optim.SGD(model.parameters(), lr=1.0)
        _, norm = ts.run_update(model, opt, self.seqs, lr=1.0, max_grad_norm=1e-3, device="cpu",
                                autocast=contextlib.nullcontext)
        self.assertGreater(norm, 1e-3)
        step = math.sqrt(sum(float(((b - p.detach()) ** 2).sum()) for b, p in zip(before, model.parameters())))
        self.assertAlmostEqual(step, 1e-3, delta=1e-6)

    def test_loss_falls(self):
        import torch
        model = tiny_model(len(self.tok))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        losses = [ts.run_update(model, opt, self.seqs, 1e-2, 1.0, "cpu", contextlib.nullcontext)[0] for _ in range(5)]
        self.assertLess(losses[-1], losses[0])

    def test_no_supervised_tokens_is_an_error(self):
        import torch
        model = tiny_model(len(self.tok))
        ids, labels = self.seqs[0]
        with self.assertRaises(ValueError):
            ts.run_update(model, torch.optim.SGD(model.parameters(), lr=1.0), [(ids, [-100] * len(ids))], 1.0, 1.0,
                          "cpu", contextlib.nullcontext)


class SaveTests(unittest.TestCase):
    def test_interrupted_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            ckpt = Path(d) / "run.partial" / "ckpt_e4"
            ckpt.mkdir(parents=True)
            (ckpt / "weights").write_bytes(b"saved")
            with self.assertRaisesRegex(SystemExit, "preserving interrupted"):
                ts.main([d, "unused.jsonl", str(Path(d) / "run")])
            self.assertEqual((ckpt / "weights").read_bytes(), b"saved")

    def make_base(self, model, d, extra_name=None):
        base = Path(d) / "base"
        model.save_pretrained(base)
        names = {k: "model.safetensors" for k in model.state_dict()}
        if extra_name:
            names[extra_name] = "model.safetensors"
        (base / "model.safetensors.index.json").write_text(json.dumps(dict(metadata={}, weight_map=names)))
        for f in ts.COPY_FILES:
            if not (base / f).exists():
                (base / f).write_text(f"placeholder {f}")
        return base

    def test_bf16_round_trip_in_several_shards(self):
        import torch
        from safetensors import safe_open
        from transformers import AutoModelForCausalLM
        model = tiny_model(120)
        with tempfile.TemporaryDirectory() as d:
            base = self.make_base(model, d)
            out = Path(d) / "ckpt"
            ts.save_bf16(model, base, out, shard_bytes=20000)
            index = json.loads((out / "model.safetensors.index.json").read_text())
            files = sorted(set(index["weight_map"].values()))
            self.assertGreater(len(files), 1)
            self.assertEqual(set(index["weight_map"]), set(model.state_dict()))
            self.assertEqual(index["metadata"]["total_size"], 2 * sum(v.numel() for v in model.state_dict().values()))
            sd = model.state_dict()
            for f in files:
                with safe_open(str(out / f), "pt") as st:
                    for k in st.keys():
                        self.assertEqual(index["weight_map"][k], f)
                        self.assertTrue(torch.equal(st.get_tensor(k), sd[k].to(torch.bfloat16)))
            for f in ts.COPY_FILES:
                self.assertEqual((out / f).read_bytes(), (base / f).read_bytes())
            loaded = AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16)
            for k, v in loaded.state_dict().items():
                self.assertTrue(torch.equal(v, sd[k].to(torch.bfloat16)), k)

    def test_name_mismatch_is_refused(self):
        model = tiny_model(120)
        with tempfile.TemporaryDirectory() as d:
            base = self.make_base(model, d, extra_name="model.extra.weight")
            with self.assertRaises(ValueError):
                ts.save_bf16(model, base, Path(d) / "ckpt")


@unittest.skipUnless(os.environ.get("ER_ROOT"), "set ER_ROOT to check the real Mistral tokenizer")
class RealTokenizerTests(unittest.TestCase):
    def test_labels_with_the_real_tokenizer(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(Path(os.environ["ER_ROOT"]) / ts.MODEL)
        for target in ("Natalia sold 48 / 2 = 24 clips in May.\n\n{\"answer\": \"72\"}", '{"answer": "72"}',
                       ' 48 + 24 = 72\n```json\n{"answer": 72}\n```'):
            row = toy_row(tok, 0, target, question="Natalia sold clips to 48 of her friends. How many?")
            ids, labels = ts.encode(tok, row)
            n_prompt = sum(x == -100 for x in labels)
            self.assertEqual(ids[0], tok.bos_token_id)
            self.assertEqual(tok.convert_ids_to_tokens(ids[n_prompt - 1]), "[/INST]")
            self.assertEqual(ids[-1], tok.eos_token_id)


if __name__ == "__main__":
    unittest.main()
