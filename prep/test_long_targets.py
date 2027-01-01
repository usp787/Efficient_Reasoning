"""Offline tests using real model templates and small random transformer weights."""
from pathlib import Path
import os
import sys
import unittest
from unittest.mock import patch
import tempfile
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))
import long_pilot as p
import long_targets as lt


class TargetTest(unittest.TestCase):
    def test_both_students(self):
        for role in p.STUDENTS:
            if not p.model_path(role).exists():
                self.skipTest("pinned tokenizer required")
            tok=p.tokenizer(role)
            question=dict(question="Find the sum.",key="a",gold="55")
            prompt=p.prompt(tok,question["question"])
            trace=("Check 3.75 or 4.25? Then 10 + 45 = 55. Proceed carefully.\n"*16+
                   "</think>\n\n"+r"\boxed{55}")
            s=p.score(tok,lt.encode(tok,trace)+[tok.eos_token_id],"stop","55")
            selected=lt.choose(tok,prompt,[dict(s,finish="length"),s],"55")
            a,b,stats=lt.targets(tok,question,selected,0)
            self.assertEqual(a["draw"],1)
            self.assertEqual(a["ids"][:a["mask"]],prompt)
            self.assertEqual(b["ids"][:b["mask"]],prompt)
            self.assertEqual(a["ids"][-1],tok.eos_token_id)
            self.assertLessEqual(abs(stats["error"]),2)
            for key in ("dec","eq"):
                self.assertEqual(stats["audit"][key+"_matched"],stats["audit"][key+"_total"])
            self.assertTrue(lt.decode(tok,b["ids"][b["mask"]:-1]).endswith(trace[trace.index("</think>"):]))
            self.assertIsNone(lt.choose(tok,prompt,[dict(s,correct=False)],"55"))

    def test_guard(self):
        with patch.object(p,"read",return_value=dict(active=["tfull"])),patch.object(p,"permitted",return_value=False):
            with self.assertRaisesRegex(ValueError,"inactive fit"):
                lt.training_rows("r1","tfull")


class TrainTest(unittest.TestCase):
    def test_merge_and_sft(self):
        import torch
        from transformers import AutoModelForCausalLM,Qwen2Config,Qwen3Config
        import long_train as tr
        torch.manual_seed(1)
        torch.set_num_threads(1)
        for cls in (Qwen2Config,Qwen3Config):
            config=cls(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                       num_attention_heads=4,num_key_value_heads=2,head_dim=8,tie_word_embeddings=cls==Qwen3Config)
            model=AutoModelForCausalLM.from_config(config)
            model.eval()
            ids=torch.tensor([[1,6,9,11,19,2]])
            before=model(ids).logits.detach()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
            params=tr.install(model)
            model.train()
            opt=torch.optim.AdamW(params,lr=0.001)
            info=tr.update(model,params,opt,[dict(mask=2,ids=ids[0].tolist())],0.001)
            loss=torch.nn.functional.cross_entropy(before[0,1:-1],ids[0,2:]).item()
            self.assertAlmostEqual(info["loss"],loss,places=4)
            model.eval()
            after=model(ids).logits.detach()
            self.assertGreater(float((before-after).abs().max()),1e-7)
            tr.merge(model)
            torch.testing.assert_close(after,model(ids).logits,atol=1e-5,rtol=1e-4)
            with tempfile.TemporaryDirectory() as tmp:
                base=Path(tmp)/"base"
                model.save_pretrained(base)
                for key in ("tokenizer_config.json","tokenizer.json","generation_config.json"):
                    if not (base/key).exists():
                        (base/key).write_text("{}")
                saved=Path(tmp)/"merged"
                tr.export(model,base,saved)
                restored=AutoModelForCausalLM.from_pretrained(saved,local_files_only=True,dtype=torch.float32)
                torch.testing.assert_close(after,restored(ids).logits,atol=0.01,rtol=0.03)


if __name__=="__main__":
    unittest.main(verbosity=2)
