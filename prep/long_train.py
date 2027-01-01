"""Two-epoch, one-H200 pilot. Q/V LoRA updates only. Export merged BF16 weights."""
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0,str(Path(__file__).resolve().parent))
import long_pilot as p
from long_targets import training_rows

RANK, ALPHA, PEAK, BATCH, EPOCHS = 16, 32, 1e-4, 16, 2


class Adapter(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer=layer
        self.a=nn.Parameter(torch.empty(RANK,layer.in_features,device=layer.weight.device,dtype=torch.float32))
        self.b=nn.Parameter(torch.zeros(layer.out_features,RANK,device=layer.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))

    def forward(self,x):
        z=F.linear(F.linear(x,self.a.to(x.dtype)),self.b.to(x.dtype))
        return self.layer(x)+z*(ALPHA/RANK)

    @torch.no_grad()
    def merge(self):
        weight=self.layer.weight
        weight.copy_(weight.float()+(self.b @ self.a)*(ALPHA/RANK))
        return self.layer


def install(model):
    model.requires_grad_(False)
    layers=model.model.layers
    for layer in layers:
        for name in ("q_proj","v_proj"):
            attn=layer.self_attn
            setattr(attn,name,Adapter(getattr(attn,name)))
    params=[x for x in model.parameters() if x.requires_grad]
    p.check(len(params)==4*len(layers) and all(x.dtype==torch.float32 for x in params),"LoRA parameter set")
    return params


def merge(model):
    for layer in model.model.layers:
        for name in ("q_proj","v_proj"):
            attn=layer.self_attn
            setattr(attn,name,getattr(attn,name).merge())


def batches(n):
    rng=random.Random(p.SEED)
    order=list(range(n))
    for _ in range(EPOCHS):
        rng.shuffle(order)
        for first in range(0,n,BATCH):
            yield order[first:first+BATCH]


def update(model,params,opt,batch,lr):
    opt.param_groups[0]["lr"]=lr
    opt.zero_grad(set_to_none=True)
    loss_sum=0
    total=sum(len(row["ids"])-row["mask"] for row in batch)
    for row in batch:
        x=torch.tensor([row["ids"]],dtype=torch.long,device=params[0].device)
        j=row["mask"]
        logits=model(input_ids=x,use_cache=False).logits[0,j-1:-1]
        # Cross-entropy only on the continuation, including </think>, final answer and EOS.
        loss=F.cross_entropy(logits.float(),x[0,j:],reduction="sum")/total
        loss.backward()
        loss_sum+=float(loss.detach())
        del x,logits,loss
    norm=float(nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True))
    p.check(math.isfinite(loss_sum) and norm>0,"vanishing or nonfinite gradient")
    opt.step()
    return dict(loss=loss_sum,lr=lr,norm=norm,supervised=total)


def export(model,base,dest):
    temp=dest.with_name(dest.name+".partial")
    temp.mkdir(parents=True)
    for name in ("config.json","generation_config.json","tokenizer_config.json","tokenizer.json"):
        shutil.copyfile(base/name,temp/name)
    index=base/"model.safetensors.index.json"
    if index.is_file():
        names=set(json.loads(index.read_bytes())["weight_map"])
    else:
        with safe_open(base/"model.safetensors",framework="pt",device="cpu") as f:
            names=set(f.keys())
    state=model.state_dict()
    extra=set(state)-names
    p.check(names<=set(state) and (not extra or (extra=={"lm_head.weight"} and model.config.tie_word_embeddings)),
            f"unexpected merged key set {extra}, missing {names-set(state)}")
    cpu={k:state[k].detach().to(device="cpu",dtype=torch.bfloat16,copy=True).contiguous() for k in sorted(names)}
    save_file(cpu,temp/"model.safetensors",metadata={"format":"pt"})
    with safe_open(temp/"model.safetensors",framework="pt",device="cpu") as f:
        p.check(set(f.keys())==names,"saved tensor mismatch")
        for name in names:
            p.check(list(f.get_slice(name).get_shape())==list(state[name].shape),name)
    temp.rename(dest)


def fit(role,arm):
    from transformers import AutoModelForCausalLM
    rows=training_rows(role,arm)
    tag=role+"_"+arm
    base=p.model_path(role)
    tok=p.tokenizer(role)
    prompts={x["key"]:x["question"] for x in p.questions("pool")}
    end=tok.encode("</think>",add_special_tokens=False)
    for row in rows:
        ids,mask=row["ids"],row["mask"]
        p.check(p.prompt(tok,prompts[row["key"]])==ids[:mask] and ids[-1]==tok.eos_token_id
                and ids[mask:].count(end[0])==1, "train and inference tokens differ")
    torch.manual_seed(p.SEED)
    model=AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16,attn_implementation="sdpa",
                                             device_map="cuda",local_files_only=True)
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    params=install(model)
    model.train()
    opt=torch.optim.AdamW(params,lr=PEAK,weight_decay=0.0)
    schedule=list(batches(len(rows)))
    t0=time.monotonic()
    print(tag,"loaded",len(rows),"examples",len(schedule),"updates",sum(x.numel() for x in params),"parameters")
    with (p.RUN/(tag+"_updates.jsonl")).open("x") as f:
        for i,indices in enumerate(schedule):
            warm=max(1,math.ceil(len(schedule)*0.1))
            lr=PEAK*min((i+1)/warm,0.5*(1+math.cos(math.pi*max(0,i-warm)/(len(schedule)-warm))))
            rec=update(model,params,opt,[rows[j] for j in indices],lr)
            rec.update(update=i+1,indices=indices,elapsed=time.monotonic()-t0,peak_gib=torch.cuda.max_memory_allocated()/2**30)
            print(tag,rec,flush=True)
            print(json.dumps(rec),file=f,flush=True)
    adapters={k:v.detach().cpu().contiguous() for k,v in model.named_parameters() if v.requires_grad}
    save_file(adapters,p.RUN/(tag+"_adapter.safetensors"),metadata={"rank":str(RANK),"alpha":str(ALPHA)})
    merge(model)
    export(model,base,p.RUN/"weights"/role/arm)
    p.save(tag+"_fit.summary.json",dict(seed=p.SEED,rank=RANK,alpha=ALPHA,peak_lr=PEAK,
           examples=len(rows),batch=BATCH,epochs=EPOCHS,updates=len(schedule),seconds=time.monotonic()-t0,
           peak_gib=torch.cuda.max_memory_allocated()/2**30,job=os.getenv("SLURM_JOB_ID")))


if __name__=="__main__":
    fit(*sys.argv[1:])
