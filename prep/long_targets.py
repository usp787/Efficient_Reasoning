"""Pair intact and shortened targets. Apply Formal Lex only inside the thinking span."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import long_pilot as p
from long_pilot import check

MIN_ROWS, MAX_ROWS = 64, 256
MAX_SEQUENCE = 8192


def encode(tok, text):
    return tok.encode(text,add_special_tokens=False)


def decode(tok, ids):
    return tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)


def shorten(tok, reason, index):
    from formal_lex_gemini import formal_lex_order, audit_pruned_text
    ids = encode(tok,reason)
    n = len(ids)
    target = 70*n//100
    check(decode(tok,ids)==reason, "rationale roundtrip failed")
    order, tiers = formal_lex_order(dict(idx=index,reason=ids,response_reason=reason),
                                    lambda seq: decode(tok,seq),seed=0)
    # Never enter the mathematical core. Retokenization can make counts nonmonotone,
    # so probe both sides near the crossing and record realized error.
    maximum = sum(t < 3 for t in tiers)
    rank = [0]*n
    for k,i in enumerate(order):
        rank[i]=k
    seen={}
    def probe(m):
        if m not in seen:
            text=decode(tok,[t for k,t in zip(rank,ids) if k>=m])
            seen[m]=(len(encode(tok,text)),text)
        return seen[m][0]
    lo,hi=0,maximum
    probe(0)
    probe(hi)
    while lo<hi:
        mid=(lo+hi)//2
        if probe(mid)>target:
            lo=mid+1
        else:
            hi=mid
    for m in range(max(0,lo-6),min(maximum,lo+6)+1):
        probe(m)
    choices=[m for m,(k,s) in seen.items() if s.strip() and "\ufffd" not in s
             and "<think>" not in s and "</think>" not in s and k<=n]
    m=min(choices,key=lambda j:(abs(seen[j][0]-target),j))
    count,text=seen[m]
    return text,dict(original=n,retained=count,target=target,error=count-target,
                     probes=len(seen),audit=audit_pruned_text(reason,text))


def choose(tok, pref, samples, gold):
    for rank,s in enumerate(samples):
        if not (s["correct"] and s["well_formed"] and s["finish"]=="stop"):
            continue
        text=s["text"]
        if "\ufffd" in text or text.count("</think>")!=1 or "<think>" in text:
            continue
        reason,final=text.split("</think>")
        if not reason.strip() or not final.strip() or p.box(final)!=s["answer"]:
            continue
        if not p.matches(gold,s["answer"]):
            continue
        ids=encode(tok,text)
        if len(ids)+len(pref)+1>MAX_SEQUENCE or tok.eos_token_id in ids or decode(tok,ids)!=text:
            continue
        if len(encode(tok,reason))<16:
            continue
        return rank,reason,final


def targets(tok, question, selected, index):
    pref=p.prompt(tok,question["question"])
    rank,reason,final=selected
    short,stats=shorten(tok,reason,index)
    suffix="</think>"+final
    def render(body):
        cont=encode(tok,body+suffix)
        check(decode(tok,cont)==body+suffix and tok.eos_token_id not in cont,"changed suffix or premature EOS")
        check(cont.count(encode(tok,"</think>")[0])==1,"missing closing tag")
        ids=pref+cont+[tok.eos_token_id]
        check(len(ids)<=MAX_SEQUENCE,"training length")
        return dict(key=question["key"],ids=ids,mask=len(pref),draw=rank)
    a,b=render(reason),render(short)
    end=encode(tok,"</think>")[0]
    check(a["ids"][a["ids"].index(end):]==b["ids"][b["ids"].index(end):],"post-thinking mismatch")
    return a,b,stats


def build(role):
    tok=p.tokenizer(role)
    qualified=p.permitted(role)
    sources={"s":role}
    if qualified:
        sources["t"]="teacher"
    raw={k:p.outcomes(src,"pool") for k,src in sources.items()}
    qs=p.questions("pool")
    chosen=[]
    available=Counter()
    for i,q in enumerate(qs):
        pref=p.prompt(tok,q["question"])
        found={k:choose(tok,pref,v[i]["samples"],q["gold"]) for k,v in raw.items()}
        available.update(k for k,v in found.items() if v)
        if all(found.values()):
            chosen.append((i,q,found))
    report=dict(qualified=qualified,available=dict(available),intersection=len(chosen),
                domain=p.read("route.json")["domain"],active=[],arms={},audits={})
    if len(chosen)>=MIN_ROWS:
        chosen=chosen[:MAX_ROWS]
        report["ids"]=[q["key"] for _,q,_ in chosen]
        for src in sources:
            batches={src+"full":[],src+"lex":[]}
            metrics=[]
            for i,q,items in chosen:
                a,b,stats=targets(tok,q,items[src],i)
                batches[src+"full"].append(a)
                batches[src+"lex"].append(b)
                metrics.append(stats)
                if len(metrics)%32==0:
                    print("paired",role,src,len(metrics),flush=True)
            p.save(f"{role}_{src}_audit.json",metrics)
            report["audits"][src]=dict(retention=sum(m["retained"] for m in metrics)/sum(m["original"] for m in metrics),
                                       max_error=max(abs(m["error"]) for m in metrics),
                                       unchanged=sum(m["retained"]==m["original"] for m in metrics))
            for arm,rows in batches.items():
                name=f"{role}_{arm}_train.json"
                p.save(name,rows)
                report["active"].append(arm)
                report["arms"][arm]=dict(file=name,sha256=hashlib.sha256((p.RUN/name).read_bytes()).hexdigest(),
                                         count=len(rows),max_tokens=max(len(r["ids"]) for r in rows),
                                         supervised=sum(len(r["ids"])-r["mask"] for r in rows))
    else:
        report["reason"]="Fewer than 64 shared eligible IDs. No fit."
    p.save(f"{role}_design.json",report)
    print("DESIGN",role,{k:v for k,v in report.items() if k!="ids"})


def training_rows(role,arm):
    design=p.read(f"{role}_design.json")
    check(arm in design["active"] and (not arm.startswith("t") or p.permitted(role)), "inactive fit")
    info=design["arms"][arm]
    check(hashlib.sha256((p.RUN/info["file"]).read_bytes()).hexdigest()==info["sha256"], "training data drift")
    rows=p.read(info["file"])
    check([r["key"] for r in rows]==design["ids"],"training order drift")
    return rows


def final_report():
    report=dict(routing=p.read("route.json"),teacher=p.read("qualification.json"),students={})
    for role in p.STUDENTS:
        design=p.read(f"{role}_design.json")
        preds={"base":p.outcomes(role,"dev")}
        gaps={}
        for arm in design["active"]:
            training_rows(role,arm)
            preds[arm]=p.outcomes(role+"_"+arm,"dev")
            gaps[arm+":base"]=p.gap(preds[arm],preds["base"])
            if arm.endswith("lex"):
                other=arm[0]+"full"
                gaps[arm+":"+other]=p.gap(preds[arm],preds[other])
        report["students"][role]=dict(design=design,comparisons=gaps,
                                      dev={a:p.summarize(r) for a,r in preds.items()})
        print(role,"contrasts",gaps,flush=True)
    p.save("long_dev.json",report)


if __name__=="__main__":
    if sys.argv[1]=="report":
        final_report()
    elif sys.argv[1]=="build":
        for student in p.STUDENTS:
            build(student)
    else:
        raise SystemExit("expected build or report")
