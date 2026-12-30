"""Public supplemental W29052 screen only. No account or private inputs, no entry point.
Use inside a separately released CUDA worker with production-01 dependencies.
"""
from pathlib import Path
import csv
import torch as t
from joint03 import indices,check,const
from public_bpe import padded
from screen import scores
import oracle

def join(*parts):
    x=t.cat(parts,1)
    check(((x!=0).sum(1)<=256).all(),"public bytes")
    return x.gather(1,(x==0).long().argsort(dim=1,stable=True)[:,:256])

def prepare(enc):
    with Path(__file__).with_name("cases.psv").open() as f:
        rows=list(csv.DictReader(f,delimiter="|"))
    check(len(rows)==48 and len({r["id"] for r in rows})==48,"case inventory")
    def column(k): return padded([r[k] for r in rows])
    def pair(name):
        return t.stack([column(name+"_0"),column(name+"_1")],1)
    sel=indices(192)
    case=sel//4
    context=pair("condition")[case,sel//2%2]
    question=pair("query")[case,sel%2]
    space=padded([" "]).expand(len(sel),-1)
    prompt=join(context,space,question)
    ids,width=enc.encode_bytes(prompt)
    enc.witness(prompt,ids)
    length=(ids>=0).sum(1)
    check((length<=64).all(),"context length")
    end=(context!=0).sum(1)
    last=(width.cumsum(1)<end[:,None]).sum(1)
    check((width.cumsum(1)[sel,last]==end).all(),"condition span")
    choices=[]; admissible=[]
    for k in (0,1):
        x=join(prompt,space,pair("option")[case,k])
        branch,_=enc.encode_bytes(x)
        enc.witness(x,branch)
        admissible.append(((branch>=0).sum(1)==length+1)&((ids==branch)|(ids<0)).all(1))
        choices.append(branch[sel,length])
    options=t.stack(choices,1).reshape(48,4,2)
    support=(t.stack(admissible).all(0).reshape(48,4).all(1)&
             (options==options[:,:1]).all((1,2))&(options[:,:,0]!=options[:,:,1]).all(1))
    check(support.any(),"no complete groups")
    key=column("key")[:,:4]
    check(((key==48)|(key==49)|(key==120)).all(),"labels")
    keep=support.repeat_interleave(4)
    return dict(support=support,case_ids=[r["id"] for r in rows],ids=ids[keep,:64].contiguous(),
                valid=indices(64)[None,:]<length[keep,None],q=length[keep]-1,context_end=last[keep],
                options=options[support].flatten(0,1),label=t.where(key==120,-1,key-48)[support],
                tokens=length[keep].sum(),utf8=prompt[keep])

@t.no_grad()
def evaluate(w,z):
    check(not t.backends.cuda.matmul.allow_tf32 and not t.is_autocast_enabled(),"FP32")
    rows=[]; facts=[]; decisions=[]
    for ids,q,end,opt in zip(z["ids"],z["q"],z["context_end"],z["options"]):
        h,n,_=oracle.teacher(w,ids[:int(q)+1].unsqueeze(0),None)
        rows.append(scores(w,h,opt[None,:])[0])
        facts.append(n[:,0,end].clone())
        decisions.append(n[:,0,-1].clone())
    y=t.stack(rows).reshape(-1,2,2,4)
    a=t.stack(decisions).reshape(-1,2,2,16,1536)
    b=t.stack(facts).view_as(a)
    check(all(t.isfinite(v).all() for v in (a,b,y)),"finite")
    margin=y[...,3]
    gold=z["label"].view(-1,2,2)
    # Unkeyed report preference is descriptive only, never count it as a mistake.
    orient=t.where(gold==0,1,-1)
    def interaction(x):
        return (x[:,0,0]-x[:,1,0])-(x[:,0,1]-x[:,1,1])
    return dict(scores=y,probabilities=(y[...,:2]-y[...,2:3]).exp(),
                margin=margin,keyed=gold>=0,correct=(gold>=0)&(orient*margin>0),
                tie=margin==0,product=a,context_product=b,interaction=interaction(margin),
                activation_interaction=interaction(a),position=z["q"].reshape(-1,2,2))
