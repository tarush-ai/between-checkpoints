"""Explicit lexical, receiver, sink, agreement and copying controls."""
from banks11 import *
def lexical(lex):
    # Two independent binary tokens. Same q within a family. Exchange x then y.
    rows=[]
    for words in lexicon(lex,5,32):
        for a in (0,1):
            for b in (0,1):
                text="Recall. "+" ".join(words[6:10])+" "+words[a]+" "+words[2+b]
                rows.append((text,text,[" "+words[4]," "+words[5]],b))
    return compile_bank(rows,lex)
def screen(w,z):
    # Select a detector on first 16 families. Report both effects on last 16.
    f=forward(w,z,capture=[(l,"product") for l in range(16)])
    out=[]
    for l in range(16):
        p=take(f["trace"][l,"product"],z).double().view(32,2,2,-1)
        x=p.mean(2).diff(dim=1).squeeze(1);y=p.mean(1).diff(dim=1).squeeze(1)
        m=visible()[l]
        best=t.stack([v[:16].abs().mean(0).masked_fill(~m,-1).argmax() for v in (x,y)])
        if l==0:
            old=T([1268,798],I)
            best=t.cat([best,old[m[old]]])
        out.append([best,x[16:,best].abs().mean(0),y[16:,best].abs().mean(0)])
    return out
def factor(w,z,l,j):
    assert visible()[l,j]
    pos=z["score"]
    intact=forward(w,z,capture=[(l,"boundary"),(l,"product")])
    cut=forward(w,z,edit(l,j,pos),capture=[(l,"boundary")])
    bg=cut["trace"][l,"boundary"]
    vector=take(intact["trace"][l,"boundary"]-bg,z)
    a=take(intact["trace"][l,"product"],z)[:,j,None]*w[f"blocks.{l}.ff_out.weight"][:,j]
    # Roundoff across the residual add can overwhelm one small term.
    ok=t.isclose(a,vector,atol=2e-5,rtol=2e-4).all(1)
    y=take(intact["trace"][l,"product"],z).double()
    z0=y.clone();z0[:,j]=0
    M=w[f"blocks.{l}.ff_out.weight"].double().T
    assert t.allclose(y@M-z0@M,y[:,j,None]*M[j],rtol=1e-8,atol=1e-10)
    err=check(w,z,edit(l,j,pos),pos,1,l,j)
    emit("BOUNDARY",[l,j,len(ok),ok.sum(),(a-vector).abs().max(),err])
    return bg,vector,intact["logits"],cut["logits"],ok
def prob(z,value):return stats(value,z)
def bridge(wa,wb,z,l,j):
    inputs=[factor(v,z,l,j) for v in (wa,wb)]
    results=[];nulls=[]
    for background in range(2):
        bg=inputs[background][0]
        for dest,w in enumerate((wa,wb)):
            empty=clean.suffix(make(w),z,bg,l+1)["logits"]
            target=inputs[dest][3]
            a,b=empty.double().log_softmax(1),target.double().log_softmax(1)
            kl=(a.exp()*(a-b)).sum(1)
            drift=(a-b).gather(1,z["answers"]).abs().amax(1)
            if background==dest:assert t.equal(empty,target)
            valid=(kl<=.001)&(drift<=.02)&inputs[0][4]&inputs[1][4]
            nulls.append([valid.sum(),kl.max(),drift.max()])
            for donor in (0,1):
                v=bg.clone()
                v[ar(len(v)),z["score"]]+=inputs[donor][1]
                out=clean.suffix(make(w),z,v,l+1)["logits"]
                if donor==dest==background:assert (out-inputs[donor][2]).abs().max()<5e-5
                oracle=ind.run(w,z["ids"],z["score"],z["answers"],16,12,boundary=v,start=l+1)[0]
                assert (oracle["vocabulary"]-out).abs().max()<5e-5
                results.append((prob(z,empty)[:,0]-prob(z,out)[:,0],valid))
    a,x=results[0];b,y=results[2]
    admissible=x&y
    return dict(nulls=nulls,means=[v.mean() for v,_ in results],n=admissible.sum(),
        flips=((a*b<0)&(a.abs()>.0012)&(b.abs()>.0012)&admissible).sum(),
        raw=((a*b<0)&(a.abs()>.0012)&(b.abs()>.0012)).sum(),delta=quant(b-a))
def response(w,z):
    base=forward(w,z)["logits"]
    p=base.double().softmax(1)
    ix=ar(len(p));gold=z["answers"][:,0]
    out=[]
    for l in range(16):
        j=int(slots(l)[0])
        q=forward(w,z,edit(l,j,z["score"]))["logits"].double().softmax(1)
        mass=(p-q).abs().sum(1)/2
        delta=(p-q)[ix,gold].abs()
        assert (mass+1e-9>=delta).all()
        out.append([j,mass.mean(),delta.mean(),(mass-delta).mean(),((mass>.001)&(delta<.0001)).sum()])
    # Matched head-value tests on the same reference family.
    group=slots(14,8)
    v=forward(w,z,edit(14,group,z["score"]))["logits"]
    d=stats(v,z)-stats(base,z)
    return dict(allLayers=out,opposite=((d[:,0]>.0002)&(d[:,1]>.0002)).sum(),reverse=((d[:,0]<-.0002)&(d[:,1]<-.0002)).sum(),partition=quant(d[:,3]))
def sink(w,z):
    # Do not retain whole histories of routing tensors.
    out={}
    def hook(l,p,x):
        if p=="routing":
            q=take(x,z)
            out.setdefault(l,{})["sink"]=q[:,:,0].double().mean(0)
        if p=="boundary":
            raw=x[:,0].double().abs()
            d=raw[:,[315,343,270]].mean(0)
            out[l].update(trio=d,base=raw.median(1).values.mean(),neighbors=raw[:,[314,342,269]].mean(0))
        return x
    forward(w,z,hook)
    return out
def run(s):
    lex=h.doc("tokenizer")["model"]
    grammar={m:morph(lex,m) for m in ("simple","one","long","past","absent","nonce","nuisance")}
    z=grammar["one"]
    cp=dual(lex,5,32);short=dual(lex,5,32,width=2);null=dual(lex,5,32,mode="null")
    current=lexical(lex)
    pairs=[{14:[10]},{13:[7]},{14:[10],13:[7]},{14:[9]}]
    heads=[{8:[5]},{9:[0]},{8:[5],9:[0]},{8:[4]}]
    packet={};summary={}
    for k in sorted(h.dates):
        w=weights(k)
        row=dict(W=k,parity=check(w,z),grammar={n:score_card(w,v) for n,v in grammar.items()},
            head={n:head_profile(w,grammar[n],pairs) for n in ("simple","one","long")},
            induction={n:[score_card(w,v),head_profile(w,v,heads)] for n,v in [("copy",cp),("short",short),("broken",null)]})
        sensor=sink(w,z)
        emit("SINK",[k,sensor])
        emit("LEX",[k,screen(w,current)])
        row["receiver"]=response(w,z)
        # Forecast a genuine deficit before revealing the next measured parent.
        margin=stats(forward(w,z)["logits"],z)[:,1].view(64,4)
        packet[k]=dict(minimum=margin.amin(1),sensor=sensor)
        if k==policy.E[0]:start=w
        if k in (12000,23280,23760):
            row["bridge"]={f"B{l}U{j}":bridge(start,w,subset(z,ar(128)+128),l,j) for l,j in [(1,314),(7,439),(15,1367)]}
        emit("REOPEN",row)
        summary[k]=dict(competence=row["grammar"]["one"],n=(margin.amin(1)<=.02).sum(),sign=row["receiver"]["opposite"])
    return summary,packet

