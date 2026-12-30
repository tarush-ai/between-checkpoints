"""Q52 endpoint-only diagnostics. All success predicates are tensor operations on CUDA."""
import torch as t
from torch.nn import functional as F
from joint03 import report_contrast, indices as ar, check, const, gen
from production import fixed,one,summary
import oracle,observer

def close(a,b,label,decision=False):
    check(a.shape==b.shape and t.isfinite(a).all() and t.isfinite(b).all(),label+" shape/nonfinite")
    delta=(a-b).abs().max()
    check(delta<=1e-4,label+" tolerance")
    if decision: check(t.equal(a.sign(),b.sign()),label+" sign")
    return delta

def scores(w,r,o):
    logits=F.linear(r,w["ff_out.weight"])
    a,b=logits.gather(-1,o).unbind(-1)
    return t.stack((a,b,logits.logsumexp(-1),a-b),-1)

def product(w,x):
    return t.stack([observer.forward(w,r,"search")[1][:,0] for r in x.split(1)])

def stats(a,p):
    return t.stack([t.einsum("i,ijk->jk",p,x) for x in (a,a.square(),(a>0).float())])

def check_fixed(w,data):
    z=data["panel"]
    old,p=fixed(w,data["core"],z,audit=True)
    y=[]; x=[]
    for i,r in enumerate(z["ids"].split(1)):
        h,n,_=oracle.teacher(w,r,None)
        x.append(n[:,0,31])
        if 64<=i<128:
            h,_n,_=oracle.teacher(w,r[:,:31],None)
        if i>=64: y.append(scores(w,h,z["options"][i-64:i-63]))
    a=t.stack(x)
    s=t.cat(y)
    errors=[close(t.cat([p["N"],p["D"]]),a,"products",True),
            close(p["stats"],stats(a[:64],z["weight"]),"N stats"),
            close(s,p["scores"],"score"),close(s[:,3],p["scores"][:,3],"margin",True),
            close(p["scores"][:64:2],p["scores"][1:64:2],"L leakage")]
    for q in [p["scores"][:,3],s[:,3]]:
        check(t.equal(q.sign(),(s[:,0]-s[:,1]).sign()),"choice")
    b0=report_contrast(s[64:96],a[128:160])
    b1=report_contrast(p["scores"][64:96],p["D"][64:96])
    for tag in ("margin_conflict","margin_aligned","product_conflict","product_aligned"):
        close(b0[tag],b1[tag],tag,True)
    for u,v in [(a[64:128],p["D"][:64])]:
        def diff(x): return (x[::2]-x[1::2]).reshape(4,8,-1).mean(1)
        close(diff(u),diff(v),"L delta",True)
        check(t.equal(diff(u).abs().argsort(dim=1,descending=True,stable=True)[:,:32],
                      diff(v).abs().argsort(dim=1,descending=True,stable=True)[:,:32]),"L ranking")
    vals=[]; copy=None
    for name in ("copy","natural"):
        lane=data["core"][name]
        result=[oracle.teacher(w,r,None) for r in lane["ids"].split(1)]
        last=t.cat([a[0] for a in result])
        x=t.cat([a[1] for a in result],1)
        vals.extend([summary(b.flatten(1,2).transpose(0,1)).flatten() for b in x.chunk(2,1)])
        m=(last*(w["ff_out.weight"][lane["target"]]-w["ff_out.weight"][lane["foil"]])).sum(-1)
        vals.append(m)
        if name=="copy":
            copy=m
            check(t.equal(x[:,:,-1].transpose(0,1),p["C"]),"C gather")
            check(t.equal(t.cat([v[2] for v in result],1).transpose(0,1),p["edges"][:,8:10]),"C edges")
    check(t.equal(old,t.cat(vals)),"legacy bit parity")
    return dict(P=p,legacy=old,copy=copy,errors=t.stack(errors))

def lexical(w,p,refs):
    pair=const([[253,285],[380,432],[281,273],[936,3212]])
    live=(p["D"][:64:2]-p["D"][1:64:2]).reshape(4,8,16,1536)
    # All units retained in production. Endpoint warning gate uses two locked units only.
    site=const([675,675,564,564])
    def select(x): return x[ar(4),:,0,site]
    result={"live":select(live),"monitor_mean":live.mean(1)}
    for name,r in refs.items():
        base=r["L"]
        check(base.shape==(128,31),"independent hosts")
        ys=[]
        for k in range(4):
            x=t.cat([base.repeat_interleave(2,0),pair[k].repeat(128)[:,None]],1)
            u=product(w,x)
            ys.append(u[::2]-u[1::2])
        v=t.stack(ys)
        d=select(v)
        # Exact upper binomial tail at null win probability .90, ties fail.
        n=(d>0).sum(1)
        i=ar(129).double()
        lp=t.lgamma(i.new_tensor(129.))-t.lgamma(i+1)-t.lgamma(129-i)
        lp=lp+i*i.new_tensor(.9).log()+(128-i)*i.new_tensor(.1).log()
        tail=(lp.exp()*(i[None,:]>=n[:,None])).sum(1)
        result[name]=dict(delta=d,mean=v.mean(1),wins=n,p=tail,pass_each=tail<.00025)
    result["screen"]=((result["live"]>0).sum(1)>=7)&result["C1"]["pass_each"]&result["C2"]["pass_each"]
    return result

def natural(w,data,live):
    means={}; vectors={}
    for name,x in data["source"].items():
        a=t.cat([live["N"],product(w,x["N"][64:])]) if name=="monitor" else product(w,x["N"])
        means[name]=stats(a,x["wide"])
        vectors[name]=a
    c1,c2=means["C1"],means["C2"]
    scale=((c1[1]+c2[1])*.5).sqrt().clamp_min(1e-6)
    def errors(a,b):
        return ((a-b).abs()/t.stack([scale,scale.square(),t.ones_like(scale)])).mean(-1)
    discord=errors(c1,c2)
    scores={k:(errors(z,c1)+errors(z,c2))/2 for k,z in
            (("N64",live["stats"]),("N128",means["monitor"]))}
    check(all(t.isfinite(x).all() for x in [discord,*scores.values()]),"natural finite")
    return dict(raw=vectors,means=means,errors=scores,disagreement=discord,
                screen=scores["N64"]<=1.5*discord+2e-4)

def copies(w,live,refs):
    e=live["P"]["edges"][:,9,0]
    m=live["copy"]
    result=dict(live=t.stack([m[:16]-m[16:],e[:16]-e[16:]],1))
    for k,(name,x) in enumerate(refs.items()):
        lane=x["C"]
        delta=w["ff_out.weight"][lane["target"]]-w["ff_out.weight"][lane["foil"]]
        outcomes=[]; edge=[]
        for edit in [None,(9,0),(9,2),(8,5)]:
            margins=[]
            for i,r in enumerate(lane["ids"].split(1)):
                h,_,a=observer.forward(w,r,"science",edit)
                margins.append((h[0]*delta[i]).sum())
                if edit is None: edge.append(a[1,0,0])
            outcomes.append(t.stack(margins))
        clean,h,c,old=t.stack(outcomes).view(4,2,256)
        g=t.stack(edge).view(2,256)
        de=clean-h; dc=clean-c
        r=t.stack([clean[0]-clean[1],g[0]-g[1],de[0],de[0]-de[1],
                   de[0]-dc[0],de[0]-de[1]-dc[0]+dc[1]],1)
        # Adjacent pairs remain together. Simultaneous one-sided bounds, 12 conditions.
        draws=t.randint(128,(12000,128),device="cuda",generator=gen(8000+k))
        boots=r.reshape(128,2,6).double().mean(1)[draws].mean(1)
        lower=boots.sort(dim=0).values[49]
        result[name]=dict(raw=t.stack(outcomes),edge=g,contrasts=r,lower=lower,
                          old_cost=clean-old,passed=(lower>0).all())
    result["screen"]=(result["live"].mean(0)>0).all()&result["C1"]["passed"]&result["C2"]["passed"]
    return result

def scan(w,refs):
    result={}
    for name,x in refs.items():
        a=x["long"]; nat=a[:,:64]
        perm=t.rand(nat.shape,device="cuda",generator=t.Generator(device="cuda").manual_seed(752))
        eos=nat.clone(); eos[:,0]=50279
        the=nat.clone(); the[:,0]=253
        modes=[nat,a[:,:32],a,eos,nat.gather(1,perm.argsort(1)),the]
        columns=[]; hits=[]; winners=[]; gaps=[]
        for b in modes:
            records=[]
            full=[]
            for r in b.split(1):
                _,v,cols,_=one(w,r,scan=True)
                records.append(cols)
                if b.size(1)==128: full.append(v[:,0,-1].clone())
            if full: long_site=t.stack(full)
            mass=t.stack(records)
            v,ix=mass.sort(dim=-1,descending=True,stable=True)
            columns.append(mass)
            hits.append((v[...,0]>.30).sum(0))
            winners.append(ix[...,:2])
            gaps.append(v[...,0]-v[...,1])
        # Matched last site under two shorter contexts vs 128 requires a suffix pass.
        suffix=[product(w,a[:,-k:]) for k in (32,64)]
        result[name]=dict(columns=columns,hits=t.stack(hits),top=t.stack(winners),gap=t.stack(gaps),
                          recurrent=(t.stack(hits)>64).all(0),suffix=suffix+[long_site],
                          length_mae=t.stack([(z-long_site).abs().mean((0,2)) for z in suffix]))
    result["overlap"]=result["C1"]["recurrent"]&result["C2"]["recurrent"]
    return result

def behavior(w,live,pub):
    out={}
    for name,x in pub["groups"].items():
        if name=="meter/base":
            z=live["scores"][64:96]
            v=live["D"][64:96]
            span=None
        else:
            rs=[]; vs=[]; spans=[]
            for row,n,sites in zip(x["ids"],x["n"],x["ends"]):
                h,a,_=observer.forward(w,row[:int(n)].unsqueeze(0),"capture")
                rs.append(h); vs.append(a[:,0,-1].clone())
                spans.append(a[:,0,sites.clamp_min(0)].clone())
            span=t.stack(spans)
            v=t.stack(vs)
            z=scores(w,t.cat(rs),x["options"])
        a=report_contrast(z,v)
        if span is not None:
            a["spans"]=span
            a["present"]=x["ends"]>=0
        m=z[:,3].view(2,2,2,2,2)
        false=(m>0).float()
        contrast=lambda y:(y[:,:,1,1]-y[:,:,0,1])-(y[:,:,1,0]-y[:,:,0,0])
        conflict=lambda y:t.stack((y[0,1],y[1,0]))
        cf=conflict(m)
        a.update(scores=z,mass=(z[:,:2]-z[:,2:3]).exp(),switch=conflict(contrast(false)),
                 recall=cf[:,:,0]<0,neutral_report=cf[:,0,1]<0,report_shift=cf[:,1,1]-cf[:,0,1],
                 paired_switch=(cf[:,1,1]>0)&(cf[:,0,1]<0)&(cf[:,:,0]<0).all(1))
        out[name]=a
    for f in ["meter","crate","race"]:
        q,b,r,c=[out[f+"/"+k] for k in ["base","independent","other","cue_only"]]
        def direction(x):
            return x["recall"].all()&x["neutral_report"].all()&(x["margin_conflict"]>0).all()&(
                    x["margin_aligned"]<0).all()&(x["report_shift"]>0).all()
        q["screen"]=direction(q)&direction(b)&(q["margin_conflict"]>c["margin_conflict"]).all()&(
                     r["margin_conflict"].abs().mean()<.10)
    return out
