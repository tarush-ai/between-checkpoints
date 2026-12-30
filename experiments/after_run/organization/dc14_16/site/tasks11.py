"""Fixed prompts, causal hooks and gradients. All numerical work on CUDA."""
from math11 import *
from experiments.after_run.organization.dc_v1.effects import clean
from publicio import compile_texts
import re
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location("independent11",SITE/"oracle.py")
ind=module_from_spec(spec)
spec.loader.exec_module(ind)
def make(w):return dict(weights=w,architecture="dolma-swiglu-rope-v1",heads=12,layers=(len(w)-3)//6)
def take(x,bank,site=None):return x[ar(len(x)),bank["score"] if site is None else site]
def compile_bank(rows,lex):
    assert all(len(choices)==2 and gold in (0,1) for _,_,choices,gold in rows)
    texts=list(dict.fromkeys(s for a,b,c,_ in rows for s in (a,b,a+c[0],a+c[1],a+".")))
    codes=compile_texts(texts,lex)
    seq=[]
    for a,b,choices,gold in rows:
        aa,bb=codes[a],codes[b]
        assert aa[:len(bb)]==bb and 0<len(bb)<=len(aa) and codes[a+"."][:-1]==aa
        alt=[codes[a+y] for y in choices]
        assert all(y[:-1]==aa for y in alt)
        seq.append((codes[a+"."],len(aa)-1,len(bb)-1,[alt[gold][-1],alt[1-gold][-1]]))
    width=max(len(y[0]) for y in seq)
    n=len(seq)
    ids=T([y[0]+[0]*(width-len(y[0])) for y in seq],I)
    pos=T([[q,r] for _,q,r,_ in seq],I)
    return dict(ids=ids,valid=ar(width)<(pos[:,:1]+2),score=pos[:,0],sites={"evidence":pos[:,1]},
        answers=T([v[-1] for v in seq],I),order=ar(2).expand(n,2))
def subset(z,ix):
    return {k:({n:a[ix] for n,a in v.items()} if isinstance(v,dict) else v[ix]) for k,v in z.items()}
def join(q):
    return {k:({n:t.cat([u[k][n] for u in q]) for n in v} if isinstance(v,dict) else t.cat([u[k] for u in q])) for k,v in q[0].items()}
def lexicon(lex,split,n):
    pool=sorted(v[1:] for v in lex["vocab"] if re.fullmatch("Ġ[a-z]{3,8}",v))
    # One permutation with nonoverlapping contiguous slices for every split.
    extra={13:(6,32),14:(3,32),15:(4,32),16:(5,32)}
    if split in extra:
        assert n<=32
        slot,offset=extra[split]
        start=(slot*64+offset)*16
    else:
        assert n<=({3:16,4:16,5:32,6:32,12:32}.get(split,64))
        start=split*64*16
    assert start+n*16<=len(pool),(split,n,len(pool))
    sel=at(len(pool),731011)[start:start+16*n].view(n,16)
    return [[pool[i] for i in line] for line in sel.tolist()]
def dual(lex,split,n=64,mode="dual",width=4):
    families=lexicon(lex,split,n)
    out=[]
    assert 2<=width<=5
    for words in families:
        keys=[" ".join(words[i:i+width]) for i in (0,5)]
        vals=[[" "+v for v in words[i:i+2]] for i in (10,12)]
        for i in (0,1):
            for j in (0,1):
                for q in (0,1):
                    bits=[i,j]
                    a="Read." if mode!="nuisance" else "Look."
                    for z in ((1,0) if mode=="reverse" else (0,1)):
                        if mode=="solo" and z!=q:continue
                        label=vals[z][bits[z]] if mode!="null" else " "+words[14+z]
                        a+=" "+keys[z]+label+"."
                    out.append((a+" "+keys[q],a,vals[q],bits[q]))
    bank=compile_bank(out,lex)
    n0=bank["ids"].shape[1]
    if mode!="solo":
        ix=ar(len(out))[::2]
        mask=ar(n0)<=bank["sites"]["evidence"][ix,None]
        assert (mask&(bank["ids"][ix]!=bank["ids"][ix+1])).sum()==0
        assert bank["score"].unique().numel()==1 and bank["sites"]["evidence"].unique().numel()==1
    return bank
def stats(logits,z):
    y=logits.double()
    pair=y.gather(1,z["answers"])
    p=t.logsumexp(y,1)
    return t.stack([p-pair[:,0],pair[:,0]-pair[:,1],(y>pair[:,:1]).sum(1).double()+1,p],1)
def check(w,z,apply=clean.unchanged,at=None,dose=0,layer=None,unit=None):
    with t.no_grad():
        a=clean.forward(make(w),z,apply)["logits"]
        b=ind.run(w,z["ids"],z["score"],z["answers"],make(w)["layers"],12,at,dose,layer,unit)[0]
        e=t.stack([(a-b["vocabulary"]).abs().max(),(stats(a,z)[:,0]+b["logp"][:,0]).abs().max()])
        assert e.max()<=5e-5,e
        return e
def forward(w,z,hook=clean.unchanged,capture=()):
    return clean.forward(make(w),z,hook,capture)
def edit(layer,units,site,dose=1,donor=None):
    def hook(l,p,x):
        if l!=layer or p!="product":return x
        v=x.clone()
        rows=ar(len(v))
        if isinstance(units,int):
            v[rows,site,units]=x[rows,site,units]*(1-dose) if donor is None else donor
        else:
            v[rows[:,None],site[:,None],units]*=1-dose
        return v
    return hook
def capture(w,z,layers=(2,8),field="evidence",flip=False):
    # Only the input embedding needs a gradient. Saved weight tensors stay immutable.
    v=dict(w)
    v["wte.weight"]=v["wte.weight"].detach().requires_grad_()
    ports=("mlp_input","up","gate","product","boundary")
    cap=[(l,f) for l in layers for f in ports]
    result=forward(v,z,capture=cap)
    trace=result["trace"]
    score=stats(result["logits"],z)
    loss=score[:,0]+(score[:,1] if flip else 0)
    prod=[trace[l,"product"] for l in layers]
    grads=t.autograd.grad(loss.sum(),prod,retain_graph=True)
    d={}
    ix=ar(len(z["score"]))
    site=z["sites"][field] if field else z["score"]
    for l,p,b in zip(layers,prod,grads):
        X=trace[l,"mlp_input"]
        name=f"blocks.{l}."
        reader=w[name+"ff_proj.weight"]
        gain=w[name+"ff_norm.weight"]
        writer=w[name+"ff_out.weight"].T
        x=X[ix,site].detach()
        pair=t.cat([trace[l,a][ix,site].detach() for a in ["up","gate"]],1)
        dot=b[ix,site].detach()
        av,bv=gate(pair)
        f=coeff(x,reader,gain)
        J=local(f,av,bv,x.shape[1])
        g=dot.double().square()*J
        d[l]=dict(G=g,B=dot.double().square(),s=p[ix,site].detach().double(),x=x,pair=pair,b=dot,
                 norm=writer.double().square().sum(1),J=J)
        # Independent native selected VJPs, same site and source, audited in fixed layout.
        for j in range(2):
            address=(int(slots(l)[j]) if "dataset" in h.inputs else int(at(reader.shape[0]//2,l+333)[j]))
            mask=t.zeros_like(p)
            mask[ix,site,address]=dot[:,address]
            direct=t.autograd.grad(p,X,mask,retain_graph=True)[0][ix,site].double()
            out=direct.square().sum(1)
            assert ((out-g[:,address]).abs()<=1e-20+.01*out).all()
    return d,score.detach(),result["hidden"].detach(),result["logits"].detach()
def vectors(w,c,l,idx):
    k=f"blocks.{l}."
    reader=w[k+"ff_proj.weight"].double()
    gain=w[k+"ff_norm.weight"].double()
    up,gt=reader.chunk(2)
    writer=w[k+"ff_out.weight"].T[idx].double()
    a,b=gate(c["pair"])
    x=c["x"].double()
    r=(x.square().mean(-1,True)+1e-6).rsqrt()
    v=(a[:,idx,None]*up[idx]+b[:,idx,None]*gt[idx])*gain
    dx=(v-x[:,None,:]*(x[:,None,:]*v).mean(-1,True)*r[:,None,:].square())*r[:,None,:]
    msg=dx*c["b"][:,idx,None]
    assert t.allclose(msg.square().sum(-1),c["G"][:,idx],rtol=1e-8,atol=1e-19)
    return c["s"][:,idx],writer,msg

