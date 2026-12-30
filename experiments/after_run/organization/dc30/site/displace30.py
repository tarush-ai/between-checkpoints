"""Same-parent and same-label matched next-step target displacement."""
from lab30 import *
def paired_exposure(w,x,after=None):
    # Four intact sequences. Every active prediction has its actual prefix and target.
    z,_=passnet(w,x,grad=False)
    del _
    Z=z[:,:-1].reshape(-1,384)
    Y=x[:,1:].reshape(-1)
    rows=[]
    for ix in ar(len(Y)).split(512):
        lp=nn.linear(Z[ix],w['ff_out.weight']).double().log_softmax(1)
        y=Y[ix]
        own=lp[ar(len(ix)),y]
        if after:
            rows.append(own);continue
        wrong=lp.scatter(1,y[:,None],-t.inf).softmax(1)
        peak=wrong.amax(1)
        concentration=wrong.square().sum(1)
        entropy=-(wrong*wrong.clamp_min(1e-100).log()).sum(1)
        U=w['ff_out.weight'].double()
        grad=wrong@U-U[y]
        rows.append(t.stack([-own,1-own.exp(),Z[ix].norm(dim=1),peak,concentration,entropy,
               grad.norm(dim=1),((grad*Z[ix]).sum(1)/Z[ix].norm(dim=1).clamp_min(1e-10))],1))
    return t.cat(rows)
def match(y,z):
    ix=z[:,0].argsort(stable=True)
    ids=ix[y[ix].argsort(stable=True)]
    size=t.unique_consecutive(y[ids],return_counts=True)[1]
    start=(size.cumsum(0)-size).repeat_interleave(size)
    loc=ar(len(y))-start
    first=(loc%2==0)&(loc+1<size.repeat_interleave(size))
    i=ar(len(y))[first];a,b=ids[i],ids[i+1]
    assert t.equal(y[a],y[b])
    good=(a//2047!=b//2047)&((a%2047-b%2047).abs()<=512)&((z[a,0]-z[b,0]).abs()<.05)
    return t.stack([a[good],b[good]],1)
def record(w,x,seed):
    z=paired_exposure(w,x)
    y=x[:,1:].flatten()
    pair=match(y,z)
    sel=pair[at(len(pair),seed)[:64]]
    if len(sel):
        flip=t.randint(0,2,(len(sel),1),device=D,generator=gen(seed+90))
        sel=sel.gather(1,(ar(2)+flip)%2)
    return z,sel,len(pair)
def conclude(w,x,before):
    z,sel,total=before
    target=paired_exposure(w,x,True)+z[:,0]
    value=t.cat((z,target[:,None]),1)
    d=value[sel[:,0]]-value[sel[:,1]]
    assert t.isfinite(d).all()
    return value[sel],dict(n=len(z),eligible=total,sampled=len(sel),motion=target.abs().mean(),sign=(target>0).sum(),
        contrast=d.abs().mean(0) if len(d) else None)
