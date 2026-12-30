"""Two held paired tasks and a time-matched finite deletion panel."""
from bench18 import *
def bank(seed):
    xy=[menus(0,j,32,seed)[:2] for j in (0,1)]
    x,y=[t.cat(q) for q in zip(*xy)]
    assert len(x.unique(dim=0))==128
    return x,y
def choice(B):
    ids=allowed(5)
    return ids[at(len(ids),310054)[:32]]
def reader(w,xy,ids):
    x,y=xy
    with t.no_grad():e=End(w,x)
    with t.enable_grad():
        z=e.before[6].detach().requires_grad_()
        pol=e.suffix(5,z)
        ce=nn.cross_entropy(nn.linear(pol,w['ff_out.weight']),y[:,0],reduction='sum')
        c=t.autograd.grad(ce,z)[0]
    return (c.double()[:,:,None]*e.prod[5][:,None,ids].double()).reshape(2,64,384,32).mean(1)
@t.no_grad()
def panel(B,xy,ids,base=None,finite=True):
    w=model(B.tr);x,y=xy
    e=End(w,x)
    lp=dist(w,e.clean)
    pairs=lp.gather(1,y)
    ce=-pairs[:,0];gap=pairs[:,0]-pairs[:,1]
    correct=(gap>0).double().view(2,32,2).mean(1)
    tv=(lp.exp()-base.exp()).abs().sum(1)/2 if base is not None else t.zeros_like(ce)
    summary=t.cat([t.stack([ce,gap,tv],1).view(2,64,3).mean(1),correct],1)
    edits=[]
    if finite:
        for a in ids.split(4):
            z=e.remove(5,a)
            scores=nn.linear(z,w['ff_out.weight']).double()
            loss=scores.logsumexp(-1)-scores[:,ar(len(y)),y[:,0]]
            edits.append((loss-ce).view(len(a),2,64).mean(-1).T)
    return summary,lp.float(),t.cat(edits,1) if edits else None,ce.view(2,32,2).mean(-1)
def forecast(P,rival,truth,last):
    # P, rival: tasks x columns. Score orders without filtering ambiguous effects.
    x=t.stack([t.zeros_like(P),last,rival,P])
    return dict(correct=(.5+.5*x.sign()*truth.sign()).mean(2),mae=(x-truth).abs().mean(2),
      best=x.abs().argmax(2),winner=truth.abs().argmax(1),moved=truth.abs().mean(1),
      largest=truth.abs().amax(1),above=(truth.abs()>.001).sum(1))
