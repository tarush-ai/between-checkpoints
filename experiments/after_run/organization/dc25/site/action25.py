"""Full native MLP deletion at the last live use. Distinct readout for each task."""
from engine25 import *
dates=[29020,29040,29052]
tasks=[0,1,2,4]
historic=[8*1536+251,3*1536+915,3*1536+332,0,12*1536+373]
def panel(bank,j,names):
    ps=[bank[str(j)+part] for part in names]
    out={}
    for name in ps[0]:
        v=[p[name] for p in ps]
        if v[0] is None:out[name]=None
        elif name=='x':out[name]=t.cat([t.cat([x.chunk(2)[i] for x in v]) for i in [0,1]])
        else:out[name]=t.cat(v)
    return out
def measures(w,z,p,tv=False):
    # z includes a clean row plus edits, with families kept together.
    n=len(p['sign']);indices=ar(2*n)%n
    rows=[];variation=[];choice=[]
    for ix in ar(2*n).split(64):
        logits=nn.linear(z[:,ix],w['ff_out.weight'])
        assert logits.shape[-1]==50304
        y=p['target'][indices[ix]]
        pick=lambda idx:logits[:,ar(len(ix)),idx].double()
        top=pick(y)
        if p['foil'] is not None:
            a=top-pick(p['foil'][indices[ix]])
            choice.append(a>0)
        else:
            a=top-logits.double().logsumexp(-1)
            choice.append(logits.argmax(-1)==y)
        rows.append(a)
        if tv:
            prob=logits.double().softmax(-1)
            variation.append((prob-prob[:1]).abs().sum(-1)*.5)
    m=t.cat(rows,1)
    j=t.where(p['sign']>0,ar(n),ar(n)+n)
    real=m[:,j];alt=m[:,(j+n)%(2*n)]
    return real-alt,real,t.cat(choice,1)[:,j],(t.cat(variation,1)[:,j] if tv else None)
def controls(c,units,seed):
    out=[];match=[]
    for r,adr in enumerate(units.tolist()):
        l,u=divmod(adr,1536)
        z=c.prod[l]
        vector=t.stack([z.abs().mean(0),z.std(0),params(c.w,l)[0].norm(dim=0)],1).double().clamp_min(1e-10).log()
        allowed=visible()[l].clone()
        assert allowed[u]
        allowed[u]=False
        distance=((vector-vector[u])**2).sum(1).masked_fill(~allowed,t.inf)
        closest=distance.argsort(stable=True)[:4]
        allowed[closest]=False
        pool=allowed.nonzero().flatten()
        ctrl=pool[at(len(pool),seed+r)[0]]
        out.append(t.stack([T(u,I),closest[0],ctrl])+1536*l)
        match.append(vector[closest[0]]-vector[u])
    return t.stack(out),t.stack(match)
def scores(c,p,units,tv=False):
    n=len(p['sign'])
    layers=units[:,0]//1536
    out=t.empty(len(units),n,13,dtype=F,device=D)
    for layer in layers.unique().tolist():
        for r in (layers==layer).nonzero().flatten().split(3):
            members=units[r]%1536
            assert (units[r]//1536==layer).all()
            u,rev=members.flatten().unique(return_inverse=True)
            z=c.remove(layer,u)
            gap,live,hits,variation=measures(c.w,t.cat([c.clean[None],z]),p,tv)
            d=(gap[0]-gap[1:])[rev].view(len(r),3,n)
            delta=d[:,0]
            intact=(live[0]-live[1:])[rev[::3]]
            signed=c.prod[layer][:,members[:,0]].T.double()
            response=signed[:,:n]-signed[:,n:]
            dose=signed.abs().mean(1)*params(c.w,layer)[0][:,members[:,0]].norm(dim=0)
            placebo=delta*t.where((ar(n)//2)%2==0,1.,-1.)
            extend=lambda a:a.expand(len(r),n)
            vals=[response,delta,delta-d[:,1],delta-d[:,2],intact,placebo,d[:,1],extend(gap[0]),extend(live[0]),extend(hits[0]),extend(dose[:,None]),
                variation[1:][rev[::3]] if tv else t.zeros_like(delta),d[:,2]]
            out[r]=t.stack(vals,-1)
    assert t.isfinite(out).all()
    return out
def vote(x):
    mu=x.mean(-2)
    return (mu[...,1,None].sign()*mu[...,1:5]).amin(-1)-mu[...,6].abs()
def combine(w,bank,names,rosters,tv=False):
    res={}
    for j in tasks:
        p=panel(bank,j,names)
        c=End(w,p['x'])
        res[j]=scores(c,p,rosters[j],tv)
        for k in tasks:
            if (0 if k==4 else 4)==j:
                other=scores(c,p,rosters[k])
                res['other'+str(k)]=other[:,:,2].clone()
        del c
    for j in tasks:
        res[j][:,:,6]=res.pop('other'+str(j))
    return res
def competence(x,j):
    # [panel, family, statistic]
    lower=lambda a:a.mean(-1)-4*a.std(-1)/a.size(-1)**.5
    gap=x[...,7]
    if j==4:return (lower(gap)>.275)&(lower(x[...,8])>.275)&(x[...,9].mean(-1)>=.75)
    return (lower(gap)>0)&(lower(gap[...,::2])>0)&(lower(gap[...,1::2])>0)
