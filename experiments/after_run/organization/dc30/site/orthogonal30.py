"""New implementation using backpropagation through every prefix, rather than the cached suffix."""
from lab30 import *
def vector(w,x,y,roster,original=None):
    with t.enable_grad():
        z,net=passnet(w,x,explicit=True)
        loss=nn.cross_entropy(nn.linear(z[:,-1],w['ff_out.weight']),y,reduction='sum')
        # Partial derivatives at actual intermediate leaves. Keep both halves of the learned read.
        backs=t.autograd.grad(loss,[a for l in range(16) for a in net[l][:3]])
    rows=[]
    for l in range(16):
        order=allowed(l);j=roster[l]
        valid(l,j)
        dH,dp,df=[v[:,-1] for v in backs[3*l:3*l+3]]
        dx=dH.double()
        X=net[l][0].detach()[:,-1].double()
        A=net[l][2].detach()[:,-1,order].double()
        U,V=[z[:,order].double() for z in dp.chunk(2,-1)]
        writer,P,g=params(w,l)
        p,q=[a[order] for a in (P.double()*g.double()).chunk(2)]
        r=(384/(X.square().sum(1,True)+.000384)).sqrt()
        adj=X*r
        left=U[:,:,None]*p
        left.addcmul_(V[:,:,None],q)
        reproj=(left@adj[:,:,None])/384
        via=(left-reproj*adj[:,None,:])*r[:,:,None]
        direct=via.square().sum(-1)
        # Algebra in normalized coordinates. Verify a non-power-of-two gauge.
        z0=X@p.T;z1=X@q.T
        def closed(u,v,a,b):
            m=u.square()*a.square().sum(1)+v.square()*b.square().sum(1)+2*u*v*(a*b).sum(1)
            return (m-((U*z0+V*z1)*r).square()/384*(1+r.square()*1.e-6))*r.square()
        proxy=closed(U*3,V/5,p/3,q*5)
        rel=(direct-proxy).abs().max()/direct.amax()
        assert rel<1e-9
        def summed(a):return a.view(6,8,-1).sum(1)
        def leaders(a):return summed(a).argsort(dim=1,stable=True,descending=True)[:,:147]
        S=leaders(direct);B=leaders(proxy)
        check=(S.sort(1).values!=B.sort(1).values).any(1)
        loc=t.searchsorted(order,j)
        ix=t.zeros_like(summed(direct),dtype=t.bool).scatter_(1,S,True)
        quiet=A.square().view(6,8,-1).sum(1).argsort(dim=1)[:,:147]
        def hits(v):return ix.gather(1,v).sum()
        propensity=ix[:,loc].view(6,-1).sum(0)
        # Dot term, versus energy alone, at a common physical use.
        D0=dx.square().sum(1)
        frac=(direct[:,loc]/D0[:,None]).mean(0)
        effect=1-(dx[:,None]-via[:,loc]).square().sum(-1)/D0[:,None]
        if original is not None:
            previous,cache=original
            assert t.equal(order[S[:,0]],T(previous[l]['high'],I))
            delta=(cache[l,:,15].double()-frac).abs().max()
            diff=(cache[l,:,16].double()-effect.mean(0)).abs().max()
        else:delta=diff=T(0.)
        rows.append(dict(l=l,bad=check.sum(),relative=rel,activation=hits(leaders(A.square())),
              quiet_now=hits(quiet),gradient=hits(leaders(df[:,order].double().square())),
              hits=t.stack([propensity[:32].sum(),propensity[32:40].sum(),propensity[40:].sum()]),
              delta=delta,diff=diff,norm=direct.mean(),signal=frac.mean(),signed=effect.mean(),flip=(effect<0).sum()))
    return rows
def summary(panels):
    rows=[v for a in panels for v in a['rows']]
    def all0(name):return t.stack([v[name] for v in rows])
    groups=6*len(rows)
    return dict(panels=panels,groups=groups,bad=all0('bad').sum(),relative=all0('relative').max(),
          hits=all0('hits').sum(0),chances=T([32,8,4])*groups,activation=all0('activation').sum(),
          quiet=all0('quiet_now').sum(),gradient=all0('gradient').sum(),possible=147*groups,
          norm_delta=all0('delta').max(),sign_delta=all0('diff').max(),
          rates=all0('hits').sum(0)/(T([32,8,4])*groups),
          ages=t.stack([t.stack([r['hits'] for r in a['rows']]).sum(0)/(T([32,8,4])*96) for a in panels]))
def run(item):
    x=natural()[96:144]
    distinct=x.unique(dim=0).size(0)
    from focus30 import units
    j=units(receipt('nom')['rows'])
    sets=[]
    for k in item['models']:
        sets.append(dict(k=k,rows=vector({n:v.double() for n,v in physical(k).items()},x[:,:31],x[:,31],j)))
        print('fixed',k,tick(),flush=True)
    return dict(**summary(sets),distinct=distinct)
