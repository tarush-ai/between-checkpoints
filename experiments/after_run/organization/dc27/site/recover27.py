"""Replay only the union of still-deferred original-threshold cells.
Refine against the same physical labels. Relative enclosure uses positive sums
of magnitudes before cancellation. Keep any unresolved cell deferred.
"""
from ordered27 import *
from uses27 import End,bank
def sweep(ring,cfg):
    k,=cfg['windows'];u=frame()
    saved=receipt('first')['science']
    assert saved['k']==k
    codes=prior('first')
    basis='raw' if k==1680 else 'radial'
    w=[ring[j] for j in range(k,k+21)]
    x,y=bank(0)
    a=[]
    for i,m in enumerate(w):
        cc=End(m,x)
        a.append(t.cat([rows(k+i,u),t.cat([cc.prod[l][:64,u[l]] for l in range(16)],1)]))
    a=t.stack(a).double()
    v=t.stack([writers(q,u) for q in w])
    if basis=='radial':
        scale=v.norm(dim=-1)
        a=a*scale[:,None];v=v/scale[:,:,None]
    assert pin(a)==saved['derived'][int(basis=='radial')]['a']
    actual,n,_=literal(a,v)
    guard=.1*n+1e-10
    target=lab(actual,guard)
    assert pin(target)==saved['scores'][basis]['truth']
    n2,_=surface(a,v)
    g=t.stack([(v*v[0]).sum(-1),(v*v[-1]).sum(-1)],1)
    outcomes={};ind=[]
    for tag in ('byte46','S6'):
        r=codes[basis][tag]
        s,err=interval(a,r['data'],g[[0,-1]],n2)
        z,eps=repair(s,err,r['exception'])
        ok=safe(z,eps,guard)
        location=(~ok).nonzero()
        assert len(location)==1 and t.equal(lab(z,guard)[ok],target[ok])
        i,j=location[0]
        assert i//64==int(k==1680)
        values=a[:,i,j];vectors=v[:,j]
        alpha=values.diff()[:,None]*(vectors[1:]+vectors[:-1])*.5
        beta=(values[1:]+values[:-1])[:,None]*vectors.diff(dim=0)*.5
        # Independent reversed summation of trapezoid increments and dot-product score.
        left=alpha.flip(0).sum(0);right=beta.flip(0).sum(0)
        net=values[-1]*vectors[-1]-values[0]*vectors[0]
        check=(net*(left-right)).sum()
        band=.1*net.square().sum()+1e-10
        # gamma for 20 sequential 2-term products plus a 384-term squared-norm reduction
        # is below 1e-12 in binary64. Allow 1e-11 with absolute increment sums,
        # including the guard and subtraction, treating the supplied doubles as data.
        length=(alpha.abs()+beta.abs()).sum(0)
        radius=1e-11*(length.square().sum()+net.square().sum()+band)
        assert (actual[i,j]-check).abs()<=radius
        done=safe(check,radius,band)
        assert lab(check,band)==target[i,j]
        ind.append(t.stack([check,band,radius]))
        outcomes[tag]=dict(site=i%64,panel=i//64,layer=j//96,unit=u.flatten()[j],actual=actual[i,j],
           second=check,bound=radius,margin=check.abs()-band,guard=band,certified=done,calls=target.numel(),
           old=eps[i,j],sign=target[i,j],uncertain=(~ok).sum())
    return dict(k=k,mode=basis,results=outcomes),dict(verified=t.stack(ind))
