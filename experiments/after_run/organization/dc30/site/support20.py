"""Pre-treatment support only. No post-update outcome enters the eligibility rule."""
from engine30 import *
def code(z):
    result=z[...,0]
    for i in range(1,4):result=result*50304+z[...,i]
    return result
def qualifier(x,m,u,f,ce,seed):
    a,b=[y.unfold(1,5,1).reshape(-1,5) for y in (x,u)]
    q,r=code(a),code(b)
    def unique(key):
        s,order=key.sort()
        return order[(s!=s.roll(1))&(s!=s.roll(-1))]
    src,dst=unique(q),unique(r)
    d=dst[r[dst].argsort()]
    pos=t.searchsorted(r[d],q[src]).clamp_max(len(d)-1)
    j=d[pos]
    together=r[j]==q[src]
    answer=together&(a[src,4]==b[j,4])
    ok=answer&m[src//2044,0]&f[j//2044,0]
    i=src[ok];j=j[ok]
    assert t.equal(a[i],b[j])
    # Require a different eight-token prefix and an explicit boundary for separate
    # document tracking at the next gate. Token IDs alone are not provenance.
    longer=(i%2044>=8)&(j%2044>=8)
    diff=(x[i[:,None]//2044,(i[:,None]%2044+ar(8)-8).clamp_min(0)]!=u[j[:,None]//2044,(j[:,None]%2044+ar(8)-8).clamp_min(0)]).any(1)
    distinct=longer&diff
    target=a[i,4]
    losses=ce[i//2044,i%2044+3]
    order=losses.argsort(stable=True)
    order=order[target[order].argsort(stable=True)]
    v,counts=t.unique_consecutive(target[order],return_counts=True)
    mult=counts.repeat_interleave(counts)
    z=ar(len(order))
    offset=z-(counts.cumsum(0)-counts).repeat_interleave(counts)
    l=z[(offset%2==0)&(offset+1<mult)]
    pairs=t.stack([order[l],order[l+1]],1)
    def different(idx):return idx[:,0]!=idx[:,1]
    def close(v,delta):return (v[:,0]-v[:,1]).abs()<delta
    gate=(distinct[pairs].all(1)&different(i[pairs]//2044)&different(j[pairs]//2044))
    gate2=gate&close(losses[pairs],.25)&close(i[pairs]%2044,512)
    # Third-party analogue with distinct 4th predecessor, same trailing 3 and answer.
    y=code(b[:,1:]);ys,order=y.sort()
    key=code(a[i,1:])
    lo=t.searchsorted(ys,key);hi=t.searchsorted(ys,key,right=True)
    source=ar(len(i)).repeat_interleave(hi-lo)
    out=order[ar(len(source))+(lo-(hi-lo).cumsum(0)+(hi-lo))[source]]
    good=(b[out,0]!=a[i[source],0])&f[out//2044,0]&(out//2044!=j[source]//2044)
    hit=t.full_like(i,len(b))
    hit.scatter_reduce_(0,source[good],out[good],reduce='amin')
    both=(hit[pairs]<len(b)).all(1)
    support=gate2&both&different(hit[pairs]//2044)
    actual=support&(losses[pairs]<2).all(1)
    # Choose a pilot only from the support frame. No deletion effects opened.
    ids=ar(len(pairs))[actual]
    chosen=ids[at(len(ids),seed)[:1]]
    cp=pairs[chosen]
    stats=t.stack([T(len(a)),T(len(src)),together.sum(),answer.sum(),ok.sum(),distinct.sum(),T(len(pairs)),
        gate.sum(),gate2.sum(),support.sum(),actual.sum(),T(len(v)),T(len(target.unique())),T(len(r.unique()))])
    return stats,dict(i=i[cp],j=j[cp],hom=hit[cp],loss=losses[cp],pool=len(ids))
