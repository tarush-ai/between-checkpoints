"""Restore the uncovered historical comparison at the prespecified reserve."""
import collect27 as primary27
from ordered27 import *
def sweep(ring,cfg):
    r,p=primary27.sweep(ring,cfg)
    u=frame()
    k=r['k']
    assert k==1680
    v=t.stack([writers(ring[i],u) for i in range(k,k+21)])
    a=t.stack([rows(i,u) for i in range(k,k+21)]).double()
    g=t.stack([(v*v[0]).sum(-1),(v*v[-1]).sum(-1)],1)
    y,n,_=literal(a,v)
    resid=(g-chord(g))[1:-1]
    scale=resid.abs().amax(0).float()
    scale=t.nextafter(scale,t.full_like(scale,t.inf)).clamp_min(1e-40)
    step=scale.double()/127
    code=(resid/step).round().to(t.int8)
    w=t.cat([octets(code.permute(2,0,1)),octets(scale.T)],1)
    p['centered']=w
    v0=w[:,:38].contiguous().view(t.int8).double().reshape(-1,19,2).permute(1,2,0)
    step0=w[:,38:].contiguous().view(t.float32).double().T/127
    m=chord(g)
    m[1:-1]+=v0*step0
    y0=score(a,m,n)
    eps=(a[2:]-a[:-2]).abs().sum(0)*.50000001*(a[0].abs()*step0[0]+a[-1].abs()*step0[1])
    eps+=1e-10*(1+n.abs()+a.abs().amax(0).square()*g[[0,-1]].abs().amax((0,1)))
    assert ((y0-y).abs()<=eps).all()
    b=.1*n+1e-10
    cert=safe(y0,eps,b)
    wrong=lab(y,b)!=lab(y0,b)
    assert not (wrong&cert).any()
    rot=T(r['scores']['raw']['code']['byte46']['old']['n'],I)[:2,:,0].sum(1)
    r['centered']=dict(n=y.numel(),bytes=w.numel(),checksum=pin(w),rotated=rot,
             deferred=(~cert).reshape(2,-1).sum(1),wrong=wrong.reshape(2,-1).sum(1))
    return r,p
