"""Explicit indistinguishable chains. No weights are loaded into a model."""
from common11 import *
def dot(x,y):return (x*y).sum(-1,True)
def unit(v):return v/v.norm(dim=-1,keepdim=True).clamp_min(1e-80)
def gap(v,a):
    da=a.diff(dim=0)[:,:,:,None]
    net=v[-1]*a[-1,:,:,None]-v[0]*a[0,:,:,None]
    p=((v[1:]+v[:-1])*da*.5).sum(0)
    q=(v.diff(dim=0)*(a[1:]+a[:-1])[:,:,:,None]*.5).sum(0)
    assert (p+q-net).abs().max()<1e-10
    return (dot(p,p)-dot(q,q)).squeeze(-1),net
def possible(v,a):
    raw,net=gap(v,a)
    k=len(v)
    # The variable part of 2 P dot net is sum (a[t+1] - a[t-1]) v[t] dot net.
    var=((a[2:]-a[:-2])[:,:,:,None]*v[1:-1]).cumsum(0)
    p=unit(v[:1])
    r=v[2:]-dot(v[2:],p)*p
    assert r.norm(dim=-1).min()>1e-15
    q=unit(r)
    def project(x):
        y=x-dot(x,p)*p
        y=y-dot(y,q)*q
        return y-dot(y,p)*p
    f,g=project(var),project(net)
    # Extremal dot change from a rotation, realized by reflection.
    d=dot(f,g).squeeze(-1)
    half=f.norm(dim=-1)*g.norm(dim=-1)
    ref=raw-d
    return t.stack([ref-half,ref+half]),f,g
def construct(v,a):
    actual,net=gap(v,a)
    norm=dot(net,net).squeeze(-1)
    steps=len(v)-1
    options=[]
    for y,z in ((v,a),(v.flip(0),a.flip(0))):
        bound,b,c=possible(y,z)
        assert ((bound[0]<=actual+1e-10)&(bound[1]>=actual-1e-10)).all()
        for side in (0,1):
            u=bound[side]
            loc=u.argmin(0) if not side else u.argmax(0)
            j=ar(2)[:,None]
            i=ar(v.shape[2])
            ray=unit(unit(b[loc,j,i])+(1 if not side else -1)*unit(c[loc,j,i]))
            anchor=unit(y[0])
            end=y[loc+2,j,i]
            other=unit(end-anchor*dot(end,anchor))
            for _ in range(2):
                ray=ray-anchor*dot(anchor,ray)-other*dot(other,ray)
            ray=unit(ray)
            mask=(ar(steps+1)[:,None,None]>0)&(ar(steps+1)[:,None,None]<loc+2)
            path=y-2*dot(y,ray)*ray*mask[...,None]
            assert t.equal(path[[0,-1]],y[[0,-1]])
            def dn(p):return p.norm(dim=-1)
            radius=(dn(path)-dn(y)).abs().max()
            chord=(dn(path.diff(dim=0))-dn(y.diff(dim=0))).abs().max()
            assert radius<1e-10 and chord<1e-10,(radius,chord)
            got,_=gap(path,z)
            delta=(got-u[loc,j,i]).abs().max()
            assert delta<1e-9,delta
            options.append((got,loc+2,t.stack((radius,chord,delta))))
    best=t.stack([p[0] for p in options]+[actual])
    lo,li=best.min(0)
    hi,ri=best.max(0)
    size=t.stack([z[z>0].median() for z in norm[:,:512].sqrt()])[:,None]
    good=norm.sqrt()>.1*size
    tol=.1*norm+1e-10
    amb=(lo<-tol)&(hi>tol)&good
    signed=(lo< -1e-10)&(hi>1e-10)&good
    def counts(x):
        return t.stack([x[:,:512].sum(1),x[:,512:].sum(1)])
    def example():
        margin=t.minimum(-lo,hi)/norm.clamp_min(1e-30)
        j,i=t.where(margin.masked_fill(~good,-t.inf)==margin[good].max())
        b,r=j[0],i[0]
        return dict(site=b,index=r,net=norm[b,r],gaps=best[:,b,r],
            pivots=t.stack([p[1][b,r] for p in options]),relative=margin[b,r])
    return dict(total=counts(good),either=counts(signed),both=counts(amb),orig=counts(amb&(actual.abs()>tol)),
          max=t.stack([p[2] for p in options]).amax(0),example=example())
def run(s):
    out=[]
    for k in policy.DATES:
        p=prior("dense"+str(k))
        v=p["direction"][:,None].expand(-1,2,-1,-1)
        a=p["a"]
        radius=v.norm(dim=-1)
        for mode in (0,1):
            z=v if not mode else unit(v)
            y=a if not mode else a*radius
            neg=construct(z[:3],y[:3])
            assert neg["either"].sum()==0
            row=construct(z,y)
            emit("FLEX",[k,mode,row,neg])
            out.append(row)
            tick()
    def counts(m,sel):
        cells=[r[m] for j,r in enumerate(out) if policy.DATES[j//2] in sel]
        return t.stack(cells).view(-1,2,2,2).sum(0)
    return {n:{m:counts(m,sel) for m in ("total","either","both","orig")} for n,sel in [("all",policy.DATES),("later",policy.LIVE)]},out

