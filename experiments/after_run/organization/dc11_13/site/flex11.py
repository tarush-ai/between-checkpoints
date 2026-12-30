"""Discovery follow-up. Same information and guard as bend11, multiple subchains."""
from bend11 import *
def change(v,a,net,j,k,polarity):
    x=unit(v[j])
    y=v[k]-dot(x,v[k])*x
    y=unit(y)
    def project(w):
        w=w-dot(x,w)*x
        w=w-dot(y,w)*y
        return w-dot(x,w)*x
    z=v[j+1:k]
    var=(z*(a[j+2:k+1]-a[j:k-1])[...,None]).sum(0)
    f,g=project(var),project(net)
    ray=unit(unit(f)-polarity*unit(g))
    ray=unit(project(ray))
    # Avoid an unstable axis when the desired alignment is already attained.
    eff=polarity*dot(f,g)
    keep=(f.norm(dim=-1,keepdim=True)*g.norm(dim=-1,keepdim=True)-eff)>1e-18
    z.sub_(2*dot(z,ray)*ray*keep)
def search(v,a):
    raw,net=gap(v,a)
    r=dot(net,net).squeeze(-1)
    thresholds=.1*r+1e-10
    use=r.sqrt()>.1*t.stack([z[z>0].median() for z in r[:,:512].sqrt()])[:,None]
    experiments=[]
    for sign in (-1,1):
        y=v.clone()
        steps=[]
        for rep in range(5):
            # A fixed sequence independent of all success/failure flags.
            for i in range(2,20):change(y,a,net,0,i,sign)
            for i in range(18,0,-1):change(y,a,net,i,20,sign)
            for i in range(19):change(y,a,net,i,i+2,sign)
            for w in (5,10):
                for i in range(rep%2,21-w,2):change(y,a,net,i,i+w,sign)
            z,d=gap(y,a)
            assert t.equal(net,d) and t.equal(y[[0,-1]],v[[0,-1]])
            radius=(v.norm(dim=-1)-y.norm(dim=-1)).abs().max()
            chord=(v.diff(dim=0).norm(dim=-1)-y.diff(dim=0).norm(dim=-1)).abs().max()
            assert radius<1e-10 and chord<1e-10
            assert (sign*(z-(steps[-1][0] if steps else raw))).min()>-1e-9
            steps.append((z,radius,chord))
            tick()
        experiments.append((steps,y))
    lo,hi=[entry[0][-1][0] for entry in experiments]
    margin=t.minimum(-lo,hi)
    possible=use&(margin>thresholds)
    def count(q):return t.stack([q[:,:512].sum(1),q[:,512:].sum(1)])
    case=(margin/r.clamp_min(1e-30)).masked_fill(~use,-t.inf).flatten().argmax()
    i,j=case//520,case%520
    twins=t.stack([f[1][:,i,j] for f in experiments])
    independent=[]
    for u in twins:
        product=a[:,i,j,None]
        real=(product[-1]*u[-1]-product[0]*u[0])
        va=(u.diff(dim=0)*(product[1:]+product[:-1])).sum(0)/2
        d0=(real-va).square().sum()-va.square().sum()
        independent.append(d0)
    assert t.allclose(t.stack(independent),t.stack([lo[i,j],hi[i,j]]),rtol=1e-9,atol=1e-12)
    verify=t.stack([t.stack(t0[1:]) for entry in experiments for t0 in entry[0]]).amax(0)
    return dict(positive=count(possible),both=count(use&(margin>1e-10)),measured=count(possible&(raw.abs()>thresholds)),
        verified=verify,site=i,slot=j,raw=raw[i,j],net=r[i,j],witness=t.stack(independent),clearance=margin[i,j]/r[i,j]),twins
def run(s):
    out=[];body={}
    for k in policy.DATES:
        q=prior("dense"+str(k))
        v=q["direction"][:,None].expand(-1,2,-1,-1)
        for m in (0,1):
            x=unit(v) if m else v
            a=q["a"]*v.norm(dim=-1) if m else q["a"]
            dat,twins=search(x,a)
            body[k,m]=dict(packet=dat,twins=twins)
            emit("TWINS",[k,m,dat])
            out.append(dat)
    def total(d):return t.stack([v[d] for v in out]).view(7,2,2,2).sum(0)
    return {k:total(k) for k in ("positive","both","measured")},body

