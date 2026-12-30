"""Whole-task holdout. Every policy pays for the same fixed screen and five inspections."""
from uses27 import *
def calendars(screen,effect,k):
    # Online policies. At slot j only unedited screen through j-1 and visited effects are available.
    # One calendar per task-panel, measuring every prompt together.
    choices=[]
    for tag in ['uniform','midpoint','random','age','schedule','prior','lag','mixed','persistence']:
        dates=[0]
        seed=at(19,k+2712)[:3].sort().values+1
        for j in range(1,20):
            m=len(dates)
            if m>=4:break
            d=dates[-1]
            speed=(screen[j-1]-screen[max(0,j-2)]).abs().mean()
            go= j>=20-(4-m)
            if tag=='uniform':go|=j in [5,10,15]
            if tag=='midpoint':go|=j in [9,10,11]
            if tag=='random':go|=bool((seed==j).any())
            if tag=='age':go|=j in ([2,6,13] if k<9680 else [6,13,18])
            if tag=='schedule':go|=(j+k)%6==2
            if tag=='prior':go|=j-d>=(3 if (effect[d].abs()<.006).double().mean()>.3 else 6)
            if tag=='lag':go|=j-d>=6 or (j-d>=2 and speed>.02)
            if tag=='mixed':go|=(j==int(seed[1]) or j-d>=6 or (j-d>=3 and speed>.02))
            if tag=='persistence':go|=j<=3
            if go:dates.append(j)
        dates.append(20)
        assert len(dates)==5
        choices.append((tag,dates))
    return choices
def scoreplan(y,times):
    # A truth event is an adjacent resolved flip. One visit bracket can recover at most one.
    r=y.sign()*(y.abs()>.001)
    truth=(r[1:]*r[:-1]<0)
    event=t.zeros_like(truth)
    n=miss=width=delay=false=0
    cols=[]
    for i,j in zip(times,times[1:]):
        candidate=r[i]*r[j]<0
        actual=truth[i:j]
        hit=candidate&actual.any(0)
        pos=actual.long().argmax(0)
        event[i:j]=hit&(ar(j-i)[:,None]==pos)
        n+=hit.sum();width+=hit.sum()*(j-i)
        delay+=((j-i-1-pos)*hit).sum()
        false+=(candidate&~hit).sum()
        cols.append([i,j])
    # Independent match count using the first admissible event in each non-overlapping bracket.
    direct=t.stack([(truth[i:j].sum(0)>0)&(r[i]*r[j]<0) for i,j in cols]).sum()
    assert direct==n==event.sum()
    return t.stack((truth.sum(),n,truth.sum()-n,false,width,delay,
              (~truth.any(0)).sum(),((r[0]*r[-1]>0)&truth.any(0)).sum(),(r==0).sum())),event.sum(0).reshape(32,2).sum(1)
def assay(C,L,w,u,banks,k):
    out={}
    for task,(x,y) in enumerate(banks):
        begin=tick()
        cc=C if not task else [End(z,x) for z in w]
        lp=L if not task else t.stack([clean(c,y) for c in cc])
        cal=(lp[:,64:,2]>0).reshape(21,32,2).sum(1)
        prep=tick()
        l=11
        effect=[];tv=[];sham=[]
        for j,c in enumerate(cc):
            f=c.prod[l].clone(); f[:,u[l,:32]]=0
            z=c.change(l,t.stack((f,c.prod[l])))
            p=nn.linear(z[:,:64],w[j]['ff_out.weight']).double().log_softmax(-1)
            tv.append(.5*(p[0].exp()-p[1].exp()).abs().sum(-1))
            q=p.gather(-1,y[None,:64,:1].expand(2,-1,1)).squeeze(-1)
            sham.append((q[1]-lp[j,:64,0]).abs().max())
            effect.append(q[1]-q[0])
        e=t.stack(effect);tim=tick()
        plans=calendars(lp[:,:64,0],e,k)
        counts={};recovered={}
        for tag,dates in plans:
            counts[tag],recovered[tag]=scoreplan(e,dates)
        sig=e.sign()*(e.abs()>.001)
        valid=(cal>=24).all()&(t.stack(sham).max()<.0005)
        # Successive carry, including quiet periods and all deferrals. Endpoints always inspected.
        chosen=ar(21)[:,None]%5==0
        last=ar(21)//5*5
        grant=(e[last].abs()>.005)&~chosen
        wrong=(sig!=sig[last])&grant
        sel=t.stack([grant.sum(),wrong.sum(),(~grant).sum(),(~grant).any(-1).sum(),
             (grant&(sig==0)).sum(),(grant&(sig*sig[last]<0)).sum(),(sig==0).sum()])
        extra=t.stack([scoreplan(e,[0,j,20])[0][1] for j in range(1,20)])
        out[str(task)]=dict(n=counts,dates=dict(plans),clean=cal,ok=valid,sham=t.stack(sham).amax(),
                seconds=[prep-begin,tim-prep,tick()-tim],selective=sel,extra=extra,
                total=t.stack(tv).sum(),by_family=recovered,truth=(sig[1:]*sig[:-1]<0).sum(0).reshape(32,2).sum(1),
                endpoints=scoreplan(e,[0,20])[0],effect=pin(e),paths=sig.to(t.int8))
    return out
