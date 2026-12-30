"""Price input support and test design feasibility. Do not grant any outcome."""
from common11 import *
def run(item):
    adm=prior('admit')
    known=t.isin(ar(29053),T(adm['visible'],I))
    holds=(~known).long().cumsum(0)
    restarts=T(adm['restarts'],I)
    saved=t.isin(ar(29053),T(adm['legal'],I))
    s=ar(29053);restart=t.where(t.isin(s,restarts),s,0).cummax(0).values
    frame=prior('census')
    quiet=visible()&~frame['ever'].view(16,1536)
    count=quiet.sum(1)
    summaries=[];pool=[]
    for task in range(5):
        q=t.frombuffer(bytearray(h.raw('runs'+str(task))),dtype=t.int32).cuda().reshape(-1,6).long()
        q=q[q[:,2]-q[:,1]>=2]
        u,a,b=q[:,:3].T
        flags=frame['flags'][str(task)+'phase20']
        missed=flags&2==0
        l=((a-4)//20*20).clamp(0,29052)
        r=((b+4+19)//20*20).clamp(0,29052)
        ok=missed&(l>0)&(l<a-3)&(r>b+3)&saved[l]&saved[r]&(holds[l]==holds[r])
        end=restart[l]
        valid=ok&(end>0)&(holds[end]==holds[l])&(count[u//1536]>0)
        allowed=valid&(l//9684==r//9684)
        summaries.append(dict(task=task,missed=missed.sum(),bracket=ok.sum(),supported=valid.sum(),complete=allowed.sum()))
        pool.append(t.stack([ar(len(a))[allowed],u[allowed],l[allowed],r[allowed],end[allowed],t.full_like(a[allowed],task)],1))
    union=t.cat(pool);draw=[];prob=[]
    for third in range(3):
        bank=union[union[:,2]//9684==third]
        draw.append(bank[at(len(bank),259001+third)[:12]])
        prob.append(dict(third=third,total=len(bank),draw=len(draw[-1])))
    q=t.cat(draw);restart_key,ix=q[:,4].unique(return_inverse=True)
    use=(s>=q[:,4,None])&(s<q[:,3,None])
    assert known[use.any(0)].all()
    # Full path including equality witness at right save. Silent gaps are disallowed.
    steps=use.any(0).sum()
    counts=t.bincount(ix).double()
    estimates=[]
    for rate in [.01,.10,.50]:
        for usable in [.5,.8,1.]:
            g=gen(259902+len(estimates))
            z=t.rand(2000,len(restart_key),device=D,generator=g)<rate
            mask=t.rand(2000,len(q),device=D,generator=g)<usable
            hits=(z[:,ix]&mask).sum(1)
            n=mask.sum(1)
            a=hits/n.clamp_min(1)
            grouped=t.zeros_like(z,dtype=F).scatter_add_(1,ix.expand(2000,-1),mask.double())
            effective=n.double().square()/grouped.square().sum(1).clamp_min(1)
            crit=1.96**2/effective.clamp_min(1.)
            center=(a+.5*crit)/(1+crit)
            half=((a*(1-a)+crit/4)*crit).sqrt()/(1+crit)
            estimates.append(dict(rate=rate,usable=usable,no_hits=(hits==0).sum(),effective=effective.mean(),coverage=((center-rate).abs()<=half).double().mean(),halfwidth=half.mean()))
    tariff=1.6807045891570547*1.2
    return dict(tasks=summaries,prices=prob,windows=len(q),dates=q[:,2:5],distinct_neurons=q[:,1].unique().numel(),
        distinct_parents=len(counts),effective_parents=counts.sum()**2/counts.square().sum(),aggregate=(q[:,3]-q[:,4]).sum(),
        union=steps,seconds=steps*tariff,replay_usd=steps*tariff*4.16296296/3600,quiet=count,
        within_cap=steps<=3600,sim=estimates,qualified=sum(r['passed'] for r in h.doc('receiptcal')['cases']))
