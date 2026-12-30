from ordered27 import *
from uses27 import probes
from corners27 import nominate,trial
from schedule27 import assay
from factors27 import factors
def checkpoint(tag,data):
    print(tag,data,flush=True)
    os.fsync(1)
def sweep(ring,cfg):
    k,=cfg['windows']
    w=[ring[k+i] for i in range(21)]
    u=frame()
    start=tick()
    a=t.stack([rows(i,u) for i in range(k,k+21)]).double()
    pair=t.stack([writers(w[j],u) for j in (0,20)])
    blind=receipt("front")['rows'][str(k)]['seal']
    assert blind==seal(a,pair,predict(a,pair,k))
    checkpoint('SEALED_HISTORICAL',blind)
    C,q,L,cal,inv,banks=probes(w,u)
    v=t.stack([writers(z,u) for z in w])
    length=v.norm(dim=-1)
    assert (length>0).all() and length.isfinite().all()
    a=t.cat((a,q),1)
    views=[(a,pair),(a*length[:,None],pair/length[[0,-1],:,None])]
    forecasts=[predict(x,z,k) for x,z in views]
    locked=[seal(x,z,f) for (x,z),f in zip(views,forecasts)]
    checkpoint('SEALED_AUXILIARY',locked)
    ready=tick()
    reports={};private={};truth=[]
    for name,(x,_),d,pr in zip(['raw','radial'],views,[v,v/length[:,:,None]],forecasts):
        reports[name],private[name],mask,s,b=measure(x,d,pr,u,k)
        truth.append(mask)
        checkpoint('REVEAL_'+name,reports[name]['truth'])
    assert sum(len(x['exception']) for r in private.values() for x in r.values())<=16384
    m=hist(*truth)
    selection=nominate(q,v,[x[128:] for x in truth],[{n:r[128:] for n,r in f.items()} for f in forecasts],k)
    checkpoint('SAMPLE',selection[-1]['seal'])
    use=tick()
    y=banks[0][1]
    test=trial(C,q,v,u,y,L,cal,*selection[:3])
    factors0=factors(C,u,L,cal,y)
    events=assay(C,L,w,u,banks,k)
    return dict(k=k,blind=blind,derived=locked,prepare=ready-start,reduce=use-ready,checks=guards(),
      scores=reports,conventions=m,selection=selection[-1],reader=inv,corners=test,factor=factors0,
      calibration=cal,schedule=events,analysis=tick()-start),private
