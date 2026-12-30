"""One-look design-weighted H3 and separate fixed-site deletion census."""
from common11 import *
def fold():
    dep=t.load(io.BytesIO(h.raw("deploy")),map_location=D,weights_only=True)
    a=dep["monitor"]["N"][:64]
    tag=(dep["monitor"]["source"][:64,0]//2048)%4==0
    # Historical padding adds five zeros before slicing the final code.
    same=(a[:,None]==a[None,:]).all(-1)
    take=(same&tag[None]).any(1)
    take[(~take).nonzero().flatten()[:12]]=True
    assert take.sum()==30
    return take
def joined():
    q=[prior(tag) for tag in policy.observations]
    assert all(t.equal(q[0]["subset"],p["subset"]) for p in q)
    return {k:t.cat([a[k] for a in q]) if k!="subset" else q[0][k] for k in q[0]}
def counts(z,c,mode='time'):
    # z is an event indicator in [window,date,address].
    return t.stack([t.stack([z.any(1).sum(),(z.any(1)&~z[:,::s].any(1)).sum(),(z[:,::s].any(1)&(z.long().argmax(1)!=z[:,::s].long().argmax(1)*s)).sum()]) for s in c])
def run(s):
    a=joined()
    k=a['dates']
    ok=k.diff()==1
    assert len(k)==25265 and ok.sum()==25164 and t.equal(k[1:][ok],a['training'])
    i=ar(len(k)-20)[(k[:-20]%20==0)&(k[20:]-k[:-20]==20)]
    assert len(i)==1146
    win=i[:,None]+ar(21)
    days=k[win[:,0]]
    shift=(k.diff()!=1).long().cumsum(0)
    support=t.cat((ar(1)*0,shift))
    strides=[1,2,4,5,10,20]
    # B7 exact historical estimand, then extend to 34 additional fixed sites.
    y=a['event'].double()
    cost=(y[:,160:224].float()-y[:,:128:2].float()).double()
    F0=fold()
    path=cost[win]-cost[i,None]
    unit=path.abs()>.001
    primary=counts(unit[:,:,F0],strides)
    extra=counts(unit[:,:,~F0],strides)
    print("B7",pack(primary),pack(extra),flush=True)
    # Replay the original sequence of FP32 per-state subtractions and report both if different.
    expected=t.equal(primary[-1],T([11167,3859,7052],I))
    b7=[]
    for j in (F0,~F0):
        v=path[:,:,j]
        b7.append(dict(excess=counts(v.abs()>.001,strides),both=((v.amax(1)>.001)&(v.amin(1)<-.001)).sum(),
            threshold=t.stack([counts(v.abs()>u,[20])[0] for u in (.0005,.0008,.0012,.002,.005)])))
    # All blocks, probability sample and an exact separate control address.
    sampled=a['peak'][:,a['subset']].double().abs()
    assert len(a['subset'])==513
    med=sampled[1:201].median(0).values
    cut=(2*med).clamp_min(.001)
    valid=i>200
    index=win[valid]
    crossing=sampled[index]>cut
    full=crossing[:,:,:512]
    target=full.any(1)
    missed=target&~full[:,::20].any(1)
    pop=visible().sum(1)-(ar(16)==7).long()
    wt=(pop/32.).double().repeat_interleave(32)
    def estimate(b,c):
        return ((b.double()@wt).sum()/(c.double()@wt).sum())
    ratio=estimate(missed,target)
    # Stratified address bootstrap with the same resample within all dates. Independent time
    # multiplier as a generalization sensitivity. Only addresses were sampled in this census.
    g=gen(170312)
    groups=support[index[:,0]]
    H=t.nn.functional.one_hot(groups,101).double()
    X=t.stack([H.T@v.double()*wt for v in (missed,target)])
    draws=[]
    for _ in range(40):
        ix=t.randint(32,(500,16,32),device=D,generator=g)
        num=t.zeros_like(ix,dtype=F).scatter_add_(2,ix,t.ones_like(ix,dtype=F)).flatten(1)
        pick=t.randint(101,(500,101),device=D,generator=g)
        tw=t.zeros_like(pick,dtype=F).scatter_add_(1,pick,t.ones_like(pick,dtype=F))
        blocks=num@X.mT
        p1,p2=(blocks.sum(2), (blocks*tw).sum(2))
        draws.append(t.stack((p1[0]/p1[1],p2[0]/p2[1])))
    draw=t.cat(draws,1)
    interval=t.quantile(draw,T([.00625,.5,.99375]),dim=1)
    by_layer=t.stack([q.reshape(len(index),16,32).sum((0,2)) for q in (target,missed)])
    strata=med[:-1].reshape(16,32).argsort().argsort().flatten()
    by_strength=t.stack([counts(full[:,:,q],strides) for q in (strata<8,(strata>=8)&(strata<24),strata>=24)])
    alternatives=t.stack([counts((sampled[index]>cut*v)[:,:,:512],[20])[0] for v in (.75,1.,1.25,1.5,2.)])
    chk=sampled[index][:,:,:512]
    # A separate implementation relying on maximum inequalities. Quantization stress.
    assert t.equal(missed,(chk.amax(1)>cut[:-1])&(chk[:,[0,20]].amax(1)<=cut[:-1]))
    dtypes=[]
    for dtype in [t.bfloat16,t.float16,t.float32]:
        x0=chk.to(dtype).double()
        q0=cut[:-1].to(dtype).double()
        other=(x0.amax(1)>q0)&(x0[:,[0,20]].amax(1)<=q0)
        dtypes.append(t.stack([(other&~missed).sum(),(~other&missed).sum()]))
    # Quiet audits and values of selected dates. No crossing across a hold.
    high=(missed.double()@wt)
    choice=high.topk(10).indices
    summary=dict(strides=strides,dates=len(k),windows=len(i),post=len(index),clusters=groups.unique().numel(),
        fixed=b7,replicated=expected,misses=counts(full,strides),point=ratio,interval=interval,sd=draw.std(1),
        layer=by_layer,amplitude=by_strength,thresh=alternatives,rounding=t.stack(dtypes),
        alarm=t.stack([k[index[choice,0]],missed[choice].sum(1)]),sentinel=counts(crossing[:,:,512:],strides))
    emit("COUNTS",[days,unit[:,:,F0].any(1).sum(1),(unit[:,:,F0].any(1)&~unit[:,::20,F0].any(1)).sum(1)])
    return summary,dict(days=k,index=index,sampled=sampled,cost=cost,base=F0,theta=cut,missed=missed,target=target,weight=wt,group=groups)
