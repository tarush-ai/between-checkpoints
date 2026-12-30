"""Streaming input-only projection. Native signed winner and index, blinded row features, no text."""
from common11 import *
from concurrent.futures import ThreadPoolExecutor
from experiments.after_run.organization.dc_v1.records.views import validate_train
def panel(g,ix):
    a=t.cat([g("N"),g("D")[:96],g("key"),g("evidence").reshape(16,16,1536),g("C")]).flatten(1)
    return a.index_select(1,ix)
def run(s):
    days=h.dates
    ok=set(h.doc("train_ok"))
    mask=visible()
    legal=mask.flatten().nonzero().flatten()
    b7=7*1536+439
    assert mask[7,439]
    index=t.cat([(T(h.doc('reportadmit')['sample'],I)+1536*ar(16)[:,None]).flatten(),T([b7],I)])
    K=t.searchsorted(legal,index)
    assert t.equal(legal[K],index)
    rowptr=(ar(16)*1470+(ar(16)>8).long())[:,None]+ar(1470)
    assert (legal[rowptr]//1536==ar(16)[:,None]).all()
    start=tick()
    def loadone(k):return bytearray(h.raw('obs'+str(k)))
    trace=[];sites=[];blinds=[];side=[];screen=[];events=[];scores=[];times=[]
    samples=[];history=[]
    with ThreadPoolExecutor(5) as pool:
        flights={i:pool.submit(loadone,k) for i,k in enumerate(days[:7])}
        for n,k in enumerate(days):
            data=flights.pop(n).result()
            if n+7<len(days):flights[n+7]=pool.submit(loadone,days[n+7])
            g=obs(k,data)
            a=panel(g,legal)
            assert a.shape==(240,23521) and a.isfinite().all()
            hit=a.abs().argmax(0)
            y=a.gather(0,hit[None])[0]
            trace.append(y)
            sites.append(hit.byte())
            block=a[:,K]
            samples.append(t.stack([block.square().mean(0).sqrt(),block.mean(0),block[208:].mean(0),block[:64].mean(0)]))
            events.append(t.cat((g("natural_edit")[4].flatten(),g("copy_edit")[4],g("natural"),a[:,K[-1]])))
            scores.append(g("scores")[:96].clone())
            if k in ok:
                part={p:g(p) for p in ("M","slots","T512","CE")}
                for p in ("E","F","arg"):part[p]=g(p).flatten(1).index_select(1,legal)
                meta=validate_train(part,k)
                valid=meta["row_valid"]
                e=part["E"]
                f=part["F"].nan_to_num()
                v=part["arg"].long()
                pos=(v&131071)//2048+48*ar(2)[:,None]
                occ=t.zeros((16,96),device=D,dtype=F)
                for half in range(2):
                    occ.scatter_add_(1,pos[half,rowptr],t.ones_like(rowptr,dtype=F))
                # Common 1470/block support for scale-free row sketches. Full eligible mask in trajectory.
                def layer(x):return x[:,rowptr]
                signed=layer(e).sum(-1)
                norm=layer(e).abs().sum(-1)
                def rel(x):return x/x.abs().sum(1,True).clamp_min(1e-35)
                blinds.append(t.stack([rel(signed),rel(norm),rel(occ.T.float()),rel(layer(f).abs().mean(-1)),rel(layer(f).mean(-1))],1))
                ce=part['CE'].double().sum(1)/meta['support'].clamp_min(1)
                side.append(t.stack((valid,meta["position"],ce,meta["support"],norm.double().sum(1)),1))
                eu=e[:,K].double()
                mass=eu.abs().sum(0)
                can=1-eu.sum(0).abs()/mass.clamp_min(1e-90)
                mm=meta['support'].double()
                weighted=(mm[:,None]*f[:,K].double().square()).sum(0)/mm.sum()
                def P(name):return g(name).flatten(1)[2,index].double()
                screen.append(t.stack([mass,can,weighted,P('theta'),P('grad'),P('moment1'),P('moment2'),P('movement'),P('alignment')]).float())
                times.append(k)
            if n%100==0:
                print("OBS",k,n,len(ok),tick()-start,flush=True)
            del g,data,a
    values=t.stack(trace)
    held=t.stack(screen)
    assert held.isfinite().all()
    out=dict(dates=T(days,I),training=T(times,I),peak=values,site=t.stack(sites),subset=K,
        sampled=t.stack(samples),screen=held,rows=t.stack(blinds),adjust=t.stack(side).float(),
        event=t.stack(events),score=t.stack(scores))
    return dict(states=len(days),edges=len(times),first=days[0],last=days[-1],seconds=tick()-start,
        sizes={k:list(x.shape) for k,x in out.items()},bytes=sum(h.inputs["obs"+str(k)][1]["size"] for k in days),
        peak=t.cuda.max_memory_allocated()),out
