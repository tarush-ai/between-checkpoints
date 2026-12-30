M=len(ids)
def measure(series,valid,clock,steps,bands=None):
    assert series.shape[0]==len(clock) and valid.shape==clock.shape
    reports=[]
    empty=~valid
    # A break at an otherwise observed save excludes the incoming interval.
    gap=clock[1:]-clock[:-1]
    if steps[-1]==12:
        bad=~(whole(ok,21)[clock[:-1].clamp_max(N-21)])
        bad[-1]=~ok[clock[-2]:].all()
        assert (~bad).sum()==1147
    else:bad=empty[:-1]|empty[1:]
    segment=t.nn.functional.pad(bad.long().cumsum(0),(1,0))
    assert series[valid].isfinite().all()
    for step in steps:
        phases=[]
        for phase in range(step):
            frame=ar(len(clock))
            sample=frame[(((frame%step)==phase)|(frame==len(clock)-1))&valid]
            a=t.searchsorted(sample,frame)
            after=sample[a.clamp_max(len(sample)-1)]
            before=sample[t.where(after==frame,a,a-1).clamp(0,len(sample)-1)]
            use=valid&(after>=frame)&(before<=frame)&(segment[after]==segment[before])
            k=frame[use];l=before[use];r=after[use]
            alpha=(clock[k]-clock[l]).double()/(clock[r]-clock[l]).clamp_min(1)
            base=series[l]
            interp=base+(series[r]-base)*alpha[:,None]
            actual=series[k]
            err=t.stack([(actual-interp).abs(),(actual-base).abs()])
            if step==1:assert len(k)==valid.sum() and err.max()==0
            decisions=(t.zeros(series.size(1),device=dev,dtype=F)+t.nan) if bands is None else (
                ((actual.abs()>bands)!=(interp.abs()>bands)).double().sum(0))
            successive=(k.diff()==1)&(segment[k[1:]]==segment[k[:-1]])
            def path(v):return v.diff(dim=0)[successive].abs().sum(0)
            delta=path(actual)
            loss=1-div(path(interp),delta)
            phases.append(t.stack([t.full_like(loss,float(len(k))),err[0].mean(0),err[1].mean(0),err[0].amax(0),decisions,loss,
                                   (interp-actual).mean(0)]))
        r=t.stack(phases)
        reports.append(dict(stride=step,phase0=r[0],central=quant(r)))
    return reports
def sparse():
    out=[]
    for i,expected in enumerate([161057,167889,168119,168089,140892]):
        rec=arr('tile-runs'+str(i),t.int32).view(-1,6).long()
        addr,s,e,sign,miss,censor=rec.T
        good=e-s>=2
        assert len(s[good])==expected
        # Convert sparse calendar indices to adjacent observed indices within each complete segment.
        episodes=[]
        for h in [1,2,4,8,16,20,32,64,120,240]:
            first=s+(-s)%h
            last=e-e%h
            # Regular grids without forced terminal. No extra terminal transition.
            use=first<=e
            j=ar(len(s))[use]
            earlier,later=j[:-1],j[1:]
            segment=(~ok).long().cumsum(0)
            glue=(addr[earlier]==addr[later])&(sign[earlier]==sign[later])&(last[earlier]+h==first[later])&(segment[first[later]]==segment[last[earlier]])
            begin=t.cat([ar(1),t.where(~glue)[0]+1])
            end=t.cat([begin[1:],T([len(j)],I)])-1
            width=(last[j[end]]-first[j[begin]])//h+1
            accepted=width>=3
            trueprefix=t.nn.functional.pad(good[j].long().cumsum(0),(1,0))
            hits=(trueprefix[end+1]-trueprefix[begin])[accepted]
            independent=use&good&((last-first)>=2*h)
            if h==1:assert (hits==1).all() and len(hits)==expected and accepted.sum()==expected
            episodes.append(dict(step=h,sparse_runs=accepted.sum(),false=(hits==0).sum(),merged=(hits>1).sum(),
              fragmented=(accepted&(end>begin)).sum(),originals=hits.sum(),standalone=independent.sum(),missed=expected-hits.sum()))
        out.append(episodes)
        tick('episode grid '+str(i))
    return out
def norms():
    out=[]
    for i in range(20):
        v=arr('tile-vectors'+str(i)).view(-1,4,3,M)
        out.append(t.stack([v[:,0].double().mean(2),v[:,1].double().mean(2),v[:,2].double().mean(2),v[:,3].double().abs().mean(2)],1))
    v=t.cat(out)
    k=T([q for q in vis if q%20==0 or q==29052],I)
    assert len(v)==len(k) and v[:,1,0].isfinite().sum()==1147
    return dict(state=quant(v),policy=measure(v[:,0],t.ones_like(k,dtype=t.bool),k,[1,2,4,8,12]))
x=measure(X,ok,A,[1,2,4,8,16,20,32,64,120,240],T([.275]*4+[.00011]*5+[.000022]*5))
tick('all signal phases')
save('fidelity',dict(interventions=x,saves=norms(),episodes=sparse()))
