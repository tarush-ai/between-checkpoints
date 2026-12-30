import gc
def cards(lists):
    # All values are on the eligible address axis. No presentation client needs to rerun a reduction.
    duration=arr('tile-maximum',t.int32).view(3,6,M)
    first=arr('tile-onsets',t.int32).view(4,3,6,M)
    counts0=arr('tile-spells',t.int32).view(4,3,6,M)
    basis=arr('tile-biometrics',F).view(6,10,M)
    peak=arr('tile-apex',t.int32).view(6,M)
    widths=arr('tile-widths').view(2,6,M)
    # Gain and loss address history across the six distinct panels
    a=t.cat([peak[None],widths,basis[:,2:4].transpose(0,1),basis[:,5:9].transpose(0,1),
           first[1],duration,counts0[1]],0)
    assert a.shape==(18,6,M)
    binary('biocards',a)
    # Two strongest ordinal labels and number of mutual links per natural graph at each date.
    # Tied eighth positions are flagged in the source list.
    labels=t.where(lists[:,:,:2]>=0,ids[lists[:,:,:2]],-1)
    mutual=[]
    for row in lists:
        both=(row[row.clamp_min(0)]==ar(M)[:,None,None]).any(2)&(row>=0)
        mutual.append(t.where(row[:,0]>=0,both.sum(1),-1))
    table=t.cat([labels,t.stack(mutual)[:,:,None]],2)
    put('public-links.z',zlib.compress(table.short().contiguous().cpu().numpy().tobytes(),1))
    records=arr('tile-returns',t.int32).view(3,3,M)
    response=arr('tile-static').view(M,4)
    binary('extra',t.cat([records.flatten(0,1),response.T]))
    episodes=T(cells['episodes'])
    recovered=episodes[:,:,2]
    rates=t.stack([div(recovered,episodes[:,:,1]),div(recovered,episodes[:,:,0]),div(episodes[:,:,4],episodes[:,:,0])],2)
    # Rate per task for the stored ranks plus every ordered phase of fixed cadence contact in the earlier release.
    cross=arr('tile-rewire',F).view(-1,14)
    ok1=t.stack([cross[:,1],cross[:,2],cross[:,7],cross[:,5],cross[:,10]],1)
    save('mcards',dict(dates=dates,ids=ids,rollup=ok1,rates=rates,
        eligible=(rates>=T([.95,.95,.90])).all(2),observations=len(vis)*M,products=len(vis)*M*240))
def review(name,job):
    gc.collect();t.cuda.empty_cache()
    tick(name+' checking')
    out,wall=timed(job)
    log[name]=wall
    return out
log={}
a1=review('time',audit_time)
a2=review('lag',audit_lags)
a3=review('return',audit_returns)
a4,lists0=review('graph',audit_graph)
a5=review('geometry',audit_maps)
a6=review('census',audit_cells)
save('maudit',dict(time=a1,lag=a2,returns=a3,graph=a4,maps=a5,cells=a6,seconds=log,high=cpuinfo()))
cards(lists0)
