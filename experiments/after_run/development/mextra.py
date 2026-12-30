"""Diagnostics of observed control failures, on the final attempt."""
historical=req['prior']
g.manual_seed(61982401)
def check_stages():
    a=arr('tile-movement',F).view(-1,4,6)
    width=t.full((N,),t.nan,device=dev,dtype=F)
    width[ok]=a[:,0,0]
    role=allseries('role')
    norms=t.stack([u.mean((1,2)).sqrt() for u in role[:,:48].split([8,8,8,8,16],1)],1)
    z=t.cat([width[:,None],norms,S['copy_margin'][:,None],S['binding_margin'][:,None],X[:,[0,8,13]]],1)
    k=timescope(100)+80
    proposed=arr('tile-breaks').view(len(k),11,2)
    suffix=80-proposed[:,:,1].long()
    assert (suffix>=12).all() and (suffix<=68).all()
    historical0=arr('tile-stageerr').view(len(k),18,11)
    def comparison(y,term):
        # suffix chosen for the full destination. No reselection on these stress views.
        window=y[k[:,None]-ar(80)]
        truth=y[k+20]
        estimate=window.cumsum(1)/(ar(80)+1)[:,None]
        chosen=estimate.gather(1,term[:,None]-1).squeeze(1)
        keep=ar(80)[:,None]<term[::23,None]
        close(chosen[::23],(window[::23]*keep).sum(1)/term[::23])
        cost=(estimate-truth[:,None]).abs()
        train=k+20<9424
        fixed=cost[train].mean(0).argmin(0)
        reference=cost[:,fixed,ar(len(fixed))]
        variable=(chosen-truth).abs()
        tests=[]
        for lo,hi in regions()[2:]:
            ix=t.where((k>=lo+261)&(k+20<hi))[0]
            perm=rand((64,len(ix))).argsort(1)
            choices=term[ix[perm]]
            shuffled=cost[ix[None,:,None],choices-1,ar(len(fixed))].mean(1)
            m=reference[ix].mean(0)
            delta=variable[ix].mean(0)
            tests.append(dict(n=len(ix),fixed=m,adaptive=delta,relative=div(delta,m),
                percentile=quant(shuffled),beats=(shuffled<delta).sum(0),mean_duration=term[ix].double().mean(0)))
        return dict(fixed=fixed+1,tests=tests),variable
    primary,observed=comparison(z,suffix)
    penalty=T(historical['public-mclock.json']['stage']['penalty'],I)
    used=proposed[:,:,0].double()>T([2.,4.,8.])[penalty]*math.log(80)
    equal=t.isclose(observed,historical0[:,3+penalty,ar(11)].double(),rtol=2e-6,atol=1e-10)
    assert equal[used].all()
    family=role[:,16:24]
    views=t.cat([family.mean(2),family.mean(1),
        t.stack([family[:,i::2].mean((1,2)) for i in (0,1)],1),
        (family.sum((1,2))[:,None]-family.sum(1))/120],1).sqrt()
    secondary,_=comparison(views,suffix[:,3,None].expand(-1,views.size(1)))
    return dict(primary=primary,lexical=secondary,certified=used.sum())
def check_returns():
    # Same-state denominator and disjoint, previous-only quiet observations.
    power=t.full((N,M),t.nan,dtype=t.float32,device=dev)
    for i,(ks,_) in manifest.items():
        power[T(ks,I)]=load(i,'moments')[:,2]
        if i%64==0:tick('quiet inputs '+str(i))
    segment=(~ok).long().cumsum(0)
    known=arr('tile-returns',t.int32).view(3,3,M)
    spans=t.nn.functional.pad(whole(ok,6),(5,0))
    total=t.zeros((3,3,6),device=dev,dtype=I)
    for start in range(0,M,160):
        x=power[:,start:start+160].double()
        z=(x/x[0]).sqrt()/4
        high=(z>1).int()
        u=t.nn.functional.pad(high.cumsum(0),(0,0,1,0))
        triples=t.nn.functional.pad(u[3:]-u[:-3],(0,0,2,0))
        pre=triples.roll(3,0)
        low=spans[:,None]&(triples==0)
        loss=low&(pre==3)
        quiet=low&(pre==0)
        entry=spans[:,None]&(triples==3)&(pre==0)
        assert t.equal(loss.sum(0).int(),known[1,0,start:start+z.size(1)])
        cs=t.nn.functional.pad(entry.long().cumsum(0),(0,0,1,0))
        move=(z-z.roll(1,0)).abs()
        vol=move+move.roll(1,0)
        band=(z.nan_to_num().clamp(0,1)*10).long().clamp_max(9)*3+(vol>.02).long()+(vol>.1).long()
        when,unit=t.where(loss)
        prev,other=t.where(quiet)
        if not len(prev) or not len(when):continue
        for j,width in enumerate([240,480,960]):
            def key(a,b):
                return (((a//width*128+segment[a])*160+b)*30+band[a,b])*N
            v=key(prev,other)+prev
            sorted0,order=v.sort()
            for i,h in enumerate([5,20,240]):
                if h>=width:continue
                wanted=key(when,unit)
                p=t.searchsorted(sorted0,wanted+when-h-6,right=True)-1
                choice=prev[order[p.clamp_min(0)]]
                complete=(when+h<N)&(segment[(when+h).clamp_max(N-1)]==segment[when])
                valid=complete&(p>=0)&(sorted0[p.clamp_min(0)]//N==wanted//N)
                a=when[valid];b=choice[valid];col=unit[valid]
                assert (b+h<=a-6).all() and quiet[b,col].all() and (segment[b]==segment[a]).all()
                def hit(t0):
                    v=(cs[t0+h+1,col]-cs[t0+1,col])>0
                    u0=t0[::31];v0=col[::31]
                    test=entry[u0[:,None]+ar(h)+1,v0[:,None]].any(1)
                    assert t.equal(v[::31],test)
                    return v
                y,w0=hit(a),hit(b)
                total[j,i]+=t.stack([complete.sum(),valid.sum(),y.sum(),w0.sum(),T((b*160+col).unique().numel(),I),(y&w0).sum()])
        if start%4800==0:tick('quiet compare '+str(start))
    return total
def check_links():
    mutual=arr('tile-neighborsizes',t.int32).view(63,38).long()
    linked=arr('tile-reciprocity',F).view(63,22)
    assert t.equal(mutual[:,0],T(dates[1:],I))
    forward=mutual[:,2:20].view(-1,3,6)
    reverse=mutual[:,20:].view(-1,3,6)
    assert t.equal(forward[:,:,4:],reverse[:,:,4:])
    for a in [forward,reverse]:assert t.equal(a[:,:,0],a[:,:,1:4].sum(-1))
    close(forward[:,:,4].double()/M,linked[:,2:5])
    return [dict(n=m.sum(),totals=forward[m].sum(0)) for m in [mutual[:,1]==1,mutual[:,1]==0]]
def check_screen():
    index=arr('tile-screenindex',t.int32).long()
    assert t.equal(index,t.cat([T(vis,I),ids]))
    packed=arr('tile-screen12',t.uint8).view(len(vis),5,16,8,3).int()
    a,b,c=packed.unbind(4)
    encoded=t.stack([a+256*(b%16),16*c+b//16],4).view(len(vis),5,256)
    signed=(encoded%2048).long()
    block=ar(256)//16
    out=[]
    for j in range(5):
        t0,slot=t.where(signed[:,j]>0)
        unit=signed[t0,j,slot]+1536*block[slot]-1
        assert mask[unit].all()
        key=(unit*2+(encoded[t0,j,slot]<2048).long())*(N+1)+index[t0]
        key=key.sort().values
        ends=t.where(t.nn.functional.pad(key.diff()!=1,(0,1),value=True))[0]
        start=t.nn.functional.pad(ends[:-1]+1,(1,0))
        rec=arr('tile-runs'+str(j),t.int32).view(-1,6).long()
        rows=rec[rec[:,2]-rec[:,1]>=2]
        a,b,c,s=rows[:,:4].T
        expected=((2*a+(s>0).long())*(N+1)+b)*N+c
        hit=(ends-start>=2)
        actual=key[start[hit]]*N+key[ends[hit]]%(N+1)
        assert t.equal(actual,expected.sort().values)
        out.append(len(actual))
    return out
links=check_links()
screen=check_screen()
tick('labels and graph')
stages,swall=timed(check_stages)
tick('break sensitivity')
returns,rwall=timed(check_returns)
save('mextra',dict(links=links,screen=screen,stages=stages,returns=returns,seconds=[swall,rwall],resources=cpuinfo()))
