"""Ordered batches of disjoint saves with compact per-address states and population margins."""
def stream(f):
    # 3 bits per unit-date. Record negative, opposed and unresolved; use sign at measured start panel.
    sel=ids.searchsorted((B[:,None]*1536+f['random']).flatten())
    train=fold<3
    t0=clock()
    durations=[]
    for part in range(0,len(dates),48):
        data=[]
        days=[]
        examples=[]
        for k in dates[part:part+48]:
            stepcheck()
            start=clock()
            w=model(matrices(k))
            out=[]
            channels=[]
            for b,h,_,_ in layers(w):
                j=members[b]
                x=h[reps,0].double()
                L,d,l=features(w,x,b,j)
                s=L["base"]*l
                v=x@d.T
                assoc=lin(s[~train],v[~train])
                direct=L['det']-1
                finite=symmetry(L,l,(v[train].std(0)/32).expand_as(v))
                margin=.01*rms0(direct[train].flatten())+1e-9
                cell=solve_sign(assoc,finite[~train].mean(0),margin,margin)
                late=h[:,later].flatten(0,1).double()
                ll=isolation(w,b,late,j)
                out.append(join2(cell.double(),L['det'].amin(0),ll['det'].amin(0),s.abs().mean(0)))
                channels.append(x[:,axis].abs().median(0).values)
            a=t.cat(out)
            c=a[:,0].long()
            bits=join2(a[:,1]<-1e-8,opposed(c),c==4,a[:,2]<-1e-8)
            binary=(bits.view(-1).byte())
            packed=(nn.pad(binary,(0,(-len(binary))%8)).view(-1,8)*(1<<ar(8))).sum(1).byte()
            data.append(dict(state=packed,byLayer=t.stack([status_report(v[:,0].long()) for v in out]).short(),
                         W=T(k,I),channel=t.stack(channels).float(),sample=a[sel].float()))
            days.append(k)
            t.cuda.synchronize()
            durations.append(clock()-start)
            if time.time()+max(15.,2*max(durations[-8:]))+10>req['end']:break
        batch=stackmap(data)
        publish('chunk'+str(days[0]),batch,dict(days=days,last=days[-1],cells=batch['byLayer'].sum((0,1)),
            time=dist(T(durations[-len(days):])),seconds=clock()-t0))
        if days[-1]!=dates[min(part+48,len(dates))-1]:break

def history(f):
    w=[]
    stats=[]
    bank=[]
    amp=[]
    root=[]
    detailed=[]
    for key in inputs:
        if key.startswith('parentchunk'):
            d=loadpart(key[6:])
            n=len(d['W'])
            bits=((d['state'][:,:,None]>>ar(8))&1).bool().view(n,-1)[:,:len(ids)*4].view(n,len(ids),4)
            w.append(d['W'])
            stats.append(bits)
            amp.append(d['sample'][:,:,3])
            bank.append(d['channel'])
        if key.startswith('parentcensus'):
            k=int(key[12:])
            d=loadpart(key[6:])
            assert t.equal(d['address'],ids)
            a=d['cells'][:,0]
            w.append(T([k],I))
            # Dense records store exact interior minima on the backbone only. Flag later as missing elsewhere.
            stats.append(join2(d['minDet']< -1e-8,opposed(a),a==4,t.zeros_like(a).bool())[None])
            amp.append(d['sample_start'][None,:,11])
            bank.append(d['channel'][None])
            if (f['dense']==k).any():
                root.append(d['roots'].sum(1))
                detailed.append(d)
    dates=t.cat(w)
    assert dates.unique().numel()==len(dates)
    order=dates.argsort()
    dates=dates[order]
    reachable=(visible.logical_not().cumsum(0)[dates].diff()==0)
    linked=reachable&((dates.diff()==20)|((dates[1:]==29052)&(dates.diff()==12)))
    a=t.cat(stats)[order]
    x=t.cat(amp)[order].double()
    channels=t.cat(bank)[order].double()
    neg,opp,unknown=a[:,:,:3].unbind(-1)
    both=(~unknown[:-1])&(~unknown[1:])&linked[:,None]
    changes=(opp[1:]!=opp[:-1])&both
    sustained=(neg[1:]&neg[:-1]&linked[:,None]).any(0)
    entry=~neg[:-1]&neg[1:]&linked[:,None]
    spike=entry[:-1]&~neg[2:]&linked[1:,None]
    roster=t.stack([d['cells'][:,0] for d in detailed])
    decisions=(roster!=4).sum(0)
    rates=div(opposed(roster).sum(0).double(),decisions)
    cases=join2(ids,decisions,opposed(roster).sum(0),neg.sum(0),changes.sum(0),sustained.long(),spike.sum(0))
    common=t.stack([d['site'] for d in detailed]).sum(0)
    # Whole-network bounds at the fixed set of dense dates, one equal vote per address.
    yes=opposed(roster).any(0)
    never=(~yes)&(decisions==len(roster))
    miss=population(f)[ids]
    burden=t.stack([opp[:,ids//1536==b].double().mean(1) for b in range(16)],1)
    d0=burden.diff(dim=0)
    d1=channels.diff(dim=0)
    real=corr(d0[linked,:,None].expand(-1,-1,3),d1[linked]) if linked.sum()>3 else None
    null=None
    if real is not None:
        # Cyclic shifts within connected runs only.
        spans=nn.pad((~linked).long().cumsum(0),(1,0))
        ranks0=ar(len(linked))[linked]
        ix=spans[:-1][linked]
        lo=t.full((len(dates),),len(ix),device=dev,dtype=I)
        lo.scatter_reduce_(0,ix,ar(len(ix)),reduce='amin')
        count=ix.bincount(minlength=len(dates))
        sims=[]
        for v in range(50):
            shift=(t.rand(len(dates),device=dev,generator=rng(619841+v))*count).long()
            perm0=lo[ix]+(ar(len(ix))-lo[ix]+shift[ix])%count[ix]
            sims.append(corr(d0[linked,:,None].expand(-1,-1,3),d1[linked][perm0]))
        null=quant(t.stack(sims))
    publish('timeline',dict(W=dates,connected=linked,burden=burden.float(),amplitude=x.float(),
                     channels=channels.float(),address=cases.int(),rates=rates.float()),
            dict(calendar=len(dates),gaps=(~linked).sum(),pairs=linked.sum(),everNegative=neg.any(0).sum(),
            sustained=sustained.sum(),entries=entry.sum(),oneVisit=spike.sum(),returning=(entry.sum(0)>1).sum(),
            disagreeChange=changes.sum(),unitsChanging=changes.any(0).sum(),supportedTransitions=both.sum(),
            dense=len(detailed),rates=dist(rates),everOpposed=yes.sum(),neverOpposed=never.sum(),
            knownMiss=dist(rates[miss]),knownHit=dist(rates[~miss]),site=common.sum(0),
            physical=join2(yes.sum()/24576,1-never.sum()/24576),
            byBlock=t.stack([join2(yes[ids//1536==b].sum(),never[ids//1536==b].sum(),neg[:,ids//1536==b].any(0).sum(),
                sustained[ids//1536==b].sum(),changes[:,ids//1536==b].sum()) for b in range(16)]),
            mostSwitches=cases[changes.sum(0).topk(12).indices],coupling=real,null=null,
            examples=cases[t.isin(ids,T([2944,5*1536+1319,24407],I))]))

def main():
    mode=req['mode']
    if mode=='pilot':return draw()
    f=frame()
    if mode=='stream':return stream(f)
    if mode=='history':return history(f)
    for k in dates:
        stepcheck()
        census(k,model(matrices(k)),f,mode=='bridge')

