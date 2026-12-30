def stages(z):
    # Forecast k+20 using trailing 80 known states. Every candidate change has >=12 on either side.
    k=timescope(100)+80
    family=T([0,1,1,1,1,2,3,4,5,6,7],I)
    assert len(family)==z.size(1)
    lr=S['learning_rate']
    train=(k+20<9685-261)
    select=t.arange(12,69,4,device=dev)
    results=[];tracks=[]
    def breaks(v):
        # scores per signal from fractional reduction in within-window SSE
        a=v-v.mean(1,keepdim=True)
        q=a.cumsum(1)[:,select-1]
        total=a.square().sum(1)
        gain=q.square()*(80/(select.double()*(80-select)))[:,None]
        return 80*gain/total[:,None].clamp_min(1e-28)
    weights=(family[None]!=family[:,None]).double()
    weights=weights/weights.sum(1,keepdim=True)
    penalties=T([2.,4.,8.])*math.log(80)
    ref=t.stack([lr,S['step_norm']],1).double()
    for chunk in k.split(1024):
        win=chunk[:,None]+ar(80)-79
        x=z[win];y=z[chunk+20]
        assert x.isfinite().all() and y.isfinite().all()
        b=ref[win].nan_to_num()
        b=(b-b.mean(1,keepdim=True))/b.std(1,keepdim=True).clamp_min(1e-14)
        # Unknown future optimizer value is carried forward.
        design=t.cat([t.ones_like(b[:,:,:1]),((ar(80)-39.5)/40)[None,:,None].double().expand(len(x),-1,-1),b],2)
        end=design[:,-1].clone();end[:,1]=1.4875
        h=design.transpose(1,2)
        coef=t.linalg.solve(h@design+.01*t.eye(4,device=dev,dtype=F),h@(x-x.mean(1,keepdim=True)))
        smooth=x.mean(1)+(end[:,None]@coef).squeeze(1)
        # Independently reverse interior innovations by channel in blocks while keeping endpoints.
        xp=x.diff(dim=1)
        control=[]
        for shift0 in [1,3,7]:
            j=((ar(79)[None,:,None]+(1+ar(len(family)))[None,None,:]*shift0*9)%79).expand(len(x),-1,-1)
            alt=t.cat([x[:,:1],x[:,:1]+xp.gather(1,j).cumsum(1)],1)
            close(alt[:,-1],x[:,-1])
            control.append(alt)
        predictions=[x[:,-1],smooth,x[:,-20:].mean(1)]
        moves=[]
        for model in [x,x.flip(1),*control]:
            vals,idx=(breaks(model)@weights.T).max(1)
            offset=select[idx]
            means=x.flip(1).cumsum(1).flip(1).gather(1,offset[:,None]).squeeze(1)/(80-offset)
            moves.append(t.stack([vals,offset.double()],2))
            for lam in penalties:
                predictions.append(t.where(vals>lam,means,smooth))
        results.append((t.stack(predictions,1)-y[:,None]).abs())
        tracks.append(t.stack(moves,1))
    losses=t.cat(results)
    trace=t.cat(tracks)
    penalty=losses[train,3:6].mean(0).argmin(0)
    feature=ar(len(family))
    tensorfile('breaks',trace[:,0].float())
    tensorfile('stageerr',losses.float())
    def assess(lo,hi):
        ix=(k>=lo+261)&(k+20<hi)
        b=losses[ix].mean(0)
        chosen=t.stack([b[3+3*n+penalty,feature] for n in range(5)])
        comparison=b[:3].amin(0)
        return dict(n=ix.sum(),simple=b[:3],mae=chosen,relative=div(chosen,comparison),
           accepted=(trace[ix,:,:,0]>penalties[penalty]).sum(0),
           offsets=quant(trace[ix,0,:,1]))
    return dict(dates=len(k),train=train.sum(),penalty=penalty,tests=[assess(*u) for u in regions()[2:]])
def predictors():
    train=t.stack([S[q] for q in ['loss','preclip','step_norm','E_mass','F_weighted']],1)
    a=t.cat([train,edge4()],1)
    dx=(a-a.roll(1,0)).abs()
    good=(A>1)&ok&ok.roll(1)&ok.roll(2)
    ref=dx[good&(A<9424)]
    dx=dx/ref.nanmedian(0).values.clamp_min(1e-20)
    dx[~good]=t.nan
    return t.stack([dx[:,0],dx[:,1:3].mean(1),dx[:,3:5].mean(1),dx[:,5:].mean(1)],1)
def budgeted(y,pu):
    g.manual_seed(61982090)
    reports=[];traces=[]
    # A uniform random selector is repeated 64 times independently of scores.
    for stride in (4,20,240):
        # Train three cutoffs on early past scores, one per stride and monitor.
        early=pu[(A<9424)&pu.isfinite().all(1)]
        threshold=t.quantile(early,1-1/stride,dim=0)
        for lo,hi in regions()[2:]:
            allowed=ok&(A>=lo+261)&(A<hi)
            starts=A[allowed&~allowed.roll(1)]
            ends=A[allowed&~allowed.roll(-1)]+1
            bins=[];sentinels=[];partial=0
            for first,last in zip(starts.tolist(),ends.tolist()):
                sentinels.append(first)
                count=(last-first-1)//stride
                partial+=last-first-1-count*stride
                if count:bins.append(first+1+ar(count)*stride)
            if not bins:
                reports.append(dict(stride=stride,split=lo,bins=0,partial=partial));continue
            first=t.cat(bins)
            block=first[:,None]+ar(stride)
            n=len(block)
            base=T(sentinels,I)
            audit=ar(n)%5==0
            uniform=(rand((64,n))*stride).long()
            phase=uniform[0]
            ex=pu[block-1]>threshold
            chosen=t.where(ex.any(1),ex.long().argmax(1),stride-1).T
            chosen[:,audit]=phase[audit]
            # A known calendar of span starts sets the phase. Age uses predeclared thirds of each bin.
            age=t.where(first<19369,stride//3,2*stride//3)
            # With one paid label per bin, two most recent paid labels determine the next time.
            # Use the first response on the score list as the historical sentinel.
            rate=(y[1:,0]-y[:-1,0]).abs()
            limit=rate[:9423].nanmedian()
            previous=first.clone()
            history=t.zeros_like(first)
            for a,b0 in zip(starts.tolist(),ends.tolist()):
                ix0=t.where((first>=a)&(first<b0))[0]
                pos=t.full((),a,device=dev,dtype=I);other=pos
                for j in ix0.unbind():
                    changed=(y[pos,0]-y[other,0]).abs()>limit*(pos-other).clamp_min(1).sqrt()
                    c=t.where(audit[j],phase[j],t.where(changed,0,stride-1))
                    history[j]=c
                    other,pos=pos,first[j]+c
            # Target-dependent oracle locates the largest single change of first arm inside each bin.
            oracle=rate[block-1].argmax(1)
            plans=t.cat([t.stack([ar(n)*0,t.full_like(first,stride-1),age,history,oracle]),chosen,uniform])
            indices=first+plans
            assert (indices>=first).all() and (indices<first+stride).all()
            mask0=t.zeros((len(plans),N),device=dev,dtype=t.bool)
            mask0[:,base]=True
            mask0.scatter_(1,indices,True)
            assert (mask0.sum(1)==n+len(base)).all() and (~mask0[:,~allowed]).all()
            picks=(mask0.long()*A).cummax(1).values
            ix=A[allowed]
            fresh=t.where(allowed,A,0)
            roots=t.zeros_like(A)
            roots[base]=base
            assert (picks[:,ix]>=roots.cummax(0).values[ix]).all()
            losses=[];events=[]
            band=t.nanquantile((y[1:9424]-y[:9423]).abs(),.9,dim=0)
            hot0=((y[ix]-y[ix-1]).abs()>band)&~t.isin(ix,base)[:,None]
            for part in picks.split(8):
                losses.append((y[part[:,ix]]-y[ix]).abs().mean(1))
                events.append(div((((part[:,ix]==ix)[:,:,None])&hot0).sum(1).double(),hot0.sum(0)))
            l=t.cat(losses);e=t.cat(events)
            assert l.isfinite().all()
            reads=t.where(audit[None],0,chosen+1).sum(1)
            traces.append(t.cat([T([stride,lo]).expand(n,-1),first[:,None],plans[:9].T],1))
            reports.append(dict(stride=stride,split=lo,n=len(ix),bins=n,partial=partial,initial=len(base),audits=audit.sum(),
                extra=reads,mae=l[:9],random=quant(l[9:]),events=hot0.sum(0),hits=e[:9],randomhit=quant(e[9:])))
    tensorfile('policies',t.cat(traces).int())
    return reports
def damage_alerts(pu):
    results=[];checks=[]
    for h in [1,5,20]:
        k=timescope(h+2)+2
        delta=X[k+h]-X[k]
        dy=delta.abs()
        early=k+h<9685-261
        limits=t.maximum(t.quantile(dy[early],.9,dim=0),T([.025]*4+[.00001]*5+[.000002]*5))
        flags=dy>limits
        z=pu[k];finite(z)
        threshold=t.quantile(z[early],.9,dim=0)
        alert=z>threshold
        for lo,hi in regions()[2:]:
            ix=t.where((k>=lo+261)&(k+h<hi))[0]
            for source in range(z.shape[1]):
                a=ix[alert[ix,source]]
                if not len(a):
                    results.append(dict(h=h,split=lo,source=source,n=len(ix),selected=0));continue
                cal=ix[((ar(len(a))+.5)*len(ix)/len(a)).long()]
                # Locate nearest non-alert for this trigger in same 240-step age bucket.
                plain=ix[~alert[ix,source]]
                post=t.searchsorted(plain,a)
                options=plain[(post[:,None]+T([-1,0],I)).clamp(0,len(plain)-1)]
                quiet=options[ar(len(a)),(k[a,None]-k[options]).abs().argmin(1)]
                use=(k[quiet]//240==k[a]//240)
                med=t.stack([dy[early&(alert[:,source]==s)].median(0).values for s in (False,True)])
                predicted=med[alert[ix,source].long()]
                ref=dy[early].median(0).values
                results.append(dict(h=h,split=lo,source=source,n=len(ix),selected=len(a),cut=limits,total=flags[ix].sum(0),
                  hits=flags[a].sum(0),period=flags[cal].sum(0),matched=use.sum(),unique=quiet[use].unique().numel(),
                  means=t.stack([dy[q].mean(0) for q in (ix,a[use],quiet[use])]),baseline=(dy[ix]-ref).abs().mean(0),
                  error=(dy[ix]-predicted).abs().mean(0),bias=delta[a].mean(0)))
                checks.append(t.stack([a*0+h,a*0+lo,a*0+source,k[a],k[cal],k[quiet],use.long()],1))
    tensorfile('alerts',t.cat(checks).int())
    return results
