pilot=req['mode']=='qpilot'
competent,good=leader_screen()
def cadence():
    out=[]
    for j,expected in enumerate([161057,167889,168119,168089,140892]):
        r0=arr('tile-runs'+str(j),t.int32).view(-1,6).long()
        a,s,e,pol,miss,bound=r0.T
        use=e-s>=2
        assert use.sum()==expected and mask[a].all()
        a,s,e,miss=[x[use] for x in (a,s,e,miss)]
        rr=[]
        for step in [1,2,4,8,16,20,32,64,120,240]:
            # Match one hit in [s,e], with or without forced terminal.
            first=s[:,None]+(ar(step)-s[:,None])%step
            n=((e[:,None]-first)//step+1).clamp_min(0)
            for force in [False,True]:
                count=n
                delay=first-s[:,None]
                if force:
                    extra=(e[:,None]==N-1)&((N-1-ar(step))%step!=0)
                    count=n+extra.long()
                    delay=t.where(extra,delay.minimum(N-1-s[:,None]),delay)
                hit=count>0
                z=t.stack([ar(step)*0+step,ar(step),ar(step)*0+int(force),hit.sum(0),(hit&(delay<=1)).sum(0),
                    (hit&(miss[:,None]==0)).sum(0),(count>=3).sum(0),(delay*hit).sum(0),count.sum(0)],1)
                if step==1:assert z[0,3]==expected and z[0,6]==expected and z[0,7]==0
                rr.append(z)
            del first,n,count,hit,delay
        all0=t.cat(rr)
        assert len(all0)==1014
        out.append(all0)
        if pilot:break
    return t.stack(out)
def collection(indices):
    # Raw preference changes and per-unit variations, every eligible neuron.
    shape=(6,M)
    init=None;prev=None;counts=t.zeros((8,*shape),device=dev,dtype=I)
    moments=t.zeros((6,*shape),device=dev,dtype=F)
    origin=[];books=[];rows=[];summaries=[];endpoints=[]
    for i in indices:
        ks=manifest[i][0];k=T(ks,I)
        f=load(i,'moments').double();h=load(i,'host')
        x=f[:,:18].reshape(-1,6,3,M)
        mean,absolute,m2=x.unbind(2)
        width=div(absolute.square(),m2)
        lo=h[:,:,0];hi=h[:,:,1]
        assert (hi<T([64,64,32,32,32,16],I)[None,:,None]).all()
        assert (width.nan_to_num()<=1.000001).all()
        if init is None:init=hi[0].clone(),lo[0].clone(),m2[0].clone()
        if prev is None:prev=(-2,hi[0],lo[0],mean[0],m2[0],width[0])
        adj=t.cat([T([ks[0]-prev[0]],I),k.diff()])==1
        def past(a,j):return t.cat([prev[j][None],a[:-1]])
        pos=hi!=past(hi,1);neg=lo!=past(lo,2)
        swap=mean*past(mean,3)<0
        active=m2>0
        ret=(hi==init[0])&pos
        other=(lo==init[1])&neg
        for ix,v in enumerate([pos,neg,swap,ret,other,active,hi==init[0],m2>init[2]]):
            counts[ix]+=(v&adj[:,None,None] if ix<5 else v).sum(0)
        for ix,v in enumerate([mean,absolute,m2,width,mean.abs(),width.isfinite()]):
            moments[ix]+=v.nan_to_num().double().sum(0)
        series=t.stack([mean.mean(2),absolute.mean(2),m2.mean(2),width.nanmean(2),pos.double().mean(2).masked_fill(~adj[:,None],t.nan),
            neg.double().mean(2).masked_fill(~adj[:,None],t.nan),swap.double().mean(2).masked_fill(~adj[:,None],t.nan)],1)
        summaries.append(series)
        if ks[0]==0 or ks[-1]==N-1:endpoints.append(width[0 if not ks[0] else -1].clone())
        prev=(ks[-1],hi[-1].clone(),lo[-1].clone(),mean[-1].clone(),m2[-1].clone(),width[-1].clone())
    return counts,moments,t.cat(summaries),t.stack(endpoints)
def model(indices):
    # One record per address and date. Score held periods from sufficient statistics.
    grams=[];prev=None;missing=[]
    for i in indices:
        ks=manifest[i][0];first=i*128
        h0=hot(i)
        v=load(i,'native').permute(1,2,0).contiguous().double()
        h=h0[[9,11,16,17,18]].double()
        z=t.full((15,M,h.size(2)),t.nan,device=dev,dtype=F)
        z[:5]=h
        z[5:].index_copy_(2,T(ks,I)-first,v)
        assert t.allclose(z[5:].index_select(2,T(ks,I)-first),v,atol=0,rtol=0,equal_nan=True)
        ix=ar(h.size(2))+first
        z[:,:,~(ok[ix]&ok[(ix-1).clamp_min(0)]&(ix>0))]=t.nan
        if prev is not None and prev[0]==i-1:
            z=t.cat([prev[1],z],2);ix=ar(z.size(2))+first-22
        prev=i,z[:,:,-22:].clone()
        # Each outcome W lies in the current shard. Require entire history.
        for h in (0,1,5,20):
            cand=ar(z.size(2));end0=cand[(cand>=h+1)&(ix>=first)&(ix>=h+2)]
            end0=end0[whole(ok,h+3)[ix[end0]-h-2]]
            if not len(end0):continue
            for a in range(0,len(end0),24):
                e=end0[a:a+24];q=e-h
                y=z[1,:,e].clamp_min(1e-30).log()*.5
                b=z[:,:,q].clamp_min(1e-30).log()
                lag=z[:,:,q-1].clamp_min(1e-30).log()
                finite=t.cat([y[None].isfinite(),lag.isfinite(),b.isfinite()]).all(1)
                if not finite.all():
                    missing.append(dict(h=h,end=ix[e[~finite.all(0)]].tolist(),fields=t.where(~finite.all(1))[0].tolist()))
                    if len(missing)==1:print("incomplete clock",missing[0],flush=True)
                    good0=finite.all(0)
                    e,q,y,lag,b=e[good0],q[good0],y[:,good0],lag[:,:,good0],b[:,:,good0]
                    if not len(e):continue
                # age, lag Q & scale, E/F, gradients, down, up/gate delivery, moments, target
                design=t.stack([t.ones_like(y),ix[q].double().expand_as(y)/N,lag[1]*.5,lag[0]*.5,
                  b[5],b[6],*b[7:10],b[4],b[2],b[3],*lag[10:15],y],2)
                for cut in (9685,19369):
                    for stage,g0 in enumerate([ix[e]<cut,(ix[e]>=cut+261)&(ix[e]<(19369 if cut==9685 else N))]):
                        if g0.any():
                            mat=design[:,g0].reshape(-1,18)
                            grams.append((h,cut,stage,mat.T@mat))
    out=[]
    for h in (0,1,5,20):
        for cut in (9685,19369):
            pair=[[m for j,c,s,m in grams if (j,c,s)==(h,cut,b)] for b in (0,1)]
            if not all(pair):continue
            train,test=[t.stack(a).sum(0) for a in pair]
            def cov(m):return m[1:,1:]/m[0,0]-t.outer(m[0,1:],m[0,1:])/m[0,0].square()
            cov0=cov(train)
            means=train[0,1:]/train[0,0]
            sd=cov0.diag().clamp_min(1e-12).sqrt()
            gram=cov0/t.outer(sd,sd)
            result=[]
            for n in (3,5,8,9,11,16):
                beta=t.linalg.solve(gram[:n,:n]+.001*t.eye(n,device=dev,dtype=F),gram[:n,-1])*sd[-1]/sd[:n]
                coef=T([0.]*18);coef[-1]=-1;coef[1:n+1]=beta;coef[0]=means[-1]-means[:n]@beta
                err=coef@test@coef/test[0,0]
                assert err>=0
                result.append(err.sqrt())
            out.append(dict(lag=h,cut=cut,train=train[0,0],test=test[0,0],rmse=result))
    assert not missing and len(out)==8
    return dict(models=out,missing=missing)
def aligned():
    # One chronological address tile at a time, each fixed orientation precedes its innovation.
    ys=[];before=None
    for i in range(0,len(vis),128):
        a=arr('contrast'+str(i)).view(-1,23,M)[:,:8].double()
        x=a[:,::2];y=a[:,1::2]
        if before is None:before=t.full_like(a[:1],t.nan)
        u=t.cat([before,a[:-1]])
        d=(y-u[:,1::2])*u[:,::2].sign()
        ys.append(t.stack([d.mean(2),d.abs().mean(2),y.abs().mean(2)],2))
        before=a[-1:].clone()
    z=t.full((N,4,3),t.nan,device=dev,dtype=F)
    z[ok]=t.cat(ys)
    z[~(ok&ok.roll(1)&(A>0))]=t.nan
    return z
def associations(y,op):
    k=timescope(26)+6
    target=y[k[:,None]+T([-5,-1,0,1,5,20],I)]
    assert target.isfinite().all()
    def demean(z,width):
        grp=k//width
        b=t.nn.functional.one_hot(grp).double()
        a=z.flatten(1)
        return (a-b@((b.T@a)/b.sum(0).clamp_min(1)[:,None])).reshape_as(z)
    result=[]
    for width in (240,480,960):
        x=demean(op[k],width)
        t0=demean(target,width)
        result.append(dict(width=width,support=len(k),blocks=(k//width).unique().numel(),
            aligned=corr(x[:,None,:,:,None],t0[:,:,:,None,:],0),control=corr(x[:,None,:,:,None],t0.roll(1,2)[:,:,:,None,:],0)))
    return result
def run():
    since=clock();bench={}
    inds=list(manifest)
    if pilot:inds=inds[:4]+inds[len(inds)//2:len(inds)//2+4]+inds[-4:]
    start=clock()
    freq,means,series,width=collection(inds)
    tick('profiles complete');bench['profiles']=clock()-start
    start=clock();scores=model(inds)
    tick('regression complete');bench['regression']=clock()-start
    start=clock();ph=cadence()
    tick('all phases');bench['phase']=clock()-start
    start=clock();fcast=forecast();grid0=rank_control()
    tick('alternative acquisition');bench['acquisition']=clock()-start
    start=clock();repeat=witnesses()
    tick('opportunities');bench['opportunities']=clock()-start
    if pilot:
        save('qpilot',dict(bench=bench,missing=scores['missing'][:10],nmissing=len(scores['missing']),projected=T(bench['profiles']+bench['regression'])*len(manifest)/len(inds)+T(bench['phase'])*5,peak=t.cuda.max_memory_reserved()))
        return
    tensorfile('phase',ph)
    tensorfile('events',freq)
    tensorfile('means',means)
    tensorfile('biography',series)
    tensorfile('width',width)
    binary('profiles',t.cat([freq.double(),means,width]).flatten(0,1))
    binary('bioSeries',series)
    energy=allseries('energy')
    energy0=energy.nansum((0,3))
    counts=energy[:,:,0,0].isfinite().sum(0)
    assert counts.tolist()==[len(timescope(h)) for h in (1,5,20,240)]
    def budget(e):
        z=e.nansum((0,3))
        return dict(raw=z,coherent=z[:,1]/z[:,0],between=z[:,3]/z[:,0],null=z[:,5]/z[:,0],maxhost=z[:,2]/z[:,0],
              fit=(z[:,8:13]+z[:,14:19])/(z[:,8]+z[:,14])[:,None])
    budgets=[budget(energy[l:h]) for l,h in regions()]
    powers=allseries('role')
    role=allseries('held')[:,1]
    margins=allseries('margins')
    lexical=allseries('lex')
    dates=timescope(3)+2
    support=lexical[dates,:,0,0].isfinite().sum(0)
    assert support.tolist()==[19024,1089,15765,4]
    op=allseries('opportunity').sum(1).reshape(N,4,2,4).sum(2)
    y=aligned()
    tensorfile('exposure',y)
    assoc=associations(y,op[:,:,:2])
    natural=allseries('natural')
    # Differences on each identical host, including sign-free TV change.
    d=natural.diff(dim=0)
    a=d[:,0].abs();b=d[:,1].abs();c=d[:,2].abs()
    effects=[]
    for l,h in regions():
        s=timescope(1,l,h)
        def relation(u,v):
            return t.stack([corr(u[s],v[s],0).nanmean(1),corr(u[s].mean(2),v[s].mean(2),0)])
        effects.append(dict(n=len(s),nats=relation(a,b),tv=relation(a,c),position=(d[s,1,2]-d[s,1,0]).abs().mean()))
    rows=[]
    for l,h in regions():
        x=role[l:h];p=powers[l:h];m=margins[l:h]
        rows.append(dict(roles=x.nanmean((0,3)),power=[a.nanmean() for a in p.split([32,16,16,16,8],1)],
         margins=[u.nanmean() for u in m.split([32,32,12],1)]))
    save('reduce',dict(repeated=repeat,forecast=fcast,alternatives=grid0,frequency=freq.sum(2),width=quant(width,2),profiles=quant(series),support=counts,
        budgets=budgets,transfer=lexical[dates].nanmean((0,2)),native_support=support,roles=rows,exposure=assoc,
        regressions=scores,effects=effects,competent=competent.sum(),leader=good.sum(),phase=ph,peak=t.cuda.max_memory_reserved(),elapsed=clock()-since))
run()
