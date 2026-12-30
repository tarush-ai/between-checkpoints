def selection(w,b,h,z,f,d,k,quarter):
    j=members[b]
    ind=t.searchsorted(ids,j+b*1536)
    a=d['nominate'][ind].double()
    # All selection inputs below are nomination-only, independent of test labels.
    train=reps[fold<3]
    x=h[train,0].double()
    s=z[train,0][:,j].double()
    u,g,D=rows(w,b,j)
    shape=norm(D)
    level=s.abs().mean(0)*shape
    coef=a[:,1]
    exposure=a[:,0]*coef<0
    load=(unit(center(s).T)@unit(center(s).T).T).square().sum(1)
    cancellation=(center(s*shape+x@unit(D).T).square().sum(0)/center(x@unit(D).T).square().sum(0).clamp_min(1e-20))
    miss=f['first'][ind]==29053
    high=top(level)
    low=ranks(level)<.05
    burst=s.abs().amax(0)/rms0(s).clamp_min(1e-15)
    hi=top(load)
    nomination=join2(exposure,(a[:,2]<0)|top(coef.abs()),top(-cancellation)|(low&hi),
        top(a[:,3])|top(level*(1-a[:,6])),top(burst),hi|top(-load),
        miss|low|((ranks(level)-.5).abs()<=.1))
    ix=(ar(7)+b+quarter)%7
    priority=t.cat([ix,T([7],I)])
    cond=t.cat([nomination[:,ix],t.ones_like(miss[:,None])],1)
    cat=priority[cond.long().argmax(1)]
    remain=~t.isin(j,f['random'][b])
    size=cat[remain].bincount(minlength=8)
    wanted=t.minimum(size,T([3]*8,I))
    for _ in range(24):
        take=(wanted[priority]<size[priority])&(wanted.sum()<24)
        wanted[priority[take.long().argmax()]]+=take.any().long()
    assert wanted.sum()==24
    draw=perm(len(j),rng(61441+k*16+b))
    enrich=t.cat([draw[(cat[draw]==r)&remain[draw]][:int(wanted[r])] for r in range(8)])
    # Neighborhoods and peers trained on the nomination fold only.
    sim=unit(center(s).T)@unit(center(s).T).T
    gain=norm(D*w['ln_f.weight'])
    with t.enable_grad():
        xx=h[train].detach()
        yy=mlp(w,b,xx)[0].detach().requires_grad_()
        term=tail(w,b,yy)
        # Gain of deterministic label-blind projections through the actual suffix.
        proj=t.randn(384,device=dev,dtype=F,generator=rng(110+b))
        G=t.autograd.grad((rms(term[:,0]).double()@proj).sum(),yy)[0][:,0].double()
    gain=rms0(G@D.T)
    area=(s.abs()>s.abs().median(1).values[:,None]).double().mean(0)
    local=((s.abs()+1e-12)*radius(x)[:,None]).sum(0)/(s.abs()+1e-12).sum(0)
    cov=zscore(join2((level+1e-15).log(),local,s.std(0),gain,area))
    mode=req['mode']
    if mode=='follow':
        leaders=t.stack([t.where((cat==r)&remain,coef.abs()+.01*burst,-1.).argmax() for r in range(8)])
        match=[]
        matched=t.zeros_like(miss)
        for r,m in enumerate(leaders):
            delta=cov-cov[m]
            dist0=norm(delta)
            ok=(delta.abs().amax(1)<=.5)&(dist0<=1.5)&(miss==miss[m])&remain&~matched&(cat!=cat[m])&~t.isin(ar(len(j)),leaders)&(cat[m]==r)
            nearest=dist0.masked_fill(~ok,1e10).argmin()
            matched[nearest]|=ok.any()
            match.append(t.stack([m,nearest,ok.any().long()]))
        match=t.stack(match)
        # Only real pairs run. Empty calipers stay in the ledger.
        pairs0=match[match[:,2]>0,:2]
        use=pairs0.flatten()
    elif mode=='enrich':use=enrich
    else:use=t.searchsorted(j,f['random'][b,:8] if mode=='pilot' else f['random'][b,8:])
    role=cat[use]
    if mode=='follow':
        probability=t.zeros_like(use,dtype=F)
        slots=ar(len(use))//2
    elif mode=='enrich':
        probability=wanted[role].double()/size[role]
        slots=ar(len(use))
    else:
        probability=t.full_like(use,24/len(j),dtype=F)
        slots=ar(len(use))+(8 if mode=='backbone' else 0)
    row=b*24+slots
    diag=ar(len(j))[None]==use[:,None]
    corr0=sim[use]
    signed=corr0*(unit(D)[use]@unit(D).T)
    cov0=zscore(join2(shape,gain,area))
    control=(t.cdist(cov0[use],cov0)+(corr0.abs()-corr0.abs().median(1,True).values).abs())
    def partners(scores):return scores.masked_fill(diag,-t.inf).topk(4,1).indices
    peers=t.stack([partners(signed),partners(-signed),partners(-control)],1)
    balance=cov[use]
    return dict(unit=j[use],cell=role,nh=wanted,Nh=size,pi=probability,
        r=f['r'][row],q=f['q'][row],who=f['who'][row],peers=j[peers],match=balance,
        miss=miss[use],predict=exposure[use],overlap=load[use],freq=area[use],quiet=low[use],
        change=coef[use],axis=a[use,0],eligible=T(len(j),I))

