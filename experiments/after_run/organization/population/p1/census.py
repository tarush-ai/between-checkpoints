"""One layer prefix feeds all nomination and held contrasts."""
def analysis(w,b,x,j,train):
    L,d,l=features(w,x,b,j)
    z=L["base"]*l
    v=x@d.T
    spread=v[train].std(0).clamp_min(1e-14)
    assoc=lin(z[~train],v[~train])
    half=symmetry(L,l,(spread/32).expand_as(v))
    broad=symmetry(L,l,(spread/2).expand_as(v))
    fast=(L["det"]-1)
    check=symmetry(L,l,(spread/64).expand_as(v))
    causal=half[~train].mean(0)
    numerical=1e-9+(half-check)[~train].abs().mean(0)/3
    practical=.01*rms0(fast[train].flatten())
    floor=t.maximum(numerical,practical)
    cell=solve_sign(assoc,causal,floor,floor)
    site=solve_sign(assoc[None],half[~train],floor,floor)
    burden=((site==1)|(site==2)).sum(0)
    return L,join2(assoc,causal,fast[~train].mean(0),broad[~train].mean(0),
        floor,cell.double(),burden.double(),(site!=4).sum(0).double(),
        L["det"].amin(0),(L["det"]< -1e-8).sum(0).double(),L["radial"].mean(0),
        z.abs().mean(0),z.std(0),lin(z[train],v[train]),fast[train].mean(0),
        L['det'][train].amin(0),L['radial'][train].abs().mean(0),z[train].std(0)),site

def extra(w,b,x,j,L,train):
    u,g,d=rows(w,b,j)
    y=L["base"]
    normed=unit(d)
    pc=unit(center(x[train]).T@center(x[train])@normed.T[:,0])
    cov=center(x[train]).T@center(x[train])
    pc=t.linalg.eigh(cov).eigenvectors[:,-1]
    contrast=unit(x[fold==0].mean(0)-x[fold==1].mean(0))
    rand=unit(t.randn(d.shape,device=dev,dtype=F,generator=rng(619821+b)))
    axes=[normed,pc.expand_as(d),contrast.expand_as(d),rand,unit(d*trio)]
    rival0=t.stack([rival(x,y,a,u,g,d,train) for a in axes])
    v=x@normed.T
    variance=center(v).square().sum(0)
    z=y*norm(d)
    energy=center(v+z).square().sum(0)/variance.clamp_min(1e-20)
    influence=center(z)*center(mlp(w,b,x.float())[0].double()@normed.T-v-z)
    similarity=(unit(center(z[train]).T)@unit(center(z[train]).T).T).fill_diagonal_(0.)
    load=(similarity*(normed@normed.T)).square().sum(1)
    spread=(d[:,axis].square().sum(1)/d.square().sum(1))
    return rival0,join2(energy,influence.mean(0),load,spread,similarity.abs().amax(1))

def opposed(c):return (c==1)|(c==2)

def census(k,w,f,bridge):
    t0=clock()
    training=fold<3
    challengers=t.where(~training)[0]
    pick=challengers[perm(len(challengers),rng(619824))[:4]]
    rootpick=challengers[:12]
    # Full bridge retains the focal 97, with equal rows apart.
    miss=population(f)
    roster=[]
    cases=[]
    context=[]
    if not bridge:
        panel0=t.load(io.BytesIO(raw('short')),map_location=dev,weights_only=True)['X32sites']
        assert panel0['synthetic']=='O only' and panel0['valid'].all()
        dep=t.load(io.BytesIO(raw('deploy')),map_location=dev,weights_only=True)['core']
        copy=dep['copy']['ids'].long()
        assert copy.shape==(32,37)
        occ=arr('tokenStore',t.int16).view(-1,2048)[f['chosen']].long()&65535
        paths=[layers(w,panel0['ids'].long()),layers(w,copy),layers(w,occ)]
    for b,h,z,y in layers(w):
        stepcheck()
        j=members[b]
        x=h[reps,0].double()
        back,_=mlp(w,b,h)
        assert t.equal(back,y)
        if b==15 and 'parentbase'+str(k) in inputs:
            old=loadpart('base'+str(k))
            assert t.equal(old['h'],h[:,0])
        L,metrics,site=analysis(w,b,x,j,training)
        err=audit(w,b,x,j,L)
        assert t.allclose(z[reps,0][:,j].double(),L["base"],atol=.003,rtol=.0005)
        late=h[:,later].reshape(-1,384).double()
        lt=(panelmap['fold'][:,None].expand(-1,6).flatten()<3)
        LL,interior,other=analysis(w,b,late,j,lt)
        axes,group=extra(w,b,x,j,L,training)
        r=roots(w,b,x[rootpick],j,x[training])
        finej=j[::43]
        finer=roots(w,b,x[rootpick],finej,x[training],192)
        fineextra=((finer[...,3]>0)&(r[:,:,::43,3]==0)).sum()
        full=jacobian(w,b,t.cat([x[pick],late[~lt][:2]]),j)
        rr=r[...,3]>0
        positive=rr&(L['det'][rootpick]>1e-8)
        rv=join2(rr.sum((0,1)),positive.sum((0,1)),r[...,4].sum((0,1)),r[...,2].amin((0,1)),r[...,1].sum((0,1)))
        aa=axes[0]
        row=lin(L['base'][panelmap['types']]*norm(rows(w,b,j)[2]),(x@unit(rows(w,b,j)[2]).T)[panelmap['types']])
        stats=dict(id=(j+b*1536).int(),start=metrics.float(),later=interior.float(),axes=axes.transpose(0,1).float(),
                   group=group.float(),roots=rv.float(),row=row.float(),leverage=full['leverage'].transpose(0,1))
        if not bridge:
            (_,h0,n0,_),(_,hc,nc,_),(_,ho,no,_)=[next(path) for path in paths]
            # Use the exact positions of the fixed assays. Only decision products are compared.
            q=panel0['q'].long()
            samples=n0[ar(len(q)),q][:,j].double()
            natural=samples[:64]
            lexical=samples[64:128].reshape(32,2,-1)
            binding=samples[128:160].reshape(8,4,-1)
            copying=nc[:,-1][:,j].double()
            pos=T([1,256,1023,2046],I)
            activity=no[:,pos][:,:,j].double()
            fixed=join2(natural.std(0),rms0(lexical[:,0]-lexical[:,1]),binding.std(1).mean(0),
                        rms0(copying[:16]-copying[16:]),*rms0(activity).unbind(0))
            stats['context']=fixed.float()
        roster.append(stats)
        c=metrics[:,5].long()
        ic=interior[:,5].long()
        danger=(metrics[:,8]<-1e-8)
        valid=full['full'][:,4].bool()
        lead=metrics[:,1].abs().masked_fill(~opposed(c),-1).argmax()
        sample=j.searchsorted(f['random'][b])
        summary=dict(b=b,n=len(j),start=status_report(c),later=status_report(ic),
             site=status_report(site.flatten()),siteRange=opposed(site).sum(1).aminmax() if False else quant(opposed(site).sum(1)),
             effect=signreport(metrics[:,0],metrics[:,1],metrics[:,4],metrics[:,4]),
             half=signreport(metrics[:,0],metrics[:,1],metrics[:,4]*.5,metrics[:,4]*.5)['cells'],
             double=signreport(metrics[:,0],metrics[:,1],metrics[:,4]*2,metrics[:,4]*2)['cells'],
             nonhit=status_report(c[miss[stats['id'].long()]]),random=status_report(c[sample]),
             quantile=quant(metrics[:,[0,1,3,8,11]]),negative=danger.sum(),negativeSites=metrics[:,9].sum(),
             laterNegative=(interior[:,8]<-1e-8).sum(),negativeWhole=(full['full'][valid,0]<0).sum(),
             valid=valid.sum(),essential=(full['leverage'][:,:,0]<-1e-7).sum(),root=rr.sum(),positive=positive.sum(),
             near=r[...,4].sum(),unstable=r[...,1].sum(),auditAdded=fineextra,
             separation=quant(r[...,5][rr]) if rr.any() else None,
             cancellation=(group[:,0]<.5).sum(),independent=err,
             axisError=(axes[:,:,0:1]-axes[:,:,1:]).abs().mean(1),
             leader=join2(j[lead].double(),*metrics[lead,[0,1,3,8,11]].unbind()),supportedLeader=opposed(c[lead]),
             channels=x[:,axis].abs().median(0).values)
        context.append(full['full'])
        cases.append(summary)
    result={n:t.cat([d[n] for d in roster]) for n in roster[0]}
    result.update(jac=t.stack(context),pick=pick,rootpick=rootpick)
    assert t.equal(ids,result['id'].long())
    a=result['start'].double()
    c=a[:,5].long()
    s=result['later'][:,5].long()
    # Keep complete sign census. Continuous full vectors for audit backbone and primary strata.
    sub=ids.searchsorted((B[:,None]*1536+f['random']).flatten())
    selected=t.isin(T([k],I),f['primary']).item()
    packet=dict(address=ids.int(),sample=sub.int(),cells=join2(c,s).byte(),
        magnitude=a[:,1].float(),floor=a[:,4].float(),minDet=a[:,8].float(),
        roots=result['roots'][:,:3].byte(),site=result['start'][:,6:8].short(),
        full=result['jac'],lead=result['start'][:,11].float(),
        channel=t.stack([v['channels'] for v in cases]))
    for n,v in result.items():
        if len(v)==len(ids):packet['sample_'+n]=v[sub]
    if selected:
        packet['nominate']=t.cat([a[:,13:18],result['group'][:,2:4],a[:,11:12]],1).float()
    publish('census'+str(k),packet,dict(W=k,bridge=bridge,byBlock=cases,start=status_report(c),
            later=status_report(s),joint=(c*5+s).bincount(minlength=25).view(5,5),negativeUnits=(a[:,8]<-1e-8).sum(),
            negSites=a[:,9].sum(),laterNegSites=result['later'][:,9].sum(),roots=result['roots'][:,:3].sum(0),
            effect=signreport(a[:,0],a[:,1],a[:,4],a[:,4]),seconds=clock()-t0,
            duration=clock()-begin,nonhit=status_report(c[miss[ids]])))

