# Independent reductions from committed tiles. Never accesses held windows.
def verify_runs():
    # Verification uses matched observation endpoints and integer phase counts, no next-hit calculation.
    ph=arr('tile-phase',I).view(5,1014,9)
    info=[]
    for task,n in enumerate((161057,167889,168119,168089,140892)):
        x=arr('tile-runs'+str(task),t.int32).reshape(-1,6).long()
        u,s,e,sign,miss,censor=x[x[:,2]-x[:,1]>=2].T
        assert len(s)==n
        summary=[]
        for r in (1,2,4,8,16,20,32,64,120,240):
            v=ph[task,ph[task,:,0]==r]
            off=v[v[:,2]==0]
            on=v[v[:,2]==1]
            assert t.equal(off[:,1],ar(r)) and t.equal(on[:,1],ar(r))
            full=(e-s+1).clamp_max(r)
            assert off[:,3].sum()==full.sum() and off[:,5].sum()==full[miss==0].sum()
            assert off[:,6].sum()==(e-s+1-2*r).clamp(0,r).sum()
            assert off[:,8].sum()==(e-s+1).sum()
            assert on[:,3].sum()==t.where(e==N-1,r,full).sum()
            assert on[:,5].sum()==t.where(e==N-1,r,full)[miss==0].sum()
            assert off[:,4].sum()==(e-s+1).clamp_max(min(r,2)).sum()
            if r in (1,20,240):
                pattern=t.zeros(N,dtype=I,device=dev)
                pattern[::r]=1;pattern[-1]=1
                prefix=t.nn.functional.pad(pattern.cumsum(0),(1,0))
                hit=prefix[e+1]-prefix[s]
                assert (hit>0).sum()==on[0,3] and (hit>=3).sum()==on[0,6]
                assert ((hit>0)&(miss==0)).sum()==on[0,5]
            summary.append(t.stack([T(r),T(n),off[:,3].double().mean(),off[:,3].min(),off[:,3].max(),on[0,3],on[0,4],on[0,5],on[0,6]]))
        info.append(t.stack(summary))
    return t.stack(info)
def biography():
    # Stream time slices, transpose over a stratified address set, verify streams at shard joins.
    pick=t.cat([t.where(ids//1536==b)[0][::47] for b in range(16)])
    old=arr('tile-events',I).view(8,6,M)
    records=[];sums=[];timeline=[];highest=[];lowest=[];mean=[];widths=[];present=[]
    dates=ar(len(vis))
    draw=t.linspace(0,len(vis)-1,64,device=dev).round().long()
    for i,(ks,_) in manifest.items():
        f=load(i,'moments')[:,:18].view(-1,6,3,M).double()
        h=load(i,'host')
        high=h[:,:,1];low=h[:,:,0]
        highest.append(high[:,:,pick]);lowest.append(low[:,:,pick]);mean.append(f[:,:,0,pick])
        widths.append(div(f[:,:,1,pick].square(),f[:,:,2,pick]))
        present.append(f[:,:,2,pick])
        take=t.isin(T(ks,I),T(vis,I)[draw])
        if take.any():
            timeline.append(t.stack([f[take,0,0],div(f[take,0,1].square(),f[take,0,2]),high[take,0].double(),low[take,0].double()],2).float())
    hi,lo,mu,width,power=map(t.cat,(highest,lowest,mean,widths,present))
    adjacent=T(vis,I).diff()==1
    formulas=[hi[1:]!=hi[:-1],lo[1:]!=lo[:-1],mu[1:]*mu[:-1]<0,
        (hi[1:]==hi[0])&(hi[1:]!=hi[:-1]),(lo[1:]==lo[0])&(lo[1:]!=lo[:-1]),power>0,hi==hi[0],power>power[0]]
    for n,v in enumerate(formulas):assert t.equal((v[adjacent] if n<5 else v).sum(0),old[n,:,pick])
    # Block and layer sensitivity for N extrema turnover, descriptive.
    raw0=arr('tile-biography',F).reshape(-1,7,6)
    k=T(vis,I)
    summary=[]
    for b in (240,480,960):
        ind=t.nn.functional.one_hot(k//b).double()
        hits=ind.T@raw0[:,4].nan_to_num()
        mass=ind.T@raw0[:,4].isfinite().double()
        close(hits.sum(0),old[0].sum(1).double()/M)
        summary.append(dict(width=b,n=(mass[:,0]>0).sum(),rates=quant(div(hits,mass))))
    trajectory=t.cat(timeline)
    assert len(trajectory)==64
    binary('address',trajectory)
    return dict(dates=k[draw],addresses=len(pick),changes=old.sum(2),blocks=summary,
      medians=quant(old.double(),2),initial=quant(width[0],1),terminal=quant(width[-1],1))
def exposure():
    # Reconstruct from only F IDs, excluding unsupported windows.
    valid=timescope(3)+2
    rows=allseries('rows')[valid]
    a=rows[:,:,3]
    tokens=T([253,285,380,432,281,273,936,3212],I).view(4,2)
    use=(a[:,:,None,None]==tokens).any(1).all(-1)
    assert use.sum(0).tolist()==[19024,1089,15765,4]
    lex=allseries('lex')[valid]
    assert t.equal(lex.isfinite(),use[:,:,None,None].expand_as(lex))
    close(lex[:,:,:,0].nanmean((0,2)),T([.7027,1.0995,.6015,1.1185]),.0001)
    return use.sum(0),lex.nanmean((0,2))
def role_history():
    competent,good=leader_screen()
    m=allseries('margins')
    close(m[ok,32:64].mean(1),S['binding_margin'][ok])
    r=allseries('route')
    original=arr('heads.bin').view(2,192,N)[1].T.double()
    assert t.allclose(r[ok],original[ok],atol=1e-7,rtol=1e-7)
    table=[]
    for l,h in regions():
        a=ar(h-l)+l
        z=a[ok[a]]
        table.append(dict(support=len(z),competent=competent[z].sum(),leader=good[z].sum(),mean_binding=m[z,32:64].mean(),context=m[z,64:].mean(),
          contrast=quant(m[z,32:64].mean(1)),route=quant(r[z].max(1).values)))
    return table
phase=verify_runs()
tick('episode intersections')
bio=biography()
tick('biography check')
native,means=exposure()
roles=role_history()
save('verify',dict(phase=phase,bio=bio,native=native,means=means,role=roles,peak=t.cuda.max_memory_reserved()))
