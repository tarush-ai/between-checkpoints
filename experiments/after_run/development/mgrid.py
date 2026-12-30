def signed_roster(reference):
    # Restricted to the frozen five episode questions. Store the signed winners directly.
    # No compatibility claim for new tasks or for recovering activations.
    tick('signed roster')
    start=clock()
    code=reference.contiguous().view(-1,5,16,16).int()
    layer0=ar(16).int()[:,None]
    token=t.where(code==0,0,code.abs()-1536*layer0)
    assert (token>=0).all() and (token<=1536).all()
    token=token+2048*(code<0).int()
    a,b=token[...,::2],token[...,1::2]
    payload=t.stack([a&255,(a>>8)|((b&15)<<4),b>>4],4).byte()
    digest=tensorfile('screen12',payload)
    metadata=t.cat([T(vis,I),ids]).int()
    tensorfile('screenindex',metadata)
    # Reopen the private bytes and decode by base-4096 division, preserving abstentions.
    buf=bytearray(Path('tile-screen12').read_bytes())
    assert sha(buf)==digest
    data=t.frombuffer(buf,dtype=t.uint8).cuda().view(*payload.shape).int()
    limb=(data*T([1,256,65536],t.int32)).sum(-1,dtype=t.int32)
    pair=t.stack([limb%4096,limb//4096],4).reshape_as(code)
    sign=t.where(pair>=2048,-1,1)
    recover=t.where(pair%2048>0,(layer0*1536+pair%2048)*sign,0)
    assert t.equal(recover,code)
    tick('roster roundtrip')
    return dict(bytes=len(buf),index=metadata.numel()*4,slots=code.numel(),nonzero=(code!=0).sum(),
        original=96*M*len(vis)*4,elapsed=clock()-start,digest=digest)
def regrid(codes):
    # Compute exact sparse-run recovery after reducing both precision and time.
    # A gap breaks the sparse run, even when invisible to a periodic observer.
    ks=T(vis,I)
    segment=(~ok).long().cumsum(0)
    results=[]
    for j in range(5):
        source=arr('tile-runs'+str(j),t.int32).view(-1,6).long()
        raw0=source[source[:,2]-source[:,1]>=2]
        addr,a0,b0,sign=raw0[:,:4].T
        group0=addr*2+(sign>0).long()
        ref=group0*(N+2)+a0
        end0=group0*(N+2)+b0
        y=ref.argsort()
        ref=ref[y];end0=end0[y]
        assert (ref.diff()>0).all() and (end0.diff()>0).all()
        for i in range(5):
            for stride in [1,2,4,20]:
                for phase in range(stride):
                    sample=ks%stride==phase
                    time=ks[sample]
                    values=codes[sample,i,j]
                    row,col=t.where(values!=0)
                    record=values[row,col].long()
                    group=(record.abs()-1)*2+(record>0).long()
                    labels=group*(N+2)+time[row]
                    s0=labels.argsort()
                    z=labels[s0]
                    dates0=time[row[s0]]
                    jump=(z.diff()!=stride)|(dates0.diff()!=stride)|(segment[dates0].diff()!=0)
                    cut=t.where(t.nn.functional.pad(jump,(1,1),value=True))[0]
                    long0=cut.diff()>=3
                    start=z[cut[:-1][long0]]
                    end=z[cut[1:][long0]-1]
                    m=t.searchsorted(ref,start)
                    pos=m.clamp_max(len(ref)-1)
                    exact=(ref[pos]==start)&(end0[pos]==end)
                    first=t.searchsorted(end0,start)
                    last=t.searchsorted(ref,end,right=True)
                    overlaps=last-first
                    missed=(t.searchsorted(end,ref)==t.searchsorted(start,end0,right=True))
                    hit=(t.searchsorted(start,ref-1)<t.searchsorted(start,ref+1,right=True))
                    result=t.stack([T(i,I),T(j,I),T(stride,I),T(phase,I),T(len(time),I),T(len(ref),I),
                                    T(len(start),I),exact.sum(),(overlaps==0).sum(),(overlaps>=2).sum(),missed.sum(),hit.sum()])
                    if stride==1:
                        q=T(cells['episodes'][i][j],I)
                        assert t.equal(result[[5,6,7,11]],q[[0,1,2,4]])
                    results.append(result)
        tick('joint cadence '+str(j))
    z=t.stack(results)
    tensorfile('jointcadence',z.int())
    return z
def extra_moments(n,groups):
    # Check information about arbitrary host values, a different target from the episode search.
    mu=w@n
    lines=[t.zeros_like(n),mu.expand_as(n)]
    for group in groups:
        membership=t.nn.functional.one_hot(group,8).double()*w[:,None]
        lines.append(((membership.T@n)/membership.sum(0)[:,None])[group])
    order=n.argsort(dim=0,stable=True)
    weight=w[order].cumsum(0)
    quantile=n.gather(0,order.gather(0,t.stack([(weight<q).sum(0).clamp_max(63) for q in (.05,.5,.95)])))
    lines.append(quantile[1].expand_as(n))
    keep=mu.expand_as(n).clone()
    high=n.argmax(0);low=n.argmin(0)
    keep[high,ar(M)]=n[high,ar(M)]
    keep[low,ar(M)]=n[low,ar(M)]
    lines.append(keep)
    denominator=w@n.square()
    for bit in [8,12,16]:
        if bit==16:
            lines.append(n.half().double());continue
        lim=2**(bit-1)-1
        scales=stacklayers(n.abs().amax(0)).amax(1)[units]/lim
        scales=scales.float().double().clamp_min(1e-30)
        lines.append((n/scales).round().clamp(-lim,lim)*scales)
    rows=[]
    for line in lines:
        abs0=w@(line-n).square()
        cost=div(abs0,denominator)
        signs=w@(line.sign()==n.sign()).double()
        match=(line.argmax(0)==high)&(line.max(0).values>0)&(n.max(0).values>0)
        denom=(n.max(0).values>0)
        rows.append(t.cat([t.stack([abs0.sum()/denominator.sum(),cost.nanmedian(),signs.mean(),match.sum()/denom.sum()]),
                         stacklayers(abs0).sum(1)/stacklayers(denominator).sum(1)]))
    return t.stack(rows)
def relabel(old,now,n):
    # Conditional, post-discovery reference for the reciprocity defect of directed edge swaps.
    # Reassign every vertex of the intact mutual graph within its own stratum. This preserves
    # each degree exactly, as well as triangles, density, components and all group sizes.
    deg=(now>=0).sum(1)
    halves=t.stack([n[i::2].square().mean(0) for i in (0,1)])
    total=halves.mean(0)
    balance=halves.amin(0)/halves.amax(0).clamp_min(1e-30)
    activity=total.argsort().argsort()*5//M
    key=((((units*9+deg)*5)+activity)*2+(balance>.5).long())
    size=t.bincount(key,minlength=1440)
    index=ar(M)
    order=key.argsort(stable=True)
    # Random order within stratum, including unchanged labels. No conditioning on survival.
    rows=[];fixed=[]
    for chunk in range(8):
        p=(key+rand((8,M))).argsort(1)
        inv=t.empty_like(p);inv[:,order]=p
        assert t.equal(deg[inv],deg.expand_as(inv))
        other=inv.argsort(1)
        assert (units[other]==units).all()
        adj=now[inv]
        renumbered=other[ar(len(p))[:,None,None],adj.clamp_min(0)]
        valid=adj>=0
        assert ((renumbered!=index[None,:,None])|~valid).all()
        common=(((renumbered[:,:,:,None]==old[None,:,None,:]).any(-1))&valid).sum(2)
        rows.append(t.stack([(common>=i).double().mean(1) for i in (4,5,6)]+[common.double().mean(1)],1))
        fixed.append((other==index).double().mean(1))
    return t.cat([t.cat(rows).mean(0),t.cat(rows).amax(0),t.stack([t.cat(fixed).mean(),(size==1).sum().double()/M])])
