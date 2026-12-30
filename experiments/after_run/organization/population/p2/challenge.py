"""Exploratory after the first P1 wave. No change to probability or matched assignments."""
def forecast_check(w,b,h,z,previous):
    j=members[b]
    rows=panelmap['fold']>=3
    x=h[:,later].double()
    y=z[:,later][:,:,j].double()
    u,g,d=globals()['rows'](w,b,j)
    a=unit(d)
    projected=x@a.T
    L=tile(t,x.flatten(0,1),u,g,d,j,allowed,b)
    sd=projected[~rows].flatten(0,1).std(0).clamp_min(1e-14)
    step=(sd/32/norm(d)).expand_as(L['base'])
    plus,p1=ray(t,L,step)
    minus,p2=ray(t,L,-step)
    causal=((plus-minus)/(2*step)-1).masked_fill(~(p1&p2),t.nan).view_as(y)
    direct=L['direct'].view_as(y)
    radial=L['radial'].view_as(y)
    x=projected[rows]
    y=y[rows]*norm(d)
    def slope(x,y):
        return lin(y.flatten(0,1),x.flatten(0,1))
    within=slope(center(x),center(y))
    perHost=slope(x-x.mean(1,True),y-y.mean(1,True))
    total=slope(x,y)
    withinEach=lin(y,x)
    floor=.01*rms0(causal[~rows].flatten())+1e-9
    avg=causal[rows].mean((0,1))
    check=solve_sign(total,avg,floor,floor)
    good=check<4
    contrary=((check==1)|(check==2))
    rates=t.stack([status_report(solve_sign(v,avg,floor,floor)) for v in (total,within,perHost,direct[rows].mean((0,1)),
        radial[rows].mean((0,1)),causal[~rows].mean((0,1)))])
    pos=status_report(solve_sign(withinEach,causal[rows].mean(0),floor,floor).T)
    # Omitted sites and discordant large effects should be visible.
    priority=(avg.abs()*contrary).topk(3).indices
    pick=t.searchsorted(ids,j+1536*b)
    root=previous['roots'][pick]
    leads=root[:,2].topk(3).indices
    return dict(b=b,predictor=rates,position=pos,common=good.sum(),associationErrors=contrary.sum(),
        constantNegativeErrors=(good&(avg>0)).sum(),negativeBurden=avg[good&(avg>0)].abs().sum(),
        associationBurden=avg[contrary].abs().sum(),cases=join2(j[priority],total[priority],within[priority],
        perHost[priority],avg[priority],direct[rows].mean((0,1))[priority],radial[rows].mean((0,1))[priority]),
        proximate=join2(j[leads],*root[leads].T.unbind()))

def coalition(w,b,h,d):
    # Reconstruct only a legitimate whole contraction and eligible columns.
    # Nominate portfolios on one fold by the negative directional derivative of the individual map.
    j=members[b]
    train=h[reps[fold<3],0].double()
    nom=tile(t,train,*rows(w,b,j),j,allowed,b)
    test=t.cat([h[reps[d['pick']],0],h[panelmap['fold']>=3][:,later].flatten(0,1)[:2]]).double()
    a,key,r=keys(b)
    U,G=(w[a].double()*w[r]).chunk(2)
    D=w[key].double()
    x=test
    R=radius(x)[:,None]
    u,g=x@U.T/R,x@G.T/R
    s=g.sigmoid()
    alpha=g*s
    beta=u*s*(1+g*(1-s))
    eye=t.eye(384,dtype=F,device=dev)
    J=eye+((D*alpha[:,None])@U+(D*beta[:,None])@G)/R[:,:,None]-((alpha*u+beta*g)@D.T)[:,:,None]*x[:,None]/(384*R.square()[:,:,None])
    assert t.equal(t.linalg.slogdet(J).sign,d["full"][b,:,0])
    gr=(alpha[:,j,None]*U[j]+beta[:,j,None]*G[j])/R[:,:,None]-(alpha*u+beta*g)[:,j,None]*x[:,None]/(384*R.square()[:,:,None])
    W=D[:,j]
    inv=t.linalg.inv(J)
    part=(gr*(inv@W).mT).sum(-1)
    burden=1-part
    assert (d['full'][b,:,4]==1).all()
    # Keep full J fixed for rank selection. Held-solve ordering is a diagnostic upper comparison.
    nomSort=nom['det'].mean(0).argsort().expand(len(x),-1)
    maxSort=burden.argsort(1)
    signs=[]
    scale=norm(W.T)
    for order in [nomSort,maxSort,*[perm(len(j),rng(24000+b*60+v)).expand(len(x),-1) for v in range(8)]]:
        z=[]
        for width in (1,2,4,8,16,32,64):
            ix=order[:,:width]
            changed=J-W.T[ix].mT@gr[ar(len(x))[:,None],ix]
            sign,ld=t.linalg.slogdet(changed)
            s0=t.linalg.svdvals(changed)
            z.append(sign.masked_fill(s0[:,-1]<1e-8,0))
        signs.append(t.stack(z,1))
    sigs=t.stack(signs)
    base=t.linalg.slogdet(J).sign
    return dict(b=b,whole=base,minimum=burden.amin(1),flips=(burden< -1e-7).sum(1),
        leader=j[maxSort[:,:4]],nomination=j[nomSort[0,:8]],nominal=sigs[0],diagnostic=sigs[1],
        random=(sigs[2:]!=base[:,None]).sum(0),invalid=(sigs[2:]==0).sum(0))


def biography(w,b,h,z,y,final,f,k):
    """Exact finite secant decomposition, invariant to pair order. Adaptive IDs outside design weights."""
    j=T({1:[314,399],2:[1205,370],5:[1319,1338]}[b],I)
    assert allowed[b,j].all()
    U,G,D=rows(w,b,j)
    l=norm(D)
    axis0=unit(D)
    held=fold>=3
    x=h[reps[held],0].double()
    v=x@axis0.T
    t0=1/radius(x)
    a=x@U.T
    c=x@G.T
    u=t0[:,None]*a
    g=t0[:,None]*c
    z0=u*nn.silu(g)
    ab=t.triu_indices(len(x),len(x),offset=1,device=dev)
    i,m=ab.unbind(0)
    avg=lambda f:(f[i]+f[m])/2
    delta=lambda f:f[i]-f[m]
    dv=delta(v)
    den=dv.square().sum(0)
    # First split radius exactly. The remaining transverse term uses the actual off-axis displacement.
    r=radius(x)
    radialAxis=-(dv*avg(v)*2)/(384*(r[i]*r[m]*(r[i]+r[m]))[:,None])
    def split(raw,coef):
        axial=dv*dot(coef,axis0)
        return join2(axial*avg(t0)[:,None],(delta(raw)-axial)*avg(t0)[:,None],
                     avg(raw)*radialAxis,avg(raw)*(delta(t0)[:,None]-radialAxis))
    slope=t.where(delta(g).abs()>1e-13,delta(nn.silu(g))/delta(g),avg(g.sigmoid()*(1+g*(1-g.sigmoid()))))
    parts=avg(nn.silu(g))[:,:,None]*split(a,U)+(avg(u)*slope)[:,:,None]*split(c,G)
    pieces=(dv[:,:,None]*parts*l[None,:,None]).sum(0)/den[:,None]
    assoc=lin(z0*l,v)
    close(pieces.sum(1),assoc,1e-7)
    L=tile(t,x,U,G,D,j,allowed,b)
    leave=t.stack([lin((z0*l)[ar(len(x))!=v0],v[ar(len(x))!=v0]) for v0 in range(len(x))])
    local=(L['det']-1).mean(0)
    # Held construct measured independently of the training bank. No new task labels.
    rows0=ar(len(j))+b*24
    peers=members[b][~t.isin(members[b],j)][:12].view(1,3,4).expand(2,-1,-1)
    sel=dict(unit=j,r=f['r'][rows0],q=f['q'][rows0],peers=peers)
    record=treatment(w,b,h,z,y,final,sel,slice(None))
    loss=record['effects'][:,:,:,0,0].double()
    loss-=loss[:,:,:1].clone()
    outcome=join2(loss[:,:,2],loss[:,:,3],loss[:,:,9]-loss[:,:,8],loss[:,:,11]-loss[:,:,10])
    return dict(W=k,b=b,units=j,association=assoc,pieces=pieces,range=join2(leave.amin(0),leave.amax(0)),
        local=local,term=join2(L['direct'].mean(0),L['radial'].mean(0)),minimum=L['det'].amin(0),
        trio=norm(axis0[:,axis]).square(),outcomes=outcome,who=f['who'][rows0],q=f['q'][rows0],
        intervention=record['local'][:,:,0],floor=t.maximum(T(.001),5*record['local'][:,:,3]))

