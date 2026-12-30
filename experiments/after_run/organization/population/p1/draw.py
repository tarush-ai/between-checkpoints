def draw():
    g0=rng(619821)
    groups=saves*16//29053
    order=[i for j in range(4) for i in range(j,16,4)]
    # First two rows cover all four quarters. Quarter stratum also drawn at random.
    order=(t.stack([perm(4,g0)+4*j for j in range(4)],1)).flatten()
    pool=[saves[groups==i] for i in range(16)]
    pool=[p[perm(len(p),g0)] for p in pool]
    dense=t.stack([p[0] for p in pool])[order]
    primary=dense[:4]
    weights=T([len(p) for p in pool],I)
    assert len(primary)==4 and (primary*4//29053==ar(4)).all()
    all_saves=t.cat(pool)
    tail0=t.cat([p[1:] for p in pool])
    priority=t.cat([ar(len(p)-1) for p in pool])
    tail0=tail0[priority.argsort(stable=True)]
    tail0=tail0[~t.isin(tail0,T(req['anchors'],I))]
    parents=T(req['fresh'],I)
    parents=parents[~t.isin(parents,T([0,2400,4320,7200,9600,14400,22300,22320,26400,29040],I))]
    windows=[]
    counts=[]
    for j in range(8):
        p=parents[parents*8//29053==j]
        counts.append(len(p))
        if len(p):windows.append(p[perm(len(p),g0)[0]])
    starts=t.stack(windows) if windows else ar(0)
    assert t.isin(starts,saves).all() and t.isin(starts+20,saves).all()
    random=t.stack([m[perm(len(m),g0)[:24]] for m in members])
    first=t.full((24576,),29053,device=dev,dtype=I)
    last=t.full_like(first,-1)
    episodes=t.zeros_like(first)
    for j in range(5):
        u,a,z=arr("tile-runs"+str(j),t.int32).view(-1,6)[:,:3].long().T
        assert eligible[u].all() and visible[a].all() and visible[z].all()
        h=z-a>=2
        first.scatter_reduce_(0,u[h],a[h],reduce="amin")
        last.scatter_reduce_(0,u[h],z[h],reduce="amax")
        episodes.scatter_add_(0,u[h],t.ones_like(u[h]))
    assert (first[ids]==29053).sum()==8798
    r,q,who=draw_sites(16*24)
    named=B[:,None]*1536+random
    hist=arr("history",I).view(-1,10)
    k=hist[:,0]//96+1
    assert (visible[k]&visible[k-1]&(k%64==21)).all()
    pick=t.where(hist[:,7]==2047)[0]
    pick=pick[perm(len(pick),g0)]
    ix=hist[pick,2].argsort(stable=True)
    keep=t.cat([T([True],t.bool),hist[pick[ix],2].diff()!=0])
    chosen=pick[ix[keep].sort().values[:96]]
    assert len(chosen)==96
    store=arr("tokenStore",t.int16).view(-1,2048)
    occ=store[chosen]
    assert t.equal(occ[:,0].long()&65535,hist[chosen,9]&65535)
    tab=dict(mask=eligible,first=first[ids].int(),last=last[ids].int(),episodes=episodes[ids].int(),
             random=random,r=r,q=q,who=who,saves=saves,dense=dense,primary=primary,tail=tail0,
             windows=starts,opportunities=T(counts,I),pools=weights,chosen=chosen,source=hist[chosen,0])
    publish('frame',tab,dict(saves=len(saves),adjacent=25164,spans=101,dense=dense,primary=primary,tail=tail0,
        windows=starts,opportunities=counts,pools=weights,eligible=allowed.sum(1),masked=(~allowed).sum(1),
        sample=named,screenMiss=(first[named]==29053).sum(1),occurrences=len(occ),heldTypes=(fold>=3).sum()))

def population(f):
    never=t.zeros_like(eligible)
    never[ids]=f['first']==29053
    return never

