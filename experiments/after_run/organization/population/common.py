"""Shared CUDA-only discovery frame, panel, sign and suffix estimands."""
allowed=eligible.view(16,1536)
ids=t.where(eligible)[0]
members=[t.where(row)[0] for row in allowed]
dates=[k for k,_ in req["segments"]]
provenance=doc("provenance")
visible=T([o is not None for o in provenance],t.bool)
saves=T([i for i,o in enumerate(provenance) if o is not None and o[3] is not None],I)
assert visible.sum()==25265 and (visible[1:]&visible[:-1]).sum()==25164 and len(saves)==1248
hosts,block=original_panel()
panelmap=assign(hosts)
reps=panelmap['reps']
fold=panelmap['fold'][reps]
later=T([1,2,7,15,31,62],I)
B=ar(16)
def model(m):
    w={n.removeprefix("model/transformer."):v for n,v in m.items() if n.startswith("model/")}
    assert len(w)==99
    return w

def keys(b):
    return tuple(f"blocks.{b}.{a}.weight" for a in ["ff_proj","ff_out","ff_norm"])

def rows(w,b,idx):
    a,d,r=keys(b)
    u,g=w[a].chunk(2)
    assert allowed[b,idx].all()
    return u[idx].double()*w[r],g[idx].double()*w[r],w[d].T[idx].double()

def mlp(w,b,x):
    a,d,r=keys(b)
    u,g=nn.linear(rms(x)*w[r],w[a]).chunk(2,-1)
    z=u*nn.silu(g)
    return x+nn.linear(z,w[d]),z

def layers(w,tokens=hosts):
    x=w["wte.weight"][tokens]
    for b in range(16):
        x,z,h,*_=block(w,b,x,record=True)
        yield b,h,z,x

def features(w,x,b,idx):
    u,g,d=rows(w,b,idx)
    L=tile(t,x,u,g,d,idx,allowed,b)
    l=norm(d)
    assert (l>0).all()
    return L,unit(d),l

def stepcheck():
    assert not Path("stop").exists()

def rms0(a,dim=0):return a.square().mean(dim).sqrt()
def zscore(x):return center(x)/x.std(0,unbiased=False).clamp_min(1e-12)
def ranks(x):return x.argsort(stable=True).argsort(stable=True).double()/max(len(x)-1,1)
def top(x):return ranks(x)>=.95
def join2(*v):return t.stack(v,-1)
def solve_sign(x,y,fx,fy):
    good=(x.abs()>fx)&(y.abs()>fy)&x.isfinite()&y.isfinite()
    return t.where(good,2*(x>0).long()+(y>0).long(),4)

def signreport(x,y,fx,fy,dim=0):
    c=solve_sign(x,y,fx,fy)
    weight=t.where(c==4,0.,y.abs())
    return dict(cells=t.stack([(c==j).sum(dim) for j in range(5)],-1),
                absError=(weight*((c==1)|(c==2))).sum(dim),absResolved=weight.sum(dim))

def draw_sites(n):
    # Four distinct held start groups, four different later groups with random positions.
    choices=t.where(fold>=3)[0]
    a=t.rand((n,len(choices)),device=dev,generator=rng(619847))
    who=choices[a.argsort(1)[:,:8]]
    pos=t.zeros_like(who)
    pos[:,4:]=later[t.randint(6,(n,4),device=dev,generator=rng(619839))]
    return reps[who],pos,who

def frame():
    f=loadpart('frame')
    assert t.equal(f['mask'],eligible) and t.equal(f['saves'],saves)
    assert allowed[B[:,None],f['random']].all()
    return f

def tail(w,b,x):
    for j in range(b+1,16):x=block(w,j,x)
    return x

def at(w,y,target):
    a=readout(w,y).double()
    p=a.log_softmax(-1)
    return -p.gather(-1,target[...,None]).squeeze(-1),a,p

def score(w,base,edited,r,q):
    # [arms,sites,64,384], original sequence index r, predictor q.
    H,N=edited.shape[:2]
    p=join2(q,q+1)
    labels=hosts[r[:,None],(p+1).clamp_max(63)]
    key=ar(N)[:,None]
    before,za,pa=at(w,base[key,p],labels)
    loss,z,logp=at(w,edited[:,key,p],labels[None].expand(H,-1,-1))
    rank=lambda u:(u>u.gather(-1,labels[None,...,None].expand(u.size(0),-1,-1,1))).sum(-1)
    dz=z-za
    return join2(loss-before,(pa.exp()*(pa-logp)).sum(-1),
                 (logp.exp()*(logp-pa)).sum(-1),dz.std(-1,unbiased=False),
                 (rank(z)-rank(za[None])).double()).masked_fill((p>=63)[None,:,:,None],t.nan)

def lin(s,x):return (center(s)*center(x)).sum(0)/center(x).square().sum(0).clamp_min(1e-30)

def paired(x,w,b,j):
    u,g,d=rows(w,b,j)
    a=dot(x,u)/radius(x)
    c=dot(x,g)/radius(x)
    return a*nn.silu(c)

def status_report(c):
    return t.stack([(c==j).sum(0) for j in range(5)],-1)


def inference(values,host,calendar,blocksize):
    # values[D,16,R,8,E], a common address panel repeated at each parent.
    n,b,r,m,e=values.shape
    assert b==16 and t.isfinite(values).all()
    values=values.double()
    weights=blocksize.double()/blocksize.sum()
    def integrate(v):
        return (v.mean((2,3))*weights[None,:,None]).sum(1)
    perDate=integrate(values)
    perUnit=values.mean((0,3))
    est=perDate.mean(0)
    bySite=nn.one_hot(host,97).double().reshape(-1,97)
    out=bySite.T@values.mean(0).reshape(-1,e)
    sites=div(out,bySite.sum(0)[:,None])
    loo=(perDate.sum(0)-perDate)/max(1,n-1)
    g=rng(619846)
    def weights0(shape):
        return -t.rand(shape,device=dev,generator=g,dtype=F).clamp_min(1e-15).log()
    draws=[]
    maxs=[]
    for _ in range(256):
        a=weights0((16,r,1))
        h=weights0((97,))[host]
        w=a*h
        dt=weights0((n,))
        v=(values*dt[:,None,None,None,None]).sum(0)/dt.sum()
        layers0=(w[...,None]*v).sum((1,2))/w.sum((1,2))[:,None]
        draws.append((weights[:,None]*layers0).sum(0))
        maxs.append((layers0-perUnit.mean(1)).abs().max())
    # Simultaneous absolute deviation sensitivity, not a claim of seed-level coverage.
    return dict(mean=est,byParent=perDate,unitQuantiles=quant(perUnit.flatten(0,1)),siteQuantiles=quant(sites),
         leaveParent=quant(loo) if n>1 else None,cluster=quant(t.stack(draws)),simultaneous=t.quantile(t.stack(maxs),.95),
         physical=join2(est*(23521/24576),(est*23521+1055)/24576),calendar=calendar,
         perLayer=perUnit.mean(1))

def hypergeometric(M,n,k):
    # Exact tail inversion for count of addresses with a binary property at the sampled sites.
    def choose(a,b):
        bad=(a<b)|(b<0)
        return (t.lgamma(a+1)-t.lgamma(b+1)-t.lgamma(a-b+1)).masked_fill(bad,-t.inf)
    j=ar(n+1).double()
    K=ar(M+1).double()[:,None]
    prob=(choose(K,j)+choose(M-K,n-j)-choose(T(M),T(n))).exp()
    return join2(((prob*(j>=k)).sum(1)>=.025).long().argmax(),
                 ((prob*(j<=k)).sum(1)>=.025).long().sum()-1)

