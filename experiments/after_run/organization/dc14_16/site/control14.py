"""Follow-up after matched pairing loss. Full position-aligned exchanges and forward reruns."""
from natural14 import *
def geometry(w,k,fit,x,m):
    j=roster(w,k,2)
    v=params(w,2)[0].T[j].double()
    n=v.norm(dim=1)
    ax=t.stack([u["b"][0] for u in fit["spec"]])[ar(len(j))%2]
    parts0=[]
    for i in range(0,len(x),4):
        q,p=propagate(w,x[i:i+4],m[i:i+4])
        raw,(dot,K,g,extra)=core(w,2,j,p[2],ax,True)
        parts0.append((raw,dot,K,g))
        del p
        tick()
    raw,dot,K,g=zip(*parts0)
    return t.stack(raw).sum(0),t.cat(dot),t.cat(K),t.cat(g)
def strata(w,k,spec,cal):
    labels=[]
    for z,u in enumerate(spec):
        n=params(w,2)[0].T[u["j"]].double().norm(dim=1)
        rms=cal[z::2]
        def qr(x):return (4*rank(x)/len(x)).long()
        order=[qr(n),qr(rms),qr(rms/n),qr(rms)*4+qr(n),qr(u["L"]),qr(rms)*4+qr(u["L"])]
        labels.append([(v,permute(v,30701+i+15*z)[0]) for i,v in enumerate(order)])
    return labels
def analyze(w,k,data,z,u,mapping,stamp):
    raw,dot,K,g=data
    E,Y,U,A,H,S=raw[:,z::2]
    v=params(w,2)[0].T[u['j']].double()
    n=v.norm(dim=1)
    e0=dot[:,z::2]
    a=u["axes"][0]
    ep=(e0-(g@a)[:,None]*(unit(v)@a)).square()/(1-u["L"])
    K=K[:,z::2]
    cross=e0.square().T@K
    cp=ep.T@K
    assert t.allclose(U,cross.diag(),rtol=1e-8,atol=1e-27)
    r0=rho(E,U);r1=rho(A,H)
    tests=[]
    for lab,p in mapping:
        raw=rho(E,cross[ar(len(n)),p.long()])
        chan=rho(A,cp[ar(len(n)),p.long()])
        rem=lab>0
        tests.append(t.stack([raw.quantile(.5)-r0,(r1-r0)-(chan-raw).quantile(.5),rho(E[rem],U[rem]),rho(A[rem],H[rem])]))
    high=u["panels"][0]
    dec=(rank(u["L"])*10/len(n)).long()
    mass=t.stack([E,Y,U,n,S*n.square(),u["L"],E*Y/len(g)])
    panel=t.stack([mass[:,dec==d].sum(1)/mass.sum(1) for d in range(10)])
    score=(E>t.quantile(E,.75))&(U<t.quantile(U,.25))
    feat=u["feature"]
    highscore=t.stack([score[p].double().mean() for p in (high,*feat[:, :].argsort()[:,:len(high)])])
    # Split one arm into all 8 coordinate subsets. Zero coordinates then restore length.
    def ablation(trio):
        mask=(((ar(8)[:,None]>>ar(3))%2).bool()[:,:,None]&(ar(v.size(1))==trio[:,None])).any(1)
        loss=[];dropped=[]
        # Reduce the correction by GEMM against coordinate subset products.
        C=unit(v)
        rhs=C[:,trio]
        B=g[:,trio]
        prod=e0.T@B;weighted=(e0*K).T@B
        Z=t.einsum("pi,pj->pij",B,B).flatten(1)
        second=Z.sum(0);third=K.T@Z
        for keep in mask[:,trio]:
            coeff=rhs*keep
            sq=(coeff[:,:,None]*coeff[:,None,:]).flatten(1)
            d=1-coeff.square().sum(1)
            assert d.min()>1e-10
            a=(E-2*(prod*coeff).sum(1)+(sq*second).sum(1))/d
            b=(U-2*(weighted*coeff).sum(1)+(sq*third).sum(1))/d
            loss.append(rho(a,b))
            dropped.append(1-d.mean())
        y=t.stack(loss)
        return t.cat([y,(y[7]-y[3]-y[5]-y[6]+y[1]+y[2]+y[4]-y[0])[None],t.stack(dropped)])
    other=unit(v).square().sum(0)
    available=ar(len(a))[~t.isin(ar(len(a)),u["trio"])]
    match=[]
    for i in u["trio"]:
        r=available[(other[available]-other[i]).abs().argmin()]
        match.append(r)
        available=available[available!=r]
    top=ablation(u["trio"]);sham=ablation(t.stack(match))
    return t.stack(tests),panel,highscore,top,sham
def interventions(w,k,fit,x,m):
    j=roster(w,k,2)
    o,p,b=params(w,2)
    v=o[:,j].T.double()
    a=t.stack([u["b"][0] for u in fit["spec"]])[ar(len(j))%2]
    hi=t.cat([r["panels"][0]*2+z for z,r in enumerate(fit["spec"])])
    at0=unit(v)
    alt=unit(at0-(at0*a).sum(-1,True)*a)
    cos=(at0*alt).sum(1,True)
    rng=gen(31982)
    d=t.randn(v.shape,generator=rng,device=D,dtype=F)
    sham=cos*at0+(1-cos.square()).clamp_min(0).sqrt()*unit(d-(at0*d).sum(1,True)*at0)
    assert t.allclose((sham-at0).norm(dim=1),(alt-at0).norm(dim=1),atol=1e-9)
    evaluate=[]
    for arm in ("base","scale","axis","sham"):
        ww=dict(w)
        op=o.clone();pj=p.clone()
        if arm=="scale":
            scale=(2.**(ar(len(j))%9-4))*t.where(ar(len(j))%2==0,1.,-1.)
            op[:,j]/=scale
            pj[j]*=scale[:,None]
        if arm in ("axis","sham"):
            op[:,j[hi]]=((alt if arm=="axis" else sham)[hi]*v[hi].norm(dim=1,keepdim=True)).T.float()
        ww["blocks.2.ff_out.weight"]=op
        ww["blocks.2.ff_proj.weight"]=pj
        part,q=propagate(ww,x,m)
        row=core(ww,2,j,q[2],a)
        write=q[2][2][:,j]@op[:,j].T
        if arm=="base":
            ref,g,loss,output=row,q[2][-1],part["loss"],write
        n=op[:,j].double().square().sum(0)
        E,K,U=row[:3]
        aa=q[2][-1]
        res=t.cat([t.stack([rho(E,U),rho(n*E,U),rho(row[2],ref[2]),(part["loss"]-loss).double().mean(),
            (part["loss"]-loss).double().abs().mean(),(aa-g).norm()/g.norm(),(output-write).norm()/output.norm()]),
            (row[:3]-ref[:3]).norm(dim=1)/ref[:3].norm(dim=1)])
        evaluate.append(res)
    return t.stack(evaluate)
def run(s):
    t.use_deterministic_algorithms(True)
    k=int(key[7:])
    w=load(k)
    fit=prior(policy.inputs[key][0])[k]
    prior0=prior("natural"+str(k))
    cal,_=calibrate(w,k,*batch(11761))
    lab=strata(w,k,fit["spec"],cal[0])
    out=[]
    for i in policy.held:
        x,m=batch(i)
        raw=geometry(w,k,fit,x,m)
        y=prior0[i]["raw"][2]
        drift=(raw[0]-y).norm(dim=1)/y.norm(dim=1)
        def decision(d):
            return t.stack([scores(f["L"],*d[:5,z::2]) for z,f in enumerate(fit["spec"])])
        delta=decision(raw[0])-decision(y)
        emit("DRIFT",[i,drift,rho(y,raw[0]),delta])
        assert drift.max()<1e-5 and delta.abs().max()<.0001
        if i==policy.held[0]:
            _,p=propagate(w,x[:4],m[:4])
            g=p[2][-1].double()
            assert t.equal(raw[3][:len(g)],g)
            del p
        rows=[analyze(w,k,raw,z,u,lab[z],i) for z,u in enumerate(fit["spec"])]
        edit=interventions(w,k,fit,x[:4],m[:4])
        stats=[t.stack(r).mean(0) for r in zip(*rows)]+[edit]
        emit("BREAK",[i,*stats])
        out.append(stats)
        del raw
    return {n:t.stack(r).quantile(.5,dim=0) for n,r in zip(("match","mass","precision","trio","alternate","rerun"),zip(*out))},out

