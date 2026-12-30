from lab28 import *
from itertools import combinations
def field(w,l,X):
    O,P,G=(q.double() for q in params(w,l))
    U,V=(P*G).chunk(2)
    J=T([1319,1338,449,565],I);valid(l,J)
    u=allowed(l);rest=u[~t.isin(u,J)]
    random=rest[at(len(rest),28055)[:256]].view(-1,4)
    distance=(O.T[rest].norm(dim=-1).log()[:,None]-O.T[J].norm(dim=-1).log()).abs()
    matched=rest[distance.argsort(0)[:32]]
    ids=t.cat((J[None],random,matched))
    masks=[list(combinations(range(4),m)) for m in (1,2,3)]
    eye=t.eye(384,dtype=F,device=D)
    out=[];verify=[]
    for x in X.double().split(32):
        inv=(x.square().mean(1,True)+1e-6).rsqrt()
        a,b=(x*inv@(P*G).T).chunk(2,-1)
        g=b.sigmoid()
        local=nn.silu(b)[:,:,None]*U+(a*g*(1+b*(1-g)))[:,:,None]*V
        grad=local*inv[:,:,None]-(local@x.unsqueeze(-1))*x[:,None]*inv[:,:,None]**3/384
        base=eye+O@grad
        sign,log=t.linalg.slogdet(base)
        invW=t.linalg.solve(base,O)
        H=grad[:,ids];B=O.T[ids].mT
        M=t.eye(4,device=D,dtype=F)-H@invW.mT[:,ids].mT
        ratio=t.linalg.det(M)
        allsingle=1-(grad[:,u]*invW.mT[:,u]).sum(-1)
        singles=1-(grad[:,J]*invW.mT[:,J]).sum(-1)
        subs=[t.linalg.det(M[:,0][:,T(L,I)].gather(3,T(L,I)[None,:,None,:].expand(len(x),-1,len(L[0]),-1))) for L in masks]
        solo=t.linalg.det(t.eye(4,device=D,dtype=F)+H[:,0]@B[0])
        direct=base-B[0]@H[:,0]
        s2,b2=t.linalg.slogdet(direct)
        assert t.equal(sign*ratio[:,0].sign(),s2)
        verified=(log+ratio[:,0].abs().log()-b2).abs()
        assert verified.max()<1e-7
        test=(sign<0)&(s2>0)&(singles>0).all(1)
        vals=t.stack((sign,s2,solo,(singles<0).sum(1),(allsingle<0).sum(1),test,
             (t.cat(subs,1)<0).sum(1),(ratio[:,1:65]<0).sum(1),(ratio[:,65:]<0).sum(1),
             singles.abs().amin(1),ratio[:,0].abs(),verified),1)
        out.append(vals)
        def mlp(r):
            f1,f2=nn.linear(norm(r,G),P).chunk(2)
            return r+O@(f1*nn.silu(f2))
        with t.enable_grad():ad=t.autograd.functional.jacobian(mlp,x[0],vectorize=True)
        sv=t.linalg.svdvals(t.stack([base[0],direct[0]]))
        verify.append(t.stack([(ad-base[0]).abs().max(),sv[:,-1].min(),(sv[:,0]/sv[:,-1]).max()]))
    q=t.cat(out);check=t.stack(verify)
    assert check[:,0].max()<1e-7
    return dict(n=len(q),negative=(q[:,0]<0).sum(),after_positive=(q[:,1]>0).sum(),isolated=(q[:,2]<0).sum(),
      hits=q[:,5].sum(),proper=((q[:,5]>0)&(q[:,6]==0)).sum(),all_visible=((q[:,5]>0)&(q[:,4]==0)).sum(),
      anysingle=(q[:,4]>0).sum(),single=(q[:,3]>0).sum(),random=q[:,7].sum(),matched=q[:,8].sum(),valid_matched=(matched.sort(1).values.diff(dim=1)>0).all(1).sum(),
      min_single=q[:,9].min(),min_ratio=q[:,10].min(),err=q[:,11].max(),ad_err=check[:,0].max(),min_sv_sample=check[:,1].min(),max_condition_sample=check[:,2].max())
def collide(w,l,x):
    O,P,G=(q.double() for q in params(w,l))
    def fn(v):
        a,b=nn.linear(norm(v,G),P).chunk(2,-1)
        return v+nn.linear(a*nn.silu(b),O)
    def direct(v):
        a,b=(v/(v.pow(2).sum(-1,True)/384+1e-6).sqrt()@(P*G).T).chunk(2,-1)
        return v+(a*b*b.sigmoid())@O.T
    def distances(v):
        return t.cdist(v,v,compute_mode='donot_use_mm_for_euclid_dist')
    x=x.double();y=fn(x)
    def med(u):
        a=distances(u[:128]);return a[a>0].median()
    b,c=med(x),med(y)
    out=[]
    for X,Y in zip(x[128:].chunk(2),y[128:].chunk(2)):
        a=distances(X)/b;d=distances(Y)/c
        ok=(a>=.1).triu(1)
        i=d.masked_fill(~ok,t.inf).argmin()
        p,q=i//len(d),i%len(d)
        independent=direct(X)
        d2=distances(independent)/c
        u=a.masked_fill(a==0,t.inf).argmin(1)
        r=ar(len(a))
        out.append(dict(n=ok.sum(),total=len(X)*(len(X)-1)//2,hits=(ok&(d<=.0001)&(d2<=.0001)).sum(),
           pair=t.stack((p,q)),closest=d[p,q],input=a[p,q],recheck=d2[p,q],error=(d-d2).abs().max(),
           nearest=quant(d[r,u]),random=quant(d[r,r.roll(17)]),scales=t.stack([b,c])))
    return out
def run(item):
    x=natural()
    out=[]
    for k in item['models']:
        w=physical(k)
        z,m=passnet(w,x,grad=False,explicit=True)
        for l in (5,15):
            out.append(dict(k=k,l=l,rows=collide(w,l,m[l][0][:,-1])))
        if k==22800:
            held=m[5][0][128:,0]
            checks=[field(w,5,a) for a in held.chunk(2)]
    return dict(collision=out,fold=checks,distinct=x[128:,0].unique().numel(),starts=len(held))
