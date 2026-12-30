"""Independent census from the quartet-absent map. Compare identical supports across ages."""
from lab28 import *
def four(w,tokens,Q,bit,eligible):
    x=w["wte.weight"][tokens].double()
    for j in range(6):
        b='blocks.%d.'%j
        z=x/(1.e-6+x.square().sum(1,True)/384).sqrt()*w[b+'attn_norm.weight'].double()
        x=x+z@w[b+'att_proj.weight'][768:].double().T@w[b+'attn_out.weight'].double().T
        W,P,G=(m.double() for m in params(w,j))
        if j<5:
            a,g=(x/(x.square().sum(1,True)/384+1e-6).sqrt()@(P*G).T).chunk(2,-1)
            x=x+(a*g*g.sigmoid())@W.T
    # Independent forward-mode automatic differentiation, no analytic gate derivative.
    def fn(x):
        a,b=(P@(G*x/(1e-6+x.square().sum()/384).sqrt())).chunk(2)
        return a*nn.silu(b)
    with t.enable_grad():H=t.func.vmap(t.func.jacfwd(fn))(x)
    eye=t.eye(384,device=D,dtype=F)
    J=eye+W@H
    B=H[:,Q]
    A=W[:,Q]
    without=J-A@B
    sign=t.linalg.slogdet(without).sign
    # Rank additions to the opposite base. No LU permutation or pivot reconstruction.
    X=t.linalg.solve(without,A.expand(len(x),-1,-1))
    R=t.linalg.det(t.eye(4,device=D,dtype=F)+(1-bit[None,:,:,None])*(B@X)[:,None])
    orientation=R.sign()*sign[:,None]
    base=t.linalg.slogdet(J).sign
    assert t.equal(base,orientation[:,0]) and (orientation!=0).all()
    # All eligible singleton controls without exposing identities for excluded units.
    V=t.linalg.solve(J,W[:,eligible].expand(len(x),-1,-1))
    singleton=1-(H[:,eligible]*V.mT).sum(2)
    singles=(singleton<0).sum(1)
    # Direct complete determinants for every near boundary, including the opposite pivot near zero.
    rare=((R.abs().amin(1)<1e-4)|(R.abs().amax(1)>1e4)|(R.abs().amin(1)/R[:,0].abs()<1e-4)).nonzero().flatten()
    use=t.cat((ar(1),rare)).unique()
    for p in use.split(16):
        raw=J[p,None]-A@(bit[None,:,:,None]*B[p,None])
        assert t.equal(t.linalg.slogdet(raw).sign,orientation[p])
    return orientation,singles,len(use),singleton.abs().min()
def run(item):
    expected=receipt('census')['rows']
    Q=T([1319,1338,449,565],I)
    ids=allowed(5)
    bit=((ar(16)[:,None]>>ar(4))&1).double()
    out=[];codes=[];singles=[]
    for i,k in enumerate(item['models']):
        w=physical(k)
        data=[four(w,q,Q,bit,ids) for q in ar(50280).split(192)]
        signs=t.cat([d[0] for d in data]);counts=t.cat([d[1] for d in data])
        negative=signs[:,0]<0
        reverse=(signs>0)&negative[:,None]
        order=bit.sum(1).long().expand_as(signs).masked_fill(~reverse,5).min(1).values
        key=t.where(negative,order,0)
        compare=t.bincount(key,minlength=6)
        assert t.equal(reverse.sum(0),T(expected[i]['by_subset'],I))
        assert t.equal(compare,T(expected[i]['minimal'],I))
        codes.append(key);singles.append(counts)
        out.append(dict(k=k,negative=negative.sum(),minimal=compare,direct=sum(a[2] for a in data),any_eligible=(negative&(counts>0)).sum(),
            outside=((key>1)&(counts>0)).sum(),single_clear=t.stack([a[3] for a in data]).min(),
            robust_all=((key>1)&(key<5)&(counts==0)&reverse[:,15]).sum()))
        print('matched',k,tick(),flush=True)
    a=t.stack(codes);s=t.stack(singles)
    def matched(mask):
        c=a[:,mask]
        return dict(n=c.size(1),levels=t.stack([v.bincount(minlength=6) for v in c]),
                other=((s[:,mask]>0)&(c>1)).sum(1),any_single=(s[:,mask]>0).sum(1),
                flow=(c[1]*6+c[-1]).bincount(minlength=36).view(6,6))
    return dict(rows=out,persistent=matched((a[1:]>0).all(0)),shared=matched((a[1]>0)&(a[-1]>0)),singleton=matched((a[1]==1)&(a[-1]>0)))
