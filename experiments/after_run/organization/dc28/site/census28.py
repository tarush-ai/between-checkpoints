"""Fixed quartet across the valid first-token vocabulary. No string frequency weights."""
from lab28 import *
def derivatives(w,x):
    O,P,G=[v.double() for v in params(w,5)]
    P=P*G
    U,V=P.chunk(2)
    inv=(x.square().mean(1,True)+1e-6).rsqrt()
    a,b=(x*inv@P.T).chunk(2,-1)
    s=b.sigmoid()
    D0=(x*inv)
    grads=nn.silu(b)[:,:,None]*U+(a*s*(1+b*(1-s)))[:,:,None]*V
    grads=inv[:,:,None]*(grads-(grads@D0[:,:,None])*D0[:,None]/384)
    return O,grads
def measure(w,ids,Q,bits):
    # Independently compute both forward activations and finite determinant ratios.
    x=w['wte.weight'][ids].double()
    for l in range(6):
        name=f'blocks.{l}.'
        def param(n):return w[name+n+'.weight'].double()
        a=nn.linear(norm(x,param('attn_norm')),param('att_proj')).chunk(3,1)[2]
        x=x+nn.linear(a,param('attn_out'))
        if l<5:
            u,b=nn.linear(norm(x,param('ff_norm')),param('ff_proj')).chunk(2,1)
            x=x+nn.linear(u*nn.silu(b),param('ff_out'))
    O,H=derivatives(w,x)
    J=t.eye(384,device=D,dtype=F)+O@H
    LU,piv=t.linalg.lu_factor(J)
    sig=LU.diagonal(dim1=1,dim2=2).sign().prod(1)*(1-2*((piv!=ar(384)+1).sum(1)%2))
    B=H[:,Q];A=O[:,Q]
    U=t.linalg.lu_solve(LU,piv,A.expand(len(x),-1,-1))
    ratio=t.linalg.det(t.eye(4,device=D,dtype=F)-bits[None,:,:,None]*(B@U)[:,None])
    # direct full determinants, all masks, first member of every shard
    direct=J[0]-A@(bits[:,:,None]*B[0])
    ds,dl=t.linalg.slogdet(direct)
    assert t.equal(ds,ratio[0].sign()*sig[0])
    err=(ratio[0].abs().log()-dl+dl[0]).abs().max()
    assert err<1e-6 and (sig!=0).all() and (ratio!=0).all()
    return sig,ratio,err
def run(item):
    Q=T([1319,1338,449,565],I);valid(5,Q)
    bits=((ar(16)[:,None]>>ar(4))&1).double()
    n=bits.sum(1).long()
    prev=None;series=[]
    for k in item['models']:
        w=physical(k)
        values=[measure(w,u,Q,bits) for u in ar(50280).split(256)]
        sign=t.cat([v[0] for v in values]);r=t.cat([v[1] for v in values])
        flip=r<0;neg=sign<0
        order=n.expand_as(r).masked_fill(~flip,5).amin(1)
        keys=t.where(neg,order,0)
        path=None if prev is None else t.bincount(prev*6+keys,minlength=36).view(6,6)
        prev=keys
        series.append(dict(k=k,n=len(keys),negative=neg.sum(),by_subset=(flip&neg[:,None]).sum(0),
           any_flip=flip.sum(0),minimal=t.bincount(keys,minlength=6),transition=path,
           clear=r.abs().min(),near=(r.abs()<1e-7).sum(),worst=t.stack([v[2] for v in values]).max()))
        print(k,tick(),flush=True)
    return dict(rows=series,roster=Q,mask=bits)
