"""Differentiate attention on a common input. Cross fit a new writer axis in every layer."""
from lab30 import *
import publicio
def sample():
    return natural()[:48].view(6,8,32)
def unit(a):return nn.normalize(a,dim=-1)
def ranks(x):
    a=x.contiguous()
    b=a.sort(-1).values
    return (t.searchsorted(b,a)+t.searchsorted(b,a,right=True)).double()/2
def associations(z,y):
    return corr(ranks(z),ranks(y))
def axes(W,k,l):
    j=allowed(l) if k<100000 else ar(W.size(0))
    j=j[at(len(j),302100+l+W.size(1))]
    v=unit(W[j].double())
    L=t.zeros(len(v),dtype=F,device=D)
    for a in (0,1):
        train=v[1-a::2]
        axis=t.linalg.eigh(train.T@train).eigenvectors[:,-1]
        L[a::2]=(v[a::2]@axis).square()
    return L,v,W[j].double().norm(dim=1)
def branch(w,l,src,probe):
    n=src.size(1);d=src.size(2)//12
    theta=ar(n).float()[:,None]*10000.**(-2*ar(d//2).float()/d)
    def rotate(x):
        a,b=x.chunk(2,-1)
        return t.cat([a*theta.cos()-b*theta.sin(),a*theta.sin()+b*theta.cos()],-1)
    tag=f'blocks.{l}.'
    s=src.detach().requires_grad_()
    gain=w[tag+'attn_norm.weight']
    a=nn.linear(norm(s,gain),w[tag+'att_proj.weight'])
    q,k,v=a.view(len(s),n,3,12,d).permute(2,0,3,1,4)
    p=((rotate(q)@rotate(k).mT)/d**.5).masked_fill(ar(n)>ar(n)[:,None],-t.inf).softmax(-1)
    def out(A,V):
        return nn.linear((A@V).transpose(1,2).reshape_as(s),w[tag+'attn_out.weight'])
    def pull(r):return t.autograd.grad(r,s,probe,retain_graph=True)[0]
    return pull(out(p,v.detach())),pull(out(p.detach(),v))
def measure(w,k,x):
    with t.enable_grad():
        _,net=passnet(w,x.flatten(0,1),grad=True,explicit=True)
    out=[]
    for l in range(len(net)-1):
        H=net[l][0]+net[l][3]
        L,v,length=axes(params(w,l)[0].T,k,l)
        tag=f'blocks.{l+1}.'
        A=w[tag+'att_proj.weight'].double()
        q0,k0,v0=nn.linear(v*w[tag+'attn_norm.weight'].double(),A).chunk(3,1)
        static=associations(L,t.stack([(q0.square()+k0.square()).sum(1),v0.square().sum(1)]))
        g=unit(t.randn(H.shape,dtype=H.dtype,device=D,generator=gen(301950+l)))
        with t.enable_grad():
            q,u=branch(w,l+1,H,g)
            direct=t.autograd.grad(net[l+1][0],net[l][3],g,retain_graph=True)[0]
        err=(q+u+g-direct).norm()/direct.norm()
        assert err<2e-5,err
        def assoc(z):
            a=(z.view(6,-1,v.size(1)).double()@v.T).square().mean(1)
            return associations(L,a)
        b=t.stack([assoc(z0) for z0 in (q,u,g,direct,q-q.mean(1,True),u-u.mean(1,True))])
        def residual(y):
            G=t.stack((t.ones_like(L),ranks(length)),1)
            Y=ranks(y);return Y-(Y@G)@t.linalg.pinv(G)
        def partial(z):
            y=(z.view(6,-1,v.size(1)).double()@v.T).square().mean(1)
            return corr(residual(L),residual(y))
        b=t.cat([b,t.stack([partial(q),partial(u)])])
        med=t.quantile(b,.5,dim=1)
        yes=(med[::2]>.05)&(med[1::2]<-.05)
        out.append(dict(l=l,k=k,n=len(L),static=static,folds=b[:2],med=med,sign=med[0]-med[1],
           success=yes[0],center=yes[2],partial=yes[3],relative=err))
    def count(name):return t.stack([r[name] for r in out]).sum()
    print('PATH',k,tick(),flush=True)
    return dict(k=k,rows=out,count=count('success'),center=count('center'),partial=count('partial'),total=len(out),
          sustained=(count('success')*2>len(out)),max_error=t.stack([r['relative'] for r in out]).max())
def run(item):
    data=sample()
    results=[measure(physical(k),k,data) for k in item['models']]
    for row in publicio.admitted():
        w=publicio.load(row,publicio.spec(row)[0])
        k={'60M':1,'90M':2,'150M':3}[row['model']]*100000+row['W']
        results.append(measure(w,k,data))
    return dict(panels=results,columns='QK V skip full QK_center V_center QK_length V_length')
