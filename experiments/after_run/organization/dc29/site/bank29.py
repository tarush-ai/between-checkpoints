from lab29 import *
days=[960,5040,11280,22800,29052]
def bits(k):return (ar(2**k)[:,None]>>ar(k))&1
def bank(split,m=2,variant=0,active=None,limit=None):
    # [family, independently crossed assignments, query, position]. Query index m is the spare.
    assert 0<=split<=6 and m in (2,3)
    n=(256 if split in (1,2) else 128) if limit is None else limit
    alt=split in (2,4,6)
    seed=290100+100*m+10*variant+split
    q=t.rand(n,48000,device=D,generator=gen(seed)).topk(90,1).indices+32
    L=7 if alt else 8
    X=bits(m);a=len(X)
    K=q[:,:8*(m+1)].view(n,m+1,8)[:,:,-L:].clone()
    if variant==1:K[:,1,:-1]=q[:,72:72+L-1]
    V=q[:,36:36+2*(m+1)].view(n,m+1,2)
    order=ar(m)
    if alt:order=order.flip(0)
    # Keep an unrelated spare record at the front of every prefix.
    A=t.cat([X,ar(a)[:,None]*0],1)
    truth=V[:,None].expand(-1,a,-1,-1).gather(3,A[None,:,:,None].expand(n,-1,-1,-1)).squeeze(-1)
    other=V[:,None].expand(-1,a,-1,-1).gather(3,1-A[None,:,:,None].expand(n,-1,-1,-1)).squeeze(-1)
    y=t.stack([truth,other],-1)
    pre=t.cat([q[:,70:71]*0+50279,q[:,67:70]],1)[:,None].expand(-1,a,-1)
    pos={}
    for j in [m]+order.tolist():
        v=truth[:,:,j]
        u=K[:,j]
        if active is not None and j<m and j not in active:
            u=q[:,44+j*8:44+j*8+L]
            v=q[:,86+j,None].expand(-1,a)
        pre=t.cat([pre,u[:,None].expand(-1,a,-1),v[:,:,None]],2)
        pos[j]=pre.size(-1)-1
    tail=K[:,None].expand(-1,a,-1,-1).clone()
    if variant==1:tail[:,:,1,:-1]=q[:,None,80:80+L-1]
    x=t.cat([pre[:,:,None].expand(-1,-1,m+1,-1),tail],3)
    e=pre.size(-1)-1
    assert t.equal(x[:,:,0,:e+1],x[:,:,1,:e+1]) and (y[...,0]!=y[...,1]).all()
    return x,y,e,pos
def logp(w,z,y):
    out=[]
    for j in ar(len(y)).split(128):
        lp=dist(w,z[j]);p=lp.gather(1,y[j])
        out.append(t.stack([p[:,0],p[:,0]-p[:,1],p.logsumexp(1)],1))
    return t.cat(out)
def clean(w,x,y):
    z=t.cat([End(w,a).clean for a in x.flatten(0,-2).split(192)])
    return logp(w,z,y.flatten(0,-2)).reshape(*y.shape[:-1],3)
def acc(q):
    a=bits(q.size(2) if q.size(1)==2**q.size(2) else (2 if q.size(1)==4 else 3))
    return t.stack([t.stack([(q[:,a[:,i]==j,i,1]>0).double().mean() for j in (0,1)]) for i in range(a.size(1))])
def center(q):return q-q.mean(1,True)
def R(x):return x.square().mean(0).sqrt()
def discovery(w,split,layers0=range(16),variant=0):
    x,y,at0,pos=bank(split,variant=variant)
    x=x[:,:,:2].flatten(0,2);y=y[:,:,:2].flatten(0,2)
    acts=[];grads=[];scores0=[]
    # No training update. Derivative of the sum of independent full log probabilities.
    for start in range(0,len(x),64):
        u=slice(start,start+64)
        with t.enable_grad():
            z,m=passnet(w,x[u],grad=True)
            lp=nn.linear(z[:,-1],w['ff_out.weight']).log_softmax(-1)
            margin=lp.gather(1,y[u])
            anchor=[m[j][2] for j in layers0]
            grad=t.autograd.grad(margin[:,0].sum(),anchor,allow_unused=True)
            show=t.stack([p[:,at0] for p in anchor])
            g=t.stack([v[:,at0] if v is not None else t.zeros_like(p[:,at0]) for p,v in zip(anchor,grad)])
        acts.append(show.detach());grads.append(g);scores0.append(margin.detach())
        del m,z,lp,anchor,grad,show,g,margin
    a=t.cat(acts,1).reshape(len(layers0),-1,4,2,1536)
    assert (a[:,:,:,0]-a[:,:,:,1]).abs().max()<.0003
    a=a[:,:,:,0]
    g=t.cat(grads,1).reshape(len(layers0),-1,4,2,1536)
    d=t.stack([a-a[:,:,ar(4)^i] for i in (1,2)],3)
    effect=(d*g).mean((1,2))
    magnitude=(d*g).abs().mean((1,2))
    energy=t.stack([params(w,l)[0].norm(dim=0) for l in layers0])*a.square().mean((1,2)).sqrt()
    cross=(g[:,:,:,0]*g[:,:,:,1]).mean((1,2))
    den=g.square().mean((1,2)).sqrt().prod(1).clamp_min(1e-12)
    return a,g,effect,magnitude,energy,cross/den
def nominate(w,split=0):
    a,g,q,p,e,grad=discovery(w,split)
    rows=[]
    for l in range(16):
        u=allowed(l)
        def top(v,exclude=()):
            use=u[~t.isin(u,T(exclude,I))] if len(exclude) else u
            return int(use[v[use].argmax()])
        score=q[l].amin(0)
        joint=top(score)
        A=top(q[l,0]-p[l,1],[joint])
        B=top(q[l,1]-p[l,0],[joint,A])
        def matched(j,omit,quiet):
            rest=u[~t.isin(u,T(omit,I))]
            near=rest[(e[l,rest]-e[l,j]).abs().argsort()[:48]]
            return int(near[p[l,:,near].sum(0).argmin()] if quiet else near[at(len(near),290100+l+j)[0]])
        ids=[joint,A,B]
        for silent in [False,True]:
            for j in (A,B):ids.append(matched(j,ids,silent))
        j=T(ids,I);valid(l,j)
        rows.append(dict(l=l,ids=ids,energy=e[l,j],grad=grad[l,j],effect=q[l,:,j],mag=p[l,:,j],score=score[joint],peak=p[l,:,j].mean()))
    return rows
