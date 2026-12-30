"""Frozen last-use comparison. Never pair a row sum with a sampled activation."""
from lab30 import *
def units(s):
    return T([r['ordinary']+r['early']+r['quiet'] for r in s],I)
def target(w,z,y):
    q=nn.linear(z,w['ff_out.weight']).log_softmax(-1)
    return -q.gather(-1,y[:,None].expand(*z.shape[:-1],1)).squeeze(-1)
def gradients(e,l,y):
    w=e.w
    with t.enable_grad():
        x=e.post[l].detach().requires_grad_()
        o,p,g=params(w,l)
        u,a=nn.linear(norm(x,g),p).chunk(2,-1)
        f=u*nn.silu(a)
        v=x+nn.linear(f,o)
        z=e.suffix(l,v)
        lp=nn.linear(z,w['ff_out.weight']).log_softmax(-1)
        noise=t.randn(z.shape,device=D,dtype=F,generator=gen(303000+l))
        q=t.stack([-lp[ar(len(y)),y],-lp[ar(len(y)),y.roll(7)],(z*noise[:1]).sum(1),(z*noise).sum(1)])
        gr=[t.autograd.grad(a.sum(),(x,v),retain_graph=True) for a in q]
        signal=t.stack([a[1] for a in gr])
        probe=t.autograd.grad(f[:,int(allowed(l)[0])].sum(),x)[0]
    return gr[0][0],signal,q[0].detach(),probe
def gram(e,l,H,check):
    o,p,g=params(e.w,l)
    x=e.post[l]
    j=allowed(l)
    up,ga=e.pair[l].chunk(2,1)
    r=(x.square().mean(1,True)+1e-6).rsqrt()
    b=H@o[:,j]
    up,ga=up[:,j],ga[:,j]
    f=nn.silu(ga);q=ga.sigmoid()
    h0=up*q*(1+ga*(1-q))
    P,Q=(p*g).chunk(2,0);P=P[j];Q=Q[j]
    left,right=f*b,h0*b
    def formula(L,R):
        a=L.square()*P.square().sum(1)+R.square()*Q.square().sum(1)+2*L*R*(P*Q).sum(1)
        proj=(x@P.T)*L+(x@Q.T)*R
        radial=(r*proj).square()/384
        return r.square()*(a-radial*(1+1e-6*r.square()))
    tick()
    t0=tick();G=formula(left,right);tg=tick()-t0
    t0=tick()
    pre=f[:,:,None]*P+h0[:,:,None]*Q
    J=r[:,:,None]*(pre-x[:,None]*(x[:,None]*pre).mean(-1,True)*r[:,:,None].square())
    direct=(J*b[:,:,None]).square().sum(2)
    td=tick()-t0
    fg=G.view(6,8,-1).sum(1)
    fd=direct.view(6,8,-1).sum(1)
    n=len(j)//10
    first=fg.argsort(descending=True,stable=True);second=fd.argsort(descending=True,stable=True)
    mismatch=(first[:,:n].sort(1).values!=second[:,:n].sort(1).values).any(1)
    near=(fg-fg.gather(1,first[:,n-1:n])).abs()<=fg.amax(1,True)*1e-10
    merged=t.where(near,fd,fg).argsort(descending=True,stable=True)
    unresolved=(merged[:,:n].sort(1).values!=second[:,:n].sort(1).values).any(1)
    top=second[:,0]
    # Scaling the incoming cotangent is a second, radial check.
    scale=(formula(left*2,right*2)-4*G).abs().max()
    num=(direct-G).abs().max()/direct.max().clamp_min(1e-30)
    oracle=(J[:,0]-check).abs().max()
    assert num<1e-8 and oracle<1e-8
    energy=b.square().sum(0);U=direct.sum(0)
    order=energy.argsort(descending=True)[:n]
    leaders=U.argsort(descending=True)[:n]
    A=e.prod[l][:,j].square().mean(0)
    norms=o[:,j].norm(dim=0)
    def ranks(x):
        s=x.sort().values
        return (t.searchsorted(s,x.contiguous())+t.searchsorted(s,x.contiguous(),right=True)).double()/2
    covariates=t.stack([t.ones_like(A),ranks(A),ranks(norms)],1)
    def clean(a):
        v=ranks(a)
        return v-covariates@(t.linalg.pinv(covariates)@v)
    row=dict(l=l,n=len(j),top=n,mismatch=mismatch.sum(),recheck=near.sum(),unresolved=unresolved.sum(),
        exposure_hit=t.isin(order,leaders).sum(),high=j[top],maxerr=num,oracle=oracle,radial=scale,
        coupling=corr(ranks(energy),ranks(U)),partial=corr(clean(energy),clean(U)),times=T([tg,td]),
        gap=(fd.gather(1,second[:,n-1:n])-fd.gather(1,second[:,n:n+1])).amin())
    return row
def edit(e,l,y,J,alpha,beta,base):
    w=e.w
    o,p,g=params(w,l)
    # Retain original forward bits when alpha=0. Beta changes derivative only.
    with t.enable_grad():
        x=e.post[l].expand(len(J),-1,-1).clone().requires_grad_()
        u,a=nn.linear(norm(x,g),p).chunk(2,-1)
        f=u*nn.silu(a)
        flag=(J[:,None,None]==ar(1536))
        r=t.where(flag,(1-alpha)*f.detach()+(1-beta)*(f-f.detach()),f)
        v=x+nn.linear(r,o)
        z=e.suffix(l,v)
        loss=target(w,z,y)
        g0=t.autograd.grad(loss.sum(),x)[0]
    return loss.detach(),1-g0.square().sum(-1)/base
def level(e,l,y,j,start):
    w=e.w;o,p,g=params(w,l)
    dx,s,loss,probe=gradients(e,l,y)
    scale=dx.square().sum(1).clamp_min(1e-25)
    x=e.post[l];r=(x.square().mean(1,True)+1e-6).rsqrt()
    a,b=e.pair[l].chunk(2,-1)
    P,Q=(p*g).chunk(2)
    U,V=a[:,j],b[:,j];H=V.sigmoid()
    pre=nn.silu(V)[:,:,None]*P[j]+(U*H*(1+V*(1-H)))[:,:,None]*Q[j]
    J=r[:,:,None]*(pre-x[:,None]*(x[:,None]*pre).mean(-1,True)*r[:,:,None].square())
    cot=s@o[:,j]
    C=J*cot[0,:,:,None]
    norm0=C.square().sum(2)/scale[:,None]
    impact=2*(C*dx[:,None]).sum(2)/scale[:,None]-norm0
    product=e.prod[l][:,j]
    act=product.abs().mean(0)
    length=o[:,j].norm(dim=0)
    gain=J.norm(dim=2).mean(0)
    with t.no_grad():
        z=e.remove(l,j)
        lesions=t.cat([target(w,u,y) for u in z.split(6)],0)
        now=(lesions-loss).T
    # Destruction target. Top eight ordinary by entry magnitude, four consecutive comparisons.
    ix=norm0[:,:32].mean(0).argsort(descending=True)[:8] if start is None else start
    k=j[ix]
    data=[]
    for alpha,beta in [(0,1),(.1,.1),(1,1)]:
        value,meas=edit(e,l,y,k,alpha,beta,scale)
        if alpha==0:
            mismatch=(value-loss).abs().max()
            ident=(meas-impact[:,ix].T).abs().max()
            assert mismatch<1e-8 and ident<1e-7
        data.append(meas.mean(1))
    finite=(value-lesions[ix]).abs().max()
    assert finite<1e-8
    # Same gain normalization on each arbitrary direction.
    adjusted=nn.normalize(s,dim=2)*s[:1].norm(dim=2,keepdim=True)
    approx=-(adjusted@o[:,j])*product[None]
    arr=t.stack([now.mean(0),now.abs().mean(0),act,length,gain,act*length,gain*act,
            *(u.mean(0) for u in approx),*(u.abs().mean(0) for u in approx),
            norm0.mean(0),impact.mean(0),product.mean(0),cot[0].abs().mean(0)],1)
    signed=t.stack([norm0.mean(0)[ix],impact.mean(0)[ix],*data])
    diagnostic=gram(e,l,s[0],probe) if start is None else {}
    diagnostic.update(identity=ident,same=mismatch,finite=finite)
    return arr,signed,diagnostic,ix
def views(w0,w1,x,y,j):
    vals=[];records=[];selection=[]
    for w in [w0,w1]:
        e=End(w,x);arm=[];v=[]
        for l,J in enumerate(j):
            valid(l,J)
            u,a,c,ix=level(e,l,y,J,None if w is w0 else selection[l])
            arm.append(u);v.append(a)
            if w is w0:
                records.append(c);selection.append(ix)
            else:records[l].update(second=c)
        vals.append((t.stack(arm),t.stack(v)))
        print('FOCUS',len(vals),tick(),flush=True)
        del e
    return records,dict(start=vals[0][0].float(),later=vals[1][0].float(),pair=t.stack([a[1] for a in vals]),selection=t.stack(selection))
