"""FP64 continuous map, independently evaluated signed alternatives and aggregate Jacobians."""
def isolation(w,b,x,j):
    u,g,d=rows(w,b,j)
    return tile(t,x,u,g,d,j,allowed,b)

def symmetry(L,l,dx):
    step=dx/l
    plus,pa=ray(t,L,step)
    minus,ma=ray(t,L,-step)
    return ((plus-minus)/(2*step)-1).masked_fill(~(pa&ma),t.nan)

def audit(w,b,x,j,L):
    sel=ar(len(j))[::61]
    u,g,d=rows(w,b,j[sel])
    step=norm(x)[:,None]*.00001/norm(d)
    def direct(h):
        return (dot(h,u)*nn.silu(dot(h,g)/radius(h)))/radius(h)
    xx=x[:,None,:].expand(-1,len(sel),-1)
    fine=(direct(xx+scale(d,step))-direct(xx-scale(d,step)))/(2*step)
    close(direct(xx),L["base"][:,sel],1e-8)
    err=(fine+1-L['det'][:,sel]).abs()
    assert (err<1e-5*(1+L['det'][:,sel].abs())).all()
    # A collinear cancellation must not acquire a spurious sign.
    z=d[:1]
    test=tile(t,z,u[:1],g[:1],d[:1],j[sel[:1]],allowed,b)
    assert not ray(t,test,T([[-1.]]))[1].any()
    return err.max()

def jacobian(w,b,x,j):
    a,key,r=keys(b)
    up,gate=(w[a].double()*w[r]).chunk(2)
    D=w[key].double()
    rr=radius(x)[:,None]
    u,g=x@up.T/rr,x@gate.T/rr
    s=g.sigmoid()
    ga=g*s
    gb=u*s*(1+g*(1-s))
    # The full contraction includes all columns, individual diagnostics only gather j.
    F0=(D*ga[:,None])@up+(D*gb[:,None])@gate
    eye=t.eye(384,device=dev,dtype=F)
    J=eye+F0/rr[:,:,None]-((ga*u+gb*g)@D.T)[:,:,None]*x[:,None]/(384*rr.square()[:,:,None])
    A=(ga[:,j,None]*up[j]+gb[:,j,None]*gate[j])/rr[:,:,None]
    gradients=A-(ga*u+gb*g)[:,j,None]*x[:,None]/(384*rr.square()[:,:,None])
    d=D[:,j].T
    inv,info=t.linalg.inv_ex(J)
    sign,log=t.linalg.slogdet(J)
    residual=(J@inv-eye).norm(dim=(1,2))
    cond=J.norm(dim=(1,2))*inv.norm(dim=(1,2))
    valid=(info==0)&(cond<1e10)&(residual<1e-7)&(sign!=0)
    leverage=(gradients*(inv@d.T).mT).sum(-1)
    remainder=384-inv.diagonal(dim1=1,dim2=2).sum(-1)-leverage.sum(1)
    direct=(J@unit(d).T).norm(dim=1)
    twin=inv.mT@unit(d).T
    gain=1/twin.norm(dim=1)
    transverse=((inv@twin)*gain[:,None].square()-unit(d).T).norm(dim=1)
    ratio=1-leverage
    pick=ratio.abs().argmin(1)
    alt=J-d[pick,:,None]*gradients[ar(len(x)),pick,None,:]
    test=t.linalg.slogdet(alt)
    good=valid&(ratio[ar(len(x)),pick].abs()>1e-7)
    assert (test.sign[good]==(sign*ratio[ar(len(x)),pick].sign())[good]).all()
    assert (gain[valid]<=direct[valid]+1e-6).all()
    ratio=ratio.masked_fill(~valid[:,None],t.nan)
    return dict(full=join2(sign,log,residual,cond,valid.double(),remainder),
                leverage=join2(ratio, direct,gain,transverse).float())

def roots(w,b,x,j,bank,steps=64):
    U,G,D=rows(w,b,j)
    L=isolation(w,b,x,j)
    length=norm(D)
    lower=1e-6*norm(x)[:,None]/length
    found=[]
    for sign in [-1,1]:
        last=lower*sign
        prev,ok=ray(t,L,last)
        flag=t.zeros_like(ok)
        low=last.clone()
        high=last.clone()
        minimum=(prev/last).abs()
        unstable=~ok
        for i in range(1,steps+1):
            here=sign*lower*(L['outer']/lower).pow(i/steps)
            y,valid=ray(t,L,here)
            cross=(y*prev<0)&ok&valid&~flag
            low=t.where(cross,last,low)
            high=t.where(cross,here,high)
            flag|=cross
            minimum=t.minimum(minimum,(y/here).abs())
            unstable|=~valid
            prev,ok,last=y,valid,here
        h,m=t.where(flag)
        record=join2(flag.double(),unstable.double(),minimum)
        result=t.zeros((*flag.shape,5),device=dev,dtype=F)
        if len(m):
            origin=x[h]
            def calc(step,fp=False):
                a=origin+scale(D[m],step)
                u,g=U[m],G[m]
                if fp:a,u,g=a.float(),u.float(),g.float()
                return step+(dot(rms(a),u)*nn.silu(dot(rms(a),g))).double()-L["base"][h,m]
            a,c=low[h,m],high[h,m]
            ya,yc=calc(a),calc(c)
            cert=(ya*yc<0)&(t.minimum(ya.abs(),yc.abs())>1e-12*(1+L["base"][h,m].abs()))
            for _ in range(55):
                mid=(a+c)/2
                side=calc(mid)*ya>0
                a=t.where(side,mid,a)
                c=t.where(side,c,mid)
            step=(a+c)/2
            other=origin+scale(D[m],step)
            delta=norm(other-origin)
            fp64=calc(step).abs()*length[m]
            fp32=calc(step,True).abs()*length[m]
            cert&=(fp64<1e-7*delta)&(fp32<.01*delta)&(delta>1e-6*norm(origin))
            near=t.cdist(origin,bank).amin(1)
            held=t.cdist(other,bank).amin(1)
            y0,_=mlp(w,b,origin.float())
            y1,_=mlp(w,b,other.float())
            sep=norm((y1-y0).double())
            ref=rms(bank)@t.cat([U,G]).T
            sel=t.stack([m,m+len(j)],1)
            vals=join2(dot(rms(other),U[m]),dot(rms(other),G[m]))
            inside=((vals>=ref.amin(0)[sel])&(vals<=ref.amax(0)[sel])).all(1)
            local=inside&(radius(other)>=radius(bank).min())&(radius(other)<=radius(bank).max())&(delta<=near)
            result[h,m]=join2(cert.double(),(cert&local).double(),sep/delta,delta/near.clamp_min(1e-15),held/near.clamp_min(1e-15))
        found.append(t.cat([record,result],-1))
    return t.stack(found)

def rival(x,y,a,u,g,d,train):
    # Axis can be shared or one per writer. Predict omitted motion on new contexts.
    v=x@a.T
    ax=(a*d).sum(-1)
    slope=lin(y[~train]*ax,v[~train])
    cv=center(v[train])
    along=(cv.T@center(x[train]))/cv.square().sum(0)[:,None].clamp_min(1e-22)
    def response(dir):
        h=x[~train]
        rr=radius(h)[:,None]
        up=h@u.T/rr
        gate=h@g.T/rr
        sig=gate.sigmoid()
        return ax*((gate*sig*dot(u,dir)+up*sig*(1+gate*(1-sig))*dot(g,dir))/rr-
            up*gate*sig*(2+gate*(1-sig))*(h@dir.T)/(384*rr.square()))
    direct=response(a).mean(0)
    companion=response(along).mean(0)
    return join2(slope,direct,companion)

