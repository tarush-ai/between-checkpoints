"""Direct finite allocations, projected identity, permutations, guarded records."""
from codec27 import *
def count(*a):
    q=t.stack(a,-1).reshape(3,64,16,96,len(a))
    return t.stack([q[:,:,:,:64].sum((1,2,3)),q[:,:,:,64:].sum((1,2,3))],1)
def hist(x,y):
    return count(*[(x==i)&(y==j) for i in (-1,0,1) for j in (-1,0,1)])
def literal(a,v):
    # Literal vector sums. Batch sites independently of projected reduction.
    out=[];net=[];parity=[]
    for x in a.split(12,dim=1):
        n=x[-1,:,:,None]*v[-1]-x[0,:,:,None]*v[0]
        s=t.zeros_like(n);w=t.zeros_like(n)
        for j in range(20):
            s.addcmul_((x[j+1]-x[j])[:,:,None],v[j]+v[j+1],value=.5)
            w.addcmul_((x[j+1]+x[j])[:,:,None],v[j+1]-v[j],value=.5)
        parity.append((s+w-n).abs().amax())
        out.append((s.square()-w.square()).sum(-1));net.append(n.square().sum(-1))
    return t.cat(out),t.cat(net),t.stack(parity).amax()
def extreme(a,v,z,s,b,err,u):
    coeff=z[:-2]-z[2:]
    vals,iv=a[1:-1].sort(0)
    weight,iw=coeff.sort(0)
    c=s-(coeff*a[1:-1]).sum(0)
    lo=c+(weight*vals.flip(0)).sum(0)
    hi=c+(weight*vals).sum(0)
    assert (s<=hi+err).all() and (s>=lo-err).all()
    cross=(lo< -b-err)&(hi>b+err)
    swaps=(coeff[:-1]-coeff[1:])*(a[2:-1]-a[1:-2])
    one=(s>b+err)&(s+swaps.amin(0)< -b-err)
    one|=(s< -b-err)&(s+swaps.amax(0)>b+err)
    rev=c+(coeff*a[1:-1].flip(0)).sum(0)
    rot=c+(coeff*a[1:-1].roll(1,0)).sum(0)
    examples=[]
    for panel in range(3):
        for name,test in [('opposite',cross),('adjacent',one)]:
            match=test[panel*64:(panel+1)*64].nonzero()
            if not len(match):continue
            i,j=match[0];i=i+panel*64
            order=iv[:,i,j];at_idx=iw[:,i,j].argsort()
            ix=t.stack([order.flip(0)[at_idx],order[at_idx],ar(19)])
            if name=='adjacent':
                p=(-s[i,j].sign()*swaps[:,i,j]).argmax()
                ix=t.cat((ix,t.where(ar(19)==p,p+1,t.where(ar(19)==p+1,p,ar(19)))[None]))
            allidx=t.cat([ix[:,:1]*0,ix+1,ix[:,:1]*0+20],1)
            q=a[:,i,j][allidx.T]
            f=v[:,j]
            L=((q[1:]-q[:-1])[...,None]*(f[1:]+f[:-1])[:,None,:]/2).sum(0)
            R=((q[1:]+q[:-1])[...,None]*f.diff(dim=0)[:,None,:]/2).sum(0)
            direct=L.square().sum(1)-R.square().sum(1)
            assert (direct[:3]-t.stack([lo[i,j],hi[i,j],s[i,j]])).abs().amax()<=err[i,j]
            if name=='adjacent':assert (lab(direct[-1],b[i,j])*lab(s[i,j],b[i,j])<0)
            examples.append(dict(panel=panel,site=i%64,kind=name,layer=j//96,unit=u.flatten()[j],
                 score=direct,guard=b[i,j],radius=err[i,j],indices=allidx,values=a[:,i,j],projection=z[:,i,j]))
    return dict(count=count(cross,one,lab(s,b)*lab(rev,b)<0,lab(s,b)*lab(rot,b)<0),examples=examples)
def union(m):
    # Census, first address, first layer, addresses touched, layers touched
    x=m.reshape(3,64,16,96).any(1)
    return t.stack([x.any((1,2)),x[:,0,0],x[:,0].any(-1),x.sum((1,2)),x.any(-1).sum(1)],1)
def measure(a,v,f,u,k):
    t0=tick()
    s,n,res=literal(a,v)
    n2,d=surface(a,v)
    t1=tick()
    g=t.stack([(v*v[0]).sum(-1),(v*v[-1]).sum(-1)],1)
    z=a[-1]*g[:,1,None]-a[0]*g[:,0,None]
    dz=z[1:]-z[:-1]
    mean=(a[1:]+a[:-1])/2
    m=n2-2*mean.mean(0)*d
    cov=-2*((mean-mean.mean(0))*(dz-dz.mean(0))).sum(0)
    y=n2-2*(mean*dz).sum(0)
    err=1e-12*(1+n.abs()+a.abs().amax(0).square()*v.square().sum(-1).amax(0))
    delta=t.stack([(y-s).abs(),(m+cov-s).abs(),(n2-n).abs()])
    assert res<1e-9 and (delta<=err).all()
    b=.1*n+1e-10
    truth=lab(s,b);end=f['end'];avg=f['mean']
    assert t.equal(lab(m,b),avg)
    assert t.equal(lab(n-(a[0]+a[-1])*d,b),end)
    certain=safe(s,err,b)
    coarse=safe(n-(a[0]+a[-1])*d,err,b)
    stable=safe(m,err,b)
    opposite=(truth*end<0)
    hit=opposite&(avg*end<0)
    flip=(avg*truth<0)&stable&certain
    zero=(a[:-1]*a[1:]<0).any(0)
    still=(a==0).all(0)
    t2=tick()
    o=extreme(a,v,z,s,b,err,u)
    t3=tick()
    word,fp,alt,mid=encode(g)
    t4=tick()
    ex={};stats={};dig={}
    for tag,code in [('byte46',word),('S6',fp)]:
        e,r=interval(a,code,g[[0,-1]],n2)
        assert ((s-e).abs()<=r).all()
        cert=safe(e,r,b)
        record=exceptions(~cert,s)
        w,rad=repair(e,r,record)
        fixed=safe(w,rad,b)
        assert t.equal(lab(w,b)[fixed],truth[fixed])
        assert (cert<=fixed).all()
        ex[tag]=dict(data=code,exception=record)
        dig[tag]=dict(data=pin(code),exception=pin(record))
        stats[tag]={}
        for key,q in [('old',b),('new',.05*n+1e-10)]:
            actual=lab(s,q)
            ok=safe(e,r,q);done=safe(w,rad,q)
            rev=(actual*lab(n-(a[-1]+a[0])*d,q)<0)
            wrong=lab(e,q)!=actual
            assert not (wrong&ok).any() and not ((lab(w,q)!=actual)&done).any()
            stats[tag][key]=dict(n=count(~ok,wrong,wrong&ok,rev,rev&ok,~done,rev&done,wrong&~cert,done&(lab(w,q)!=actual)),
              replay=union(~ok),after=union(~done))
        f[tag]=lab(e,b)
        if tag=='byte46':f['guard']=lab(e,b)*cert
    t5=tick()
    f['alternating']=lab(score(a,alt,n),b);f['jointmid']=lab(score(a,mid,n),b)
    # Price an explicit reject rule. No future direction besides the endpoints is used.
    margin=m.abs()-b
    decide=(margin.abs()>.02*n+1e-10)
    confident=(margin.abs()>.1*n+1e-10)
    detail=[]
    for panel in range(3):
        found=flip[panel*64:(panel+1)*64].nonzero()
        if not len(found):continue
        i,j=found[0];i=i+panel*64
        detail.append(dict(panel=panel,site=i%64,layer=j//96,unit=u.flatten()[j],guard=b[i,j],
            endpoint=n[i,j]-(a[0,i,j]+a[-1,i,j])*d[i,j],mean=m[i,j],cov=cov[i,j],
            ordered=s[i,j],radius=err[i,j],mean_error=mean[:,i,j].mean()-(a[0,i,j]+a[-1,i,j])/2,
            displacement=d[i,j],projected_velocity=dz[:,i,j],values=a[:,i,j]))
    r=dict(n=count(t.ones_like(zero),zero,still,opposite,opposite&zero,flip,hit,(avg*end<0)&~opposite,
          (avg==0)&(truth!=0),(avg!=0)&(truth==0),~certain,~stable,~coarse,(s.sign()!=m.sign())&(truth==0),
          decide,decide&(avg!=truth),confident,confident&(avg!=truth),opposite&~(coarse&certain),
          (a==0).any(0),(avg*end<0)&(end==truth),opposite&(avg==0),opposite&(avg==end)),
          selective=union(~decide),strict=union(~confident),order=o,examples=detail,
          discrepancy=delta.amax((1,2)),residual=res,ratio=(delta/err).amax(),radius=err.amax(),
          elapsed=[t1-t0,t2-t1,t3-t2,t4-t3,t5-t4],code=stats,pin=dig,
          reversals={},confusion={},truth=pin(truth),alternative=pin(lab(s,.05*n+1e-10)))
    for name,x in f.items():
        pred=(x*end<0)
        r['reversals'][name]=count(pred,pred&opposite,pred&hit,pred&~opposite,pred&zero,pred&opposite&zero,
                   pred&(truth==0),pred&(truth==end),pred&~zero&opposite)
        r['confusion'][name]=hist(truth,x)
    return r,ex,truth,s,b
