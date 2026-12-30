"""Second implementation. No unsaved weights. Absolute contractions, explicit signed bytes."""
from project27 import *
def decode(word,g):
    def asx(x,d):
        return x.flatten().clone().view(d).view(1536,-1)
    if word.size(1)==152:
        return asx(word,t.float32).double().view(1536,19,2).permute(1,2,0)
    assert word.size(1)==46
    by=word[:,:38].double()
    signed=t.where(by>127,by-256,by)
    residual=signed*asx(word[:,38:],t.float32).double().repeat(1,19)/127
    a,b=residual[:,::2],residual[:,1::2]
    w=t.stack([a-b,a+b],1).permute(2,1,0)
    time=(ar(19)+1)[:,None,None]
    return w+((20-time)*g[0]+time*g[1])/20
def overrides(ex):
    n=len(ex)
    if n==0:return T([],I),T([]),T([])
    assert ex.shape==(n,16)
    ix=(ex[:,:4].long()*256**ar(4)).sum(1)
    val=ex[:,4:12].flatten().clone().view(F)
    err=ex[:,12:].flatten().clone().view(t.float32).double()
    assert (err>0).all() and val.isfinite().all() and (ix.diff()>0).all() and (ix<192*1536).all()
    return ix,val,err
def fixture():
    # Zero, identity, huge and tiny scale, and both sides of the guard.
    u=T([0.,1.,-1.,0.,1e-6,1000.])
    a=t.stack((u,u+1,u-1,u)).view(4,1,-1)
    k=ar(6).double()
    v=t.stack((k*0,k+1,-k*.3,k*.2))[:,:,None]
    p=a[-1]*v[-1,:,0]-a[0]*v[0,:,0]
    da=a.diff(dim=0);dv=v.diff(dim=0)[:,None,:,0]
    b=(a[:-1]+a[1:])/2
    r=(da*(v[1:]+v[:-1])[:,None,:,0]).sum(0)/2
    z=(b*dv).sum(0)
    s=(r-z)*(r+z)
    y=p*(p-2*b.mean(0)*(v[-1,:,0]-v[0,:,0])-2*((b-b.mean(0))*(dv-dv.mean(0))).sum(0))
    assert ((y-s).abs()<=1e-11*(1+s.abs())).all()
    q=T([0.,1.,1.,1.,-1.,-1.,-1.,0.,1000.])
    f=T([0.,0.,1.,-1.,0.,1.,-1.,0.,0.])*1e-12
    l=lab(q+f,T(1.))
    assert t.equal(l,T([0,0,1,0,0,0,-1,0,1],t.int8))
    # Reorder exactly the same interior values, hold both endpoints.
    ac=T([0.,-4.,4.,1.]);vel=T([1.,-2.,1.,1.])
    def test(x):
        a=(x.diff()*(vel[1:]+vel[:-1])).sum()/2
        b=(vel.diff()*(x[1:]+x[:-1])).sum()/2
        return a*a-b*b
    # Use a controlled opposing pair on a writer path with a late turn.
    vel=T([1.,1.,1.,2.])
    one=test(ac);other=test(ac[[0,2,1,3]])
    assert one*other<0
    return dict(finite=s,num=(y-s).abs().amax(),guard=l,reorder=[one,other])
def audit(k,res,u):
    cost=[]
    t0=tick()
    packets=prior('w'+str(k))
    allbytes={}
    for basis,codes in packets.items():
        if basis=='centered':
            assert pin(codes)==res['centered']['checksum'] and codes.numel()==res['centered']['bytes']
            continue
        for tag,doc in codes.items():
            p=res['scores'][basis]['pin'][tag]
            assert pin(doc['data'])==p['data'] and pin(doc['exception'])==p['exception']
            ix,_,_=overrides(doc['exception'])
            allbytes[basis+tag]=[doc['data'].numel(),len(ix),len(ix)*16]
    t1=tick()
    v=t.stack([writers(weights(j),u) for j in (k,k+20)])
    a=t.stack([rows(j,u) for j in range(k,k+21)]).double()
    assert pin(a)==res['blind']['a'] and pin(v)==res['blind']['v']
    t2=tick()
    g=t.stack([t.stack([(z*x).sum(-1) for x in v]) for z in v])
    e,f=a[0],a[-1]
    z0=f*g[0,1]-e*g[0,0];zt=f*g[1,1]-e*g[1,0]
    m=f*zt-e*z0
    band=.1*m+1e-10
    # Endpoint factors are (f-e)(v+u)/2 and (f+e)(v-u)/2.
    coarse=lab((f.square()+e.square())*g[1,0]-f*e*(g[0,0]+g[1,1]),band)
    factor=((f-e).square()*(v[0]+v[1]).square().sum(-1)
           -(f+e).square()*(v[0]-v[1]).square().sum(-1))/4
    assert t.equal(coarse,lab(factor,band))
    assert t.equal(coarse,lab(m-(e+f)*(zt-z0),band))
    mean=(e+f+2*a[1:-1].sum(0))/40
    flat=lab(m-2*mean*(zt-z0),band)
    c=a[2:]-a[:-2]
    linear=(a[1]-a[0])*z0+(a[-1]-a[-2])*zt-m
    labels={};diagnostic={}
    x=res['scores']['raw']
    for tag,doc in packets['raw'].items():
        start=tick()
        w=decode(doc['data'],g)
        y=linear+(c*(f*w[:,1,None]-e*w[:,0,None])).sum(0)
        index,values,err=overrides(doc['exception'])
        keep=index<y.numel()
        bad=index[keep]
        changed=y.clone()
        changed.flatten()[bad]=values[keep]
        point=lab(y,band);truth=lab(changed,band)
        labels[tag]=truth
        cc=lab(changed,.05*m+1e-10)
        timing=tick()-start
        def groups(x):
            return x.view(2,64,16,96).permute(0,3,1,2)
        def summarize(mask):
            r=groups(mask)
            return t.stack((r[:,:64].sum((1,2,3)),r[:,64:].sum((1,2,3))),1)
        matrix=lambda z:t.stack([summarize((truth==i)&(z==j)) for i in [-1,0,1] for j in [-1,0,1]],2)
        count=t.stack([summarize(m0) for m0 in [point!=truth,coarse*truth<0,coarse*flat<0,
               (coarse*truth<0)&(coarse*flat<0),flat*truth<0,cc!=truth]],2)
        diff={}
        for key,q in [('mean',flat),('end',coarse),(tag,point)]:
            delta=matrix(q)-T(x['confusion'][key][:2],I)
            diff[key]=delta.abs().sum()
        diagnostic[tag]=dict(count=count,exceptions=len(bad),tables=diff,time=timing)
        assert len(bad)==int(T(x['code'][tag]['old']['n'][:2],I)[:,:,0].sum())
    return dict(k=k,bytes=allbytes,methods=diagnostic,raw_disagree=(labels['S6']!=labels['byte46']).sum(),
                time=[t1-t0,t2-t1,tick()-t2],cells=m.numel())
def tilted():
    from codec27 import encode,interval,safe
    # A positive diagonal gauge leaves each write unchanged. Refuse missing directions and partial closure.
    h0=t.randn(21,1536,16,device=D,generator=gen(278713),dtype=F)
    h0[:,0]=0
    a=t.randn(21,4,1536,device=D,generator=gen(278714),dtype=F)
    a[:,1]=0
    scale=t.exp((ar(21).double()[:,None]-10)*.15)
    q=a*scale[:,None]
    v=h0/scale[:,:,None]
    r=v.norm(dim=2).clamp_min(1e-20)
    back=(v[:,None]*q[...,None]-h0[:,None]*a[...,None]).abs().max()
    assert back<1e-10
    report=[]
    for x,w in [(a,h0),(q,v),(q*r[:,None],v/r[:,:,None])]:
        S=(x.diff(dim=0)[...,None]*(w[:-1]+w[1:])[:,None]).sum(0)/2
        W=((x[1:]+x[:-1])[...,None]*w.diff(dim=0)[:,None]).sum(0)/2
        literal=(S*S-W*W).sum(-1)
        n=((S+W)**2).sum(-1)
        guard=.1*n+1e-10
        g=t.stack([(w*w[0]).sum(-1),(w*w[-1]).sum(-1)],1)
        for broken in (g[:-1],g[:,:1],g[:0]):
            try:encode(broken)
            except AssertionError:continue
            raise AssertionError('premature closure')
        result=[]
        for word in encode(g)[:2]:
            z,e=interval(x,word,g[[0,-1]],n)
            ok=safe(z,e,guard)
            assert ((z-literal).abs()<=e).all()
            wrong=lab(z,guard)!=lab(literal,guard)
            assert not (ok&wrong).any()
            result.append([ok.sum(),wrong.sum(),(ok&wrong).sum()])
        report.append(result)
    return dict(parity=back,checks=report,entries=literal.numel())
def run(item):
    u=frame();test=fixture()
    test['tilt']=tilted()
    # Negative controls for the length and log-partition falsifiers.
    v=t.randn(4,32,384,dtype=F,device=D,generator=gen(27130))
    lengths=v.diff(dim=0).norm(dim=-1)
    bad=lengths.clone();bad[1]+=.01
    actual=(v[1:].square().sum(-1)+v[:-1].square().sum(-1)-2*(v[1:]*v[:-1]).sum(-1)).sqrt()
    assert (actual-lengths).abs().amax()<1e-8 and ((actual-bad).abs()>1e-8).sum()==32
    logits=t.randn(32,50304,dtype=F,device=D,generator=gen(27131))
    alt=logits.clone();alt[:,2:]+=.1
    assert t.equal(logits[:,:2],alt[:,:2])
    exposed=(alt.logsumexp(1)-logits.logsumexp(1))>.001
    assert exposed.all()
    test['falsifiers']=dict(damaged_chord=((actual-bad).abs()>1e-8).sum(),partition=exposed.sum())
    out=[]
    for k in item['windows']:
        out.append(audit(k,receipt('w'+str(k))['science'],u))
        print('READ',k,flush=True)
    return dict(rows=out,fixture=test)
