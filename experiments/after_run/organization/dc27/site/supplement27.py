from project27 import *
from engine27 import End,nn,physical,norm
def saved(a,v):
    n,d=surface(a,v)
    z=a[-1]*(v*v[-1]).sum(-1)[:,None]-a[0]*(v*v[0]).sum(-1)[:,None]
    s=n-((a[1:]+a[:-1])*z.diff(dim=0)).sum(0)
    e=n-d*(a[-1]+a[0])
    return s,e,.1*n+1e-10
def direct(a,v):
    ret=[];par=[]
    for r in a.split(12,dim=1):
        w=((r[1:]+r[:-1])[:,:,:,None]*v.diff(dim=0)[:,None]*.5).sum(0)
        u=(r.diff(dim=0)[:,:,:,None]*(v[:-1]+v[1:])[:,None]*.5).sum(0)
        par.append((u+w-r[-1,:,:,None]*v[-1]+r[0,:,:,None]*v[0]).abs().amax())
        ret.append((u.square()-w.square()).sum(-1))
    assert t.stack(par).max()<1e-9
    return t.cat(ret)
def one(a,v):
    r=v.norm(dim=-1);d=v.diff(dim=0).norm(dim=-1)
    s,e,b=saved(a,v)
    end=(v[0]*v[-1]).sum(-1)
    zx=a[-1]*end-a[0]*r[0].square()
    zy=a[-1]*r[-1].square()-a[0]*end
    y=a[-1]*zy-a[0]*zx
    def bound(r1,l):
        dots=(r[[0,2]].square()+r1.square()-l.square())/2
        mid=a[-1]*dots[1]-a[0]*dots[0]
        return y-(a[0]+a[1])*(mid-zx)-(a[1]+a[2])*(zy-mid)
    lit=direct(a,v)
    tight=bound(r[1],d)
    assert (tight-lit).abs().max()<1e-10
    p=r[1].float().double();q=d.float().double()
    z=bound(p,q)
    loss=1.3e-7*(p.square()+q.square())+1e-20
    err=(a[0]-a[2]).abs()*(a[0].abs()*loss[0]+a[2].abs()*loss[1])*.5+1e-10*(1+y.abs())
    cert=(z.abs()>b+err)|(z.abs()+err<b)
    assert ((s-lit).abs()<1e-10).all() and ((z-lit).abs()<=err).all()
    wrong=lab(z,b)!=lab(lit,b)
    assert not (wrong&cert).any()
    return t.stack([cert.sum(),wrong.sum(),(wrong&cert).sum(),(cert&(lab(z,b)*lab(e,b)<0)).sum(),
              (cert&(lab(z,b)!=0)).sum(),(cert&(lab(z,b)==0)).sum(),(lab(tight,b)*lab(e,b)<0).sum()])
def shift(v,j,r):
    # On the intersection sphere centered at the origin and the two neighbors,
    # use the orthogonal reflection and the two far-end support points.
    x=v[j];u=v[j-1];w=v[j+1];dest=v[3 if j==1 else 0]
    e=nn.normalize(u,dim=-1)
    f=nn.normalize(w-(w*e).sum(-1,True)*e,dim=-1)
    proj=lambda z:(z*e).sum(-1,True)*e+(z*f).sum(-1,True)*f
    c=proj(x)
    z=v.clone()
    z[j]=2*c-x if r==0 else c+r*(x-c).norm(dim=-1,keepdim=True)*nn.normalize(dest-proj(dest),dim=-1)
    return z
def two(a,v,u):
    scores=[];versions=[v];gap=[];cases=[]
    for i in (1,2):
        for p in (-1,0,1):
            z=shift(v,i,p)
            versions.append(z)
            for r in (-1,0,1):versions.append(shift(z,3-i,r))
    for z in versions:
        assert t.equal(z[[0,3]],v[[0,3]])
        gap.extend([(z.norm(dim=-1)-v.norm(dim=-1)).abs().max(),
                     (z.diff(dim=0).norm(dim=-1)-v.diff(dim=0).norm(dim=-1)).abs().max()])
        val,_,q=saved(a,z)
        scores.append(val)
    assert max(gap)<1e-8
    lo,ix=t.stack(scores).min(0);hi,jx=t.stack(scores).max(0)
    cross=(lo< -q-1e-10)&(hi>q+1e-10)
    # Second, literal check over all opportunities for both extremizers.
    for p,g in [(ix,lo),(jx,hi)]:
        bank=t.stack(versions).permute(0,2,1,3)
        gap2=[]
        for h0 in range(0,a.size(1),8):
            sub=slice(h0,h0+8)
            z=bank[p[sub],ar(1536)]
            x=a[:,sub].permute(1,2,0)[...,None]
            S=(x.diff(dim=2)*(z[:,:,1:]+z[:,:,:-1])).sum(2)/2
            W=((x[:,:,1:]+x[:,:,:-1])*z.diff(dim=2)).sum(2)/2
            lit=((S-W)*(S+W)).sum(-1)
            gap2.append((lit-g[sub]).abs().max())
        assert max(gap2)<1e-10
        gap.extend(gap2)
    for i in (0,64,128,192):
        where=cross[i:i+64].nonzero()
        if not len(where):continue
        h0,j=where[0];h0=h0+i
        cases.append(dict(site=h0,layer=j//96,unit=u.flatten()[j],a=a[:,h0,j],guard=q[h0,j],
             lo=lo[h0,j],hi=hi[h0,j],versions=[ix[h0,j],jx[h0,j]],radii=v[:,j].norm(dim=-1),
             steps=v[:,j].diff(dim=0).norm(dim=-1),observed=scores[0][h0,j]))
    return dict(opposites=cross.view(4,-1).sum(1),examples=cases,err=t.stack(gap).amax())
def chord80(a,v,u):
    s,e,q=saved(a,v)
    y=direct(a,v)
    ref=direct(a[[0,-1]],v[[0,-1]])
    assert (y-s).abs().max()<1e-10 and (ref-e).abs().max()<1e-10
    flip=lab(s,q)*lab(e,q)<0
    r=[]
    for i in (0,64,128,192):
        ids=flip[i:i+64].nonzero()
        if not len(ids):continue
        m,j=ids[0];m+=i
        r.append(dict(site=m,layer=j//96,unit=u.flatten()[j],coarse=ref[m,j],ordered=y[m,j],guard=q[m,j]))
    return dict(opposites=flip.reshape(4,-1).sum(1),examples=r,n=flip.numel())
def geometry(a,v,u):
    z=t.cat([a,.5*(a[:,:64]+a[:,64:]),a[:,:64]-a[:,64:]],1)
    return dict(one=one(z[:3],v[:3]),two=two(z[:4],v[:4],u),four=chord80(z,v,u))
def readers(w,k):
    # Fresh key and reply pairs. The input is the same for all three readout matrices.
    tok=t.rand(64,48000,generator=gen(271945+k),device=D).topk(32,1).indices+32
    x=tok.repeat_interleave(2,0);x[:,0]=50279
    x[::2,-8:]=tok[:,4:12];x[1::2,-8:]=tok[:,14:22]
    y=tok[:,[12,22]].repeat_interleave(2,0)
    c=End(w[1],x)
    v=norm(c.end.double(),w[1]['ln_f.weight'].double())
    assert all('bias' not in s for m in w for s in m)
    a,r,b=[v@m['ff_out.weight'].double().T for m in w]
    m=(.001+1e-8)
    assert a.shape==(128,50304)
    def solve(target):
        p=a.gather(1,y);q=b.gather(1,y);z=target.gather(1,y)
        d=q-p
        assert (d!=0).all()
        lo=((z-p)/d-m/d.abs()).amax(1).clamp_min(0)
        hi=((z-p)/d+m/d.abs()).amin(1).clamp_max(1)
        return lo,hi
    bat=solve(a+.612*(b-a))
    assert (bat[0]<=.612).all() and (bat[1]>=.612).all()
    lo,hi=solve(r)
    ok=lo<=hi
    # Independently evaluate feasibility via the min-max of two lines in one variable.
    z=[]
    for m0 in w:
        z.append((v[:,None]*m0['ff_out.weight'][y].double()).sum(-1))
    b0=z[0]-z[1];d=z[2]-z[0]
    den=t.stack([d[:,0],d[:,1],d.sum(-1),d[:,0]-d[:,1]],1)
    top=t.stack([b0[:,0],b0[:,1],b0.sum(-1),b0[:,0]-b0[:,1]],1)
    grid=t.cat([(-top/den).clamp(0,1),ar(2).double().expand(128,2)],1)
    best=(grid[:,:,None]*d[:,None]+b0[:,None]).abs().amax(2).amin(1)
    assert t.equal(ok,best<=m)
    # A convex function lies below the chord. A supporting tangent bounds it from below.
    z0=r.logsumexp(-1)
    vel=b-a
    p=a+lo[:,None]*vel
    q=a+hi[:,None]*vel
    mid=.5*(p+q)
    slope=(mid.softmax(-1)*vel).sum(-1)
    bot=mid.logsumexp(-1)-slope.abs()*(hi-lo)/2
    top=t.maximum(p.logsumexp(-1),q.logsumexp(-1))
    impossible=ok&((z0<bot-m)|(z0>top+m))
    # A second enclosure uses only extrema of the full per-row derivative.
    loose=mid.logsumexp(-1)
    envelope=vel.abs().amax(1)*(hi-lo)/2
    second=ok&((loose-z0).abs()>envelope+m)
    assert (second<=impossible).all()
    out=[]
    for face in [ar(128)<64,ar(128)>=64]:
        valid=ok&face
        pairs=(lo[:,None]>hi[None,:]+1e-8)&valid[:,None]&valid[None,:]&(ar(128)[:,None]//2!=ar(128)[None,:]//2)
        ix=pairs.nonzero()
        proof=None
        if len(ix):
            i,j=ix[0]
            d1=d[ix[0]].flatten();d2=b0[ix[0]].flatten()
            ml=(m-d2)/d1;mh=(-m-d2)/d1
            clear=t.minimum(ml,mh).amax()-t.maximum(ml,mh).amin()
            assert clear>1e-8
            proof=dict(i=i,j=j,bounds=t.stack((lo[ix[0]],hi[ix[0]])),clear=clear)
        out.append(dict(n=t.stack([valid.sum(),pairs.sum(),(impossible&face).sum(),(second&face).sum(),
                  ((best>m)&face).sum()]),proof=proof,positive=64))
    return out
def run(item):
    u=frame()
    result={}
    for k in item['windows']:
        steps=list(range(k,k+81,20))
        w=[physical(j) for j in steps]
        a=t.stack([rows(j,u) for j in steps]).double()
        v=t.stack([writers(m,u) for m in w])
        g=geometry(a,v,u)
        res=[readers(w[j:j+3],k+20*j) for j in (0,2)]
        result[k]=dict(geometry=g,reader=res)
        print('SAVED',k,flush=True)
        tick()
    return dict(tests=result)
