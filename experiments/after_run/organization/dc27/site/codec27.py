"""Two independently framed encodings. One row per admitted address."""
from project27 import *
def octets(x):
    return x.contiguous().view(t.uint8).reshape(1536,-1)
def openrow(data,width):
    if data is None or data.dtype!=t.uint8 or data.shape!=(1536,width) or not data.is_cuda:
        raise ValueError("missing projection or incomplete window")
    def cast(x,d):
        return x.clone(memory_format=t.contiguous_format).view(d)
    if width==46:
        co=cast(data[:,:38],t.int8).double().view(-1,19,2).permute(1,2,0)
        scale=cast(data[:,38:],t.float32).double().T/127
        assert (scale>0).all() and scale.isfinite().all() and (co.abs()<=127).all()
        a,b=(co*scale).unbind(1)
        return t.stack((a-b,a+b),1),scale
    if width!=152:raise ValueError("reader not encoded")
    w=cast(data,t.float32).view(-1,19,2).permute(1,2,0).double()
    assert w.isfinite().all()
    return w,None
def chord(g):
    return g[:1]+ar(21).double()[:,None,None]*(g[-1:]-g[:1])/20
def encode(g):
    assert g.shape==(21,2,1536) and g.isfinite().all()
    d=g[1:-1]-chord(g)[1:-1]
    m=t.stack((d.mean(1),(d[:,1]-d[:,0])/2),1)
    s=m.abs().amax(0).float()
    sc=t.nextafter(s,t.full_like(s,t.inf)).clamp_min(1e-40)
    codes=(m/(sc.double()/127)).round().to(t.int8)
    word=t.cat((octets(codes.permute(2,0,1)),octets(sc.T)),1)
    fp=octets(g[1:-1].permute(2,0,1).float())
    alt=octets(g[ar(19)+1,ar(19)%2].T)
    assert alt.shape==fp.shape==(1536,152)
    alt=alt.contiguous().view(F).T
    p=chord(g)
    p[ar(19)+1,ar(19)%2]=alt
    p[ar(19)+1,1-ar(19)%2]=.5*(p[ar(19),1-ar(19)%2]+p[ar(19)+2,1-ar(19)%2])
    mid=t.cat((t.lerp(g[0],g[10],ar(10).double()[:,None,None]/10),
        t.lerp(g[10],g[-1],ar(11).double()[:,None,None]/10)))
    return word,fp,p,mid
def unpack(data,ends):
    w=data.size(1)
    r,step=openrow(data,w)
    if w==46:r=r+chord(ends)[1:-1]
    return t.cat([ends[:1],r,ends[-1:]]),step
def score(a,g,n):
    z=a[-1]*g[:,1,None]-a[0]*g[:,0,None]
    return n-((a[1:]+a[:-1])*z.diff(dim=0)).sum(0)
def interval(a,code,ends,n):
    p,s=unpack(code,ends)
    diff=(a[2:]-a[:-2]).abs()
    guard=1e-10*(1+n.abs()+a.abs().amax(0).square()*ends.abs().amax((0,1)))
    if s is None:
        e=p[1:-1].abs()*6.e-8+1e-44
        err=(diff*(a[0].abs()*e[:,0,None]+a[-1].abs()*e[:,1,None])).sum(0)
    else:
        dist=(a[-1]-a[0]).abs()*s[0]+(a[-1]+a[0]).abs()*s[1]
        err=diff.sum(0)*.50000001*dist
    return score(a,p,n),err+guard
def safe(s,r,b):
    return ((s.abs()-r>b)|(s.abs()+r<b))
def exceptions(mask,y):
    ix=mask.flatten().nonzero().flatten()
    val=y.flatten()[ix]
    def raw(z):return z.reshape(-1,1).contiguous().view(t.uint8)
    eps=t.nextafter((val.abs()*1e-12+1e-14).float(),t.full_like(val.float(),t.inf))
    return t.cat([raw(ix.int()),raw(val),raw(eps)],1)
def repair(s,r,records):
    z=s.clone();e=r.clone()
    if records.numel():
        def part(i,j,dt):
            return records[:,i:j].clone(memory_format=t.contiguous_format).view(dt).flatten()
        k=part(0,4,t.int32).long()
        assert (k.diff()>0).all() and (k>=0).all() and (k<z.numel()).all()
        z.view(-1)[k]=part(4,12,F)
        e.view(-1)[k]=part(12,16,t.float32).double()
    return z,e
def guards():
    x=t.zeros((1536,152),dtype=t.uint8,device=D)
    for data,w in [(x[:,:151],152),(x[:-1],152),(None,152),(x,46),(x[:,:12],12)]:
        try:openrow(data,w)
        except ValueError:continue
        raise AssertionError('improper decode')
    return 5
