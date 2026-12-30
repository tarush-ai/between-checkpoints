from engine29 import *
import zlib,base64
ages=[960,5040,11280,16800,22800,29052]
def receipt(k):
    r=h.doc("receipt"+k)
    if isinstance(r.get("summary"),str):
        b=zlib.decompress(base64.b64decode(r['summary']));assert h.sha(b)==r['sha']
        return json.loads(b)
    return r
def menus(split,task=0,n=None,seed=28010):
    assert split in range(5)
    challenge=split in (2,4)
    p=256 if split in (1,2) else 128
    u=t.rand((p,48000),device=D,generator=gen(seed+split+task*10)).topk(48,1).indices+32
    a,b,m=(10,21,8) if not challenge else (9,20,7)
    if task:
        m=3
        u[:,b-1]=u[:,a-1]
    v=u[:,:32].clone();v[:,0]=50279
    s=v[:,None].expand(-1,2,-1).clone()
    s[:,0,-m:]=u[:,a-m:a];s[:,1,-m:]=u[:,b-m:b]
    pair=u[:,[a,b]]
    assert t.equal(s[:,0,:-m],s[:,1,:-m]) and (pair[:,0]!=pair[:,1]).all()
    idx=t.stack((pair,pair.flip(1)),1)
    return s[:n].flatten(0,1),idx[:n].flatten(0,1),[a,b]
def natural():
    x=prior('bank')['corpus'].long()&65535
    assert x.shape==(4096,32) and x.max()<50280
    return x[:640]
def allowed(l):
    m=visible()
    j=m[l].nonzero().flatten()
    assert t.equal(j,ar(1536)[m[l]]) and len(j)==1470+(l==8)
    assert not t.isin(j,(~m[l]).nonzero().flatten()).any()
    return j
def valid(l,u):
    assert t.isin(u,allowed(l)).all() and (ar(16)[l]*1536+u).div(1536,rounding_mode='floor').eq(l).all()
def after(e,l):return e.before[l+1] if l<15 else e.end
def dist(w,z):
    return nn.linear(z,w['ff_out.weight']).double().log_softmax(-1)
def scores(w,z,y):
    # physical log probability, margin, total variation from arm zero, log pair mass.
    if z.ndim==2:z=z[None]
    out=[]
    for j in ar(len(y)).split(64):
        lp=dist(w,z[:,j])
        g=lp.gather(-1,y[j].expand(len(z),-1,-1))
        tv=(lp.exp()-lp[:1].exp()).abs().sum(-1)/2
        out.append(t.stack([g[...,0],g[...,0]-g[...,1],tv,g.logsumexp(-1)],-1))
    return t.cat(out,1)
def accuracy(sc):return (sc[:,1]>0).reshape(-1,2).double().mean(0)
def bracket(x):
    # Family is the row. The second band clusters contiguous families in eights.
    n=len(x)
    mu=x.mean(0)
    a=x.std(0)/n**.5
    b=x.reshape(n//8,8,*x.shape[1:]).mean(1).std(0)/(n//8)**.5
    r=6*t.maximum(a,b)
    return t.stack((mu,mu-r,mu+r,a,b),-1)
def write(e,l,u):
    return e.prod[l][:,u]@params(e.w,l)[0][:,u].T
def full(w,l,x):
    o,p,g=params(w,l)
    up,a=nn.linear(norm(x,g),p).chunk(2,-1)
    return x+nn.linear(up*nn.silu(a),o)
def basic():
    # Shifted one-hot sentinels and a second coordinate decoder.
    j=ar(16*1536).view(16,1536)
    mask=visible()
    assert mask.shape==j.shape
    masked=j.masked_fill(~mask,-1)
    for l in range(16):
        u=allowed(l)
        assert t.equal(masked[l,u],1536*l+u)
        assert (masked[l,~mask[l]]==-1).all()
    assert (masked[~mask]==-1).all() and not t.equal(mask,mask.roll(1,1))
    return dict(allowed=mask.sum(),blocked=(~mask).sum(),wrong_axis='rejected')
