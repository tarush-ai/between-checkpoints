"""FP64 attribution, two decoded views, exact exception payload. No model edits."""
import torch as t
from bench21 import tick
import historical as h,panel22
from format19 import mask_data
D='cuda'
def score(v,a):
    S=t.zeros_like(a[0,:,:,None]*v[0])
    W=t.zeros_like(S)
    for j in range(len(v)-1):
        S+=(a[j+1]-a[j])[:,:,None]*(v[j+1]+v[j])*.5
        W+=(a[j+1]+a[j])[:,:,None]*(v[j+1]-v[j])*.5
    delta=v[-1]*a[-1,:,:,None]-v[0]*a[0,:,:,None]
    assert (S+W-delta).abs().max()<1.e-9
    return (S.square()-W.square()).sum(-1),.1*delta.square().sum(-1)+1.e-10
def decode(data,a,left,right):
    # Parse byte planes directly. Weighted contribution of each writer increment.
    count=len(a)-2;cols=a.size(-1)
    scales=data[:8*cols].view(t.float32).double().view(2,cols)/127
    pair=data[8*cols:].view(t.int8).double().view(count,2,cols)*scales
    proj=t.stack([(left*left).sum(-1),(left*right).sum(-1),(right*right).sum(-1)])
    start=proj[:2];end=proj[1:]
    dot=lambda x:x[1]*a[-1]-x[0]*a[0]
    prev=dot(start)
    writer=t.zeros_like(prev)
    for j in range(1,count+2):
        if j==count+1:current=dot(end)
        else:
            m,d=pair[j-1].unbind()
            current=dot(start+(end-start)*(j/(count+1))+t.stack([m-d,m+d]))
        writer+=(a[j]+a[j-1])*(current-prev)
        prev=current
    return a[-1]*dot(end)-a[0]*dot(start)-writer
def test(V,A):
    v=V.double();a=A.double()
    truth,tau=score(v,a)
    u,w=v[0],v[-1]
    label=lambda q:q.sign()*(q.abs()>tau)
    before=tick()
    g=t.stack([(u*v).sum(-1),(w*v).sum(-1)],1)
    chord=g[0]+t.arange(len(v),device=D,dtype=t.float64)[:,None,None]*(g[-1]-g[0])/(len(v)-1)
    delta=g[1:-1]-chord[1:-1]
    xy=t.stack([delta.mean(1),(delta[:,1]-delta[:,0])*.5],1)
    scale=xy.abs().amax(0).float().clamp_min(1.e-35)
    scale=t.nextafter(scale,t.full_like(scale,t.inf))
    unit=scale.double()/127
    code=(xy/unit).round().clamp(-127,127).to(t.int8)
    packet=t.cat([p.contiguous().view(t.uint8).flatten() for p in [scale,code]])
    coeff=a[2:]-a[:-2]
    plus=(a[-1]+a[0]);minus=(a[-1]-a[0])
    radius=coeff.abs().sum(0)*(minus.abs()*unit[0]+plus.abs()*unit[1])*.5000001+1.e-10*(1+tau)
    est=decode(packet.clone(),a,u,w)
    estimate=label(est)
    cert=((est.abs()>tau+radius)|(est.abs()+radius<tau))&est.isfinite()
    exc=(~cert).flatten().nonzero().flatten()
    payload=t.stack([exc.double(),truth.flatten()[exc]],1).contiguous().view(t.uint8).flatten()
    original=payload.clone().view(t.float64).view(-1,2)
    repaired=est.clone()
    repaired.flatten()[original[:,0].long()]=original[:,1]
    sec=tick()-before
    assert (est-truth).abs().le(radius).all()
    return dict(n=truth.numel(),steps=len(v)-1,slots=len(v)-2,certified=int(cert.sum()),exceptions=len(exc),
         errors=int(((estimate!=label(truth))&cert).sum()),after=int((label(repaired)!=label(truth)).sum()),
         raw=int((estimate!=label(truth)).sum()),bytes=packet.numel(),exception_bytes=payload.numel(),
         payload=h.ref.td(packet),ring_B=V[1:-1].numel()*4,elapsed=sec)
class Ring:
    def __init__(self,s,c,out,st):
        self.s=s;self.out=out
        self.panel,n=panel22.material(s.tr)
        assert not n
        gen=t.Generator(device=D).manual_seed(23019)
        self.idx=[v.nonzero().flatten()[t.randperm(int(v.sum()),device=D,generator=gen)[:32]] for v in mask_data(h)]
        self.V=[];self.A=[];self.mean=None;self.rows=[]
        self.read()
    def before(self,*args):pass
    def read(self):
        self.V.append(t.cat([b.ff_out.weight.detach().T[j] for b,j in zip(self.s.tr.model.transformer.blocks,self.idx)]))
        z=self.panel.forward()[0]['N']
        a=t.cat([z[:,l,k] for l,k in enumerate(self.idx)],1)
        if self.A:self.mean+=(self.A[-1].double()+a)*.5
        else:self.mean=t.zeros_like(a,dtype=t.float64)
        self.A.append(a)
    def after(self,off,b):
        self.read()
        if len(self.A)==21 or off==self.out['item']['steps']-1:
            a=t.stack(self.A)
            assert t.allclose(self.mean,((a.double()[1:]+a[:-1])*.5).sum(0))
            self.rows.append(test(t.stack(self.V),a))
            self.A=self.A[-1:];self.V=self.V[-1:];self.mean.zero_()
    def close(self):
        # Exact decision boundary and its two immediate neighbors lose certification.
        u=t.tensor([.1,-.1],device=D,dtype=t.float64)
        v=t.cat([u,t.nextafter(u,u*2),t.nextafter(u,u*0)])
        assert not ((v.abs()>.1+1.e-10)|(v.abs()+1.e-10<.1)).any()
        self.out.update(ring=self.rows,tie_abstentions=v.numel())
