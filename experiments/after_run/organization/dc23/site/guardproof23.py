"""Prospective follow-up on a non-vacuous top-set gate and a separate signed gate."""
import torch as t
from kernels23 import gates
from guard19 import calc,bound
from format19 import mask_data
import historical as h
from fixture23 import Numeric
D='cuda'
def check(x,g,mask):
    # Magnitude bounds need not be discarded when an enclosed interval straddles zero.
    e,m,_,_=calc(x,g,pair=False)
    radius=bound(m)
    oracle=-(x.double()*g.double()).sum(1)
    other=-(x.double()*g.double()).flip(1).sum(1)
    u=e[mask].double();a=u.abs();r=radius[mask]
    z=oracle[mask];w=other[mask]
    invalid=~(r.isfinite()&u.isfinite())
    for v in (x,g):
        bits=(v.view(t.int16)&32767)
        invalid|=(((bits!=0)&(bits<128))|(bits>=32640)).any(1)[mask]
    r[invalid]=t.inf
    lo=(a-r).clamp_min(0);hi=a+r
    ix=lo.topk(64).indices
    outside=hi.clone();outside[ix]=-1
    accepted=lo[ix].min()>outside.max()
    wrong=lambda truth:~t.isin(ix,truth.abs().topk(64).indices).all()
    hits=accepted&(wrong(z)|wrong(w))
    assert ((a-z.abs()).abs()<=r).all()
    return dict(accepted=int(accepted),wrong=int(hits),n=len(z),invalid=int(invalid.sum()),abstain=int(~accepted))
class Proof(Numeric):
    def after(self,off,b):
        for half,(x,a,g) in enumerate(self.x):
            keep=self.valid[self.layer]&self.mask.chunk(2)[half][:,None]
            self.out['trials'].append(check(a,g.contiguous(),keep))
        self.x.clear()
    def close(self):
        a=t.ones((48,2048,1536),device=D,dtype=t.bfloat16)
        g=t.ones_like(a)
        mask=t.ones((48,1536),device=D,dtype=t.bool)
        tests=[]
        for n in (64,65):
            a[0,:,:n]=4
            r=gates(a,g,mask)
            p=check(a,g,mask)
            tests.append(dict(top=r['top'],magnitude=p,sign=r['sign'],threshold=r['threshold'],median=r['median']))
        self.out['controls']=tests
