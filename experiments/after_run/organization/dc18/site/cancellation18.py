"""Exact synthetic signed-effect counterexample. No model or trainer access."""
import torch as t
from micro18 import _products

def run():
    g=t.Generator(device='cuda').manual_seed(18603)
    rows,d=48*2048,1536
    it=t.arange(48*1536,device='cuda')
    x=(2*t.randint(2,(48,2048,d),device='cuda',generator=g,dtype=t.int8)-1).bfloat16()
    y=t.ones_like(x)
    a=t.randint(2048,(len(it),),generator=g,device='cuda')
    b=(a+t.randint(1,2048,(len(it),),generator=g,device='cuda'))%2048
    B,C=128,64
    tab=t.empty((rows//B,d),device='cuda')
    tmp=t.empty_like(tab)
    out={}
    for bits in (8,16,20,24,26,30):
        x[it//d,a,it%d]=2.**bits
        x[it//d,b,it%d]=-2.**bits
        # The exact sum is an integer that a double can represent exactly here.
        truth=-(x.double()*y.double()).sum(1)
        ref=-(x.float()*y.float()).sum(1)
        _products[(rows//B,d//C)](x,y,tab,tmp,rows,C,B,num_warps=4)
        candidate=tab.view(48,-1,d).sum(1)
        def test(v):
            return dict(diff=int((v!=truth).sum()),wrong_strict=int((v*truth<0).sum()),
                 silent=int(((truth!=0)&(v==0)).sum()),false_nonzero=int(((truth==0)&(v!=0)).sum()),
                 absolute=float((v-truth).abs().max()))
        wrong=(candidate*truth<0).flatten().nonzero().flatten()
        witness=None
        if len(wrong):
            j=wrong[0]
            witness=[int(q) for q in (j,a[j],b[j],truth.flatten()[j],ref.flatten()[j],candidate.flatten()[j])]
        out[str(bits)]=dict(standard=test(ref),tiled=test(candidate),opposed=int((ref*candidate<0).sum()),
              total=truth.numel(),exact_zero=int((truth==0).sum()),witness=witness)
    return out
