"""Parallel BF16 product reductions with a versioned uncertainty stream."""
import torch as t
import triton
import triton.language as tl
D='cuda'
@triton.jit
def _tile(X,G,E,M,A, B:tl.constexpr,C:tl.constexpr,PAIR:tl.constexpr):
    tile=tl.program_id(0)
    col=tl.program_id(1)*C+tl.arange(0,C)
    ix=(tile*B+tl.arange(0,B)[:,None])*1536+col[None,:]
    dest=tile*1536+col
    x=tl.load(X+ix).to(tl.float32)
    g=tl.load(G+ix).to(tl.float32)
    v=x*g
    tl.store(E+dest,-tl.sum(v,0))
    tl.store(M+dest,tl.sum(tl.abs(v),0))
    if PAIR:tl.store(A+dest,tl.sum(x*x,0))

def calc(x,g,B=128,C=64,pair=True):
    n=98304//B
    e=t.empty((n,1536),device=D)
    m=t.empty_like(e);a=t.empty_like(e)
    kern=_tile[(n,1536//C)](x.contiguous(),g.contiguous(),e,m,a,B,C,pair,num_warps=4)
    return e.view(48,-1,1536).sum(1),m.view(48,-1,1536).sum(1),a.mean(0)/B if pair else None,getattr(kern,'n_regs',None)
def bound(m):
    # Overestimate 2052 serial FP32 roundings and the error in the absolute sum.
    return m.double()*.000124+8192*2.**-126
def decide(x,g,e,m,available):
    r=bound(m)
    uncertain=available&((e.abs().double()<=r)|(~e.isfinite())|(~r.isfinite()))
    # Classify BF16 before any FP32 flush. A subnormal times a large
    # number cannot be covered by the absolute FP32 output allowance.
    for src in (x,g):
        mag=src.view(t.int16)&32767
        suspect=((mag>0)&(mag<128))|(mag>=32640)
        uncertain|=available&suspect.any(1)
    ids=uncertain.flatten().nonzero().flatten()
    out=e.clone()
    exc=[]
    for ix in ids.split(512):
        if not len(ix):continue
        row=ix//1536;col=ix%1536
        v=x[row,:,col].double()*g[row,:,col].double()
        z=-v.sum(1)
        cert=(z.abs()>v.abs().sum(1)*2.30e-13)&z.isfinite()
        cert=cert&z.float().isfinite()&(z.float().sign()==z.sign())
        out.flatten()[ix]=z.float()
        exc.append(t.stack([ix.double(),z,cert.double()],1))
    return out,t.cat(exc) if exc else t.empty((0,3),device=D,dtype=t.float64),r
