"""Optional Triton implementation for the isolated kernel comparison."""
import torch as t
import triton
import triton.language as tl

from .layout import require
from .observer import cuda


@triton.jit
def _sums(S, G, E, B, A, T:tl.constexpr, N:tl.constexpr, ROWS:tl.constexpr,
          NT:tl.constexpr, C:tl.constexpr):
    row = tl.program_id(0)
    first = tl.program_id(1)*NT
    cols = tl.program_id(2)*C + tl.arange(0,C)
    positions = first + tl.arange(0,NT)
    offset = (row*T + positions[:,None])*N + cols[None,:]
    keep = (positions[:,None]<T) & (cols[None,:]<N)
    s = tl.load(S+offset,mask=keep,other=0.).to(tl.float32)
    g = tl.load(G+offset,mask=keep,other=0.).to(tl.float32)
    z = s*g
    index = (tl.program_id(1)*ROWS + row)*N + cols
    tl.store(E+index, -tl.sum(z,axis=0),mask=cols<N)
    tl.store(B+index, tl.sum(g*g,axis=0),mask=cols<N)
    tl.store(A+index, tl.sum(tl.abs(z),axis=0),mask=cols<N)


def reduce(product,b):
    cuda(product,b)
    require(product.shape==b.shape and product.ndim==3 and product.dtype==b.dtype==t.bfloat16
            and product.is_contiguous() and b.is_contiguous(), "fused layout")
    r,length,n = product.shape
    tiles = triton.cdiv(length,128)
    partial = t.empty((3,tiles,r,n),device=b.device,dtype=t.float32)
    _sums[(r,tiles,triton.cdiv(n,64))](product,b,*partial.unbind(),length,n,r,128,64)
    return partial[0].sum(0),partial[1].sum((0,1)),partial[2].sum((0,1))


@triton.jit
def _gather(PAIR, S, USES, UP, GATE, PRODUCT, START, R:tl.constexpr, T:tl.constexpr,
            N:tl.constexpr, L:tl.constexpr, I, BLOCK:tl.constexpr):
    slot = tl.program_id(0)
    j = tl.program_id(1)*BLOCK + tl.arange(0,BLOCK)
    row = tl.load(USES+slot*10+1)-START
    col = tl.load(USES+slot*10+2)
    live = (row>=0) & (row<R) & (col>=0) & (col<T) & (j<N)
    site = row*T+col
    dest = (slot*L+I)*N+j
    # Read actual BF16 product rather than approximating the training SiLU.
    tl.store(UP+dest,tl.load(PAIR+site*2*N+j,mask=live,other=0.),mask=live)
    tl.store(GATE+dest,tl.load(PAIR+site*2*N+N+j,mask=live,other=0.),mask=live)
    tl.store(PRODUCT+dest,tl.load(S+site*N+j,mask=live,other=0.),mask=live)


def gather(pair,product,fields,first,layer):
    cuda(pair,product,fields["uses"])
    r,length,n = product.shape
    require(fields["uses"].dtype==t.long and fields["uses"].shape==(24,10)
            and 0<=layer<fields["product"].size(1)
            and all(fields[k].shape==(24,fields["product"].size(1),n)
                    and fields[k].device==product.device and fields[k].dtype==t.bfloat16
                    for k in ("up","gate","product")), "factor map")
    require(pair.dtype==product.dtype==t.bfloat16 and pair.shape==(r,length,2*n)
            and all(v.is_contiguous() for v in (pair,product,fields["uses"],fields["gate"],
                                                fields["up"],fields["product"])), "factor layout")
    _gather[(len(fields["uses"]),triton.cdiv(n,256))](
        pair,product,fields["uses"],fields["up"],fields["gate"],fields["product"],
        first,r,length,n,fields["product"].size(1),layer,256)

