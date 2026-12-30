"""CUDA-only, ephemeral trials. No writer or training state mutation."""
import torch as t, triton as tr, triton.language as tl
from metrics18 import T,summary
from bench21 import tick
import guard19
D='cuda'
@tr.jit
def reduce23(X,G,I,OUT,S,Q,P,H,A,Y,DG,B:tl.constexpr,C:tl.constexpr,FUSE:tl.constexpr):
    r=tl.program_id(0)*B+tl.arange(0,B)
    c=tl.program_id(1)*C+tl.arange(0,C)
    index=r[:,None]*1536+c[None,:]
    if FUSE:
        pos=r[:,None]*3072+c[None,:]
        up=tl.load(X+pos).to(tl.float32)
        gate=tl.load(X+pos+1536).to(tl.float32)
        dy=tl.load(G+index).to(tl.float32)
        d=1.+tl.exp(-gate)
        sig=1./d
        sw=(gate/d).to(tl.bfloat16).to(tl.float32)
        x=(sw*up).to(tl.bfloat16).to(tl.float32)
        tl.store(Y+index,x)
        tl.store(DG+pos,dy*sw)
        tl.store(DG+pos+1536,(dy*up).to(tl.bfloat16).to(tl.float32)*(sig*(1.+gate*(1.-sig))))
    else:
        x=tl.load(X+index).to(tl.float32)
    dest=tl.program_id(0)*1536+c
    hi=tl.max(tl.abs(x),0)
    first=tl.min(tl.where(tl.abs(x)==hi[None,:],r[:,None],98304),0)
    neg=tl.max(tl.where(r[:,None]==first[None,:],x.to(tl.int32,bitcast=True)>>31, -2),0)
    tl.store(S+dest,tl.sum(x,0))
    tl.store(Q+dest,tl.sum(x*x,0))
    tl.store(P+dest,tl.sum((x>0).to(tl.int32),0))
    tl.store(H+dest,hi)
    tl.store(A+dest,first|((neg&1)<<17))
    sample=tl.load(I+r//2048)
    tl.store(OUT+(r[:,None]//2048)*1536+c[None,:],x,(r%2048==sample)[:,None])

def tile(x,g,i,fuse=False,B=128,C=32):
    assert x.is_contiguous() and g.is_contiguous()
    shape=(98304//B,1536)
    y=t.empty_like(g) if fuse else g
    dx=t.empty_like(x) if fuse else x
    f=t.full((48,1536),t.nan,device=D)
    s,q,p,h=[t.empty(shape,device=D) for _ in range(4)]
    a=t.empty(shape,device=D,dtype=t.int32)
    k=reduce23[(shape[0],1536//C)](x,g,i,f,s,q,p,h,a,y,dx,B,C,fuse,num_warps=4,enable_fp_fusion=False)
    idx=h.argmax(0)
    stats=[f,s.mean(0)/B,q.mean(0)/B,p.sum(0)/98304,h.amax(0),a.gather(0,idx[None])[0]]
    return stats,y,dx,dict(registers=getattr(k,'n_regs',None),spills=getattr(k,'n_spills',None),shared=getattr(k,'shared',None))
def eager(x,i):
    m=x.float().reshape(-1,1536)
    a=m.abs();idx=a.argmax(0)
    sign=m.gather(0,idx[None])[0].signbit()
    f=x[t.arange(48,device=D),i.clamp_min(0).long()].float().masked_fill((i<0)[:,None],t.nan)
    return [f,m.mean(0),m.square().mean(0),(m>0).float().mean(0),a.amax(0),(idx|(sign.long()<<17)).int()]
def mismatch(a,b,valid):
    assert a.shape==b.shape and a.dtype==b.dtype
    typ=t.int16 if a.element_size()==2 else t.int32
    d=(a.contiguous().view(typ)!=b.contiguous().view(typ))
    return int((d&valid).sum())
def ms(fn,n=5):
    fn();tick()
    r=[]
    for _ in range(n):
        a=t.cuda.Event(enable_timing=True);z=t.cuda.Event(enable_timing=True)
        a.record();v=fn();z.record();z.synchronize()
        r.append(a.elapsed_time(z));del v
    return r

def gates(x,g,valid,stress=False):
    e,m,_,regs=guard19.calc(x,g,pair=False)
    use=valid.expand_as(e)
    oracle=-(x.double()*g.double()).sum(1)
    independent=-(x.double()*g.double()).flip(1).sum(1)
    legacy=-(x.float()*g.float()).sum(1)
    y,exc,rad=guard19.decide(x,g,e,m,use)
    u=e.double()[use];r=rad[use];z=oracle[use];rev=independent[use]
    valid64=z.isfinite()&(z==rev)
    risky=t.zeros_like(e,dtype=t.bool)
    if len(exc):risky.flatten()[exc[:,0].long()]=True
    safe=(~risky[use])&u.isfinite()&r.isfinite()
    # Uncertain signs are never promoted to ranks. Unbounded intervals remain in the population.
    r=t.where(safe,r,t.inf)
    mid=t.nan_to_num(u).abs()
    lo=(mid-r).clamp_min(0);hi=mid+r
    truth=z.abs();th=1.e-6
    median=truth.nanmedian()
    def count(cert,bad):
        return [int(cert.sum()),int((bad&cert).sum()),cert.numel()]
    def boundary(aa,bb,actual):
        cert=(lo>bb)|(hi<aa)
        return count(cert,((lo>bb)!=(truth>actual))|~z.isfinite())
    top=lo.topk(64).indices
    rivals=hi.clone();rivals[top]=-1
    selected=lo[top].min()>rivals.max()
    top_error=~t.isin(top,truth.topk(64).indices).all()
    return dict(n=z.numel(),registers=regs,legacy_changes=mismatch(e,legacy,use),
        sign=count(safe,(u.sign()!=z.sign())|~z.isfinite()),
        threshold=boundary(th,th,th),median=boundary(lo.median(),hi.median(),median),
        top=[int(selected),int(selected&top_error),1],unknown=int((~valid64).sum()),
        exceptions=len(exc),fallback_cert=int(exc[:,2].sum()) if len(exc) else 0,
        fallback_wrong=int(((y[use].sign()!=z.sign())&valid64&risky[use]&y[use].isfinite()&(y[use]!=0)).sum()),
        uncertified=int((~safe).sum()),stress=stress)
def adverse():
    a=t.zeros((48,2048,1536),device=D,dtype=t.bfloat16)
    g=t.ones_like(a)
    a[:,0]=2.**26;a[:,1]=-2.**26;a[:,500]=-1
    a[:,:,1]=0;a[:,0,2]=t.inf;a[:,0,3]=t.nan
    a[:,0,4]=2.**120;g[:,0,4]=2.**120
    a[:,:,5]=2.**-126;g[:,:,5]=2.**-12
    a[:,:,6]=0;a.view(t.int16)[:,0,6]=1;g[:,0,6]=2.**125
    a[:,:,7:]=0;a[:,1,7:]=t.arange(1529,device=D)%89
    a[:,1,8:12]=1.e-6
    return gates(a,g,t.ones((1,1536),device=D,dtype=t.bool),True)

def activation(x,g,i,valid):
    result=[];ref=eager(x,i)
    for b,c in [(64,32),(128,32),(256,32)]:
        impl=lambda:tile(x,g,i,B=b,C=c)
        z,_,_,resources=impl()
        result.append(dict(b=b,c=c,changed=[mismatch(a,p,valid) for a,p in zip(z,ref)],ms=ms(impl),resources=resources))
    return dict(tiled=result,eager=ms(lambda:eager(x,i)),words=int(valid.sum())*53)
def canary():
    x=t.zeros((48,2048,1536),device=D,dtype=t.bfloat16)
    x[0,127,::2]=-17;x[0,256,::2]=17
    x[0,0,1::2]=-0.
    x[47,1,::4]=33
    i=t.full((48,),127,dtype=t.int32,device=D)
    i[47]=-1
    return activation(x,x,i,t.ones(1536,dtype=t.bool,device=D))
def fused(x,g,a,idx,valid):
    from variants22 import sw
    # Same live primal and its observed cotangent, with all outputs charged.
    def native():
        z=x.detach().requires_grad_(True)
        y=sw(z)
        return y.detach(),t.autograd.grad(y,z,g)[0]
    y,dx=native()
    assert t.equal(y.view(t.int16),a.view(t.int16))
    ref=eager(y,idx)
    op=lambda:tile(x,g,idx,True)
    v,z,d,resource=op()
    other=t.cuda.Stream()
    def concurrent():
        z=x.detach().requires_grad_(True)
        prod=sw(z)
        other.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(other):r=tile(prod.detach(),g,idx)[0]
        grad=t.autograd.grad(prod,z,g)[0]
        t.cuda.current_stream().wait_stream(other)
        return r,prod,grad
    return dict(output=mismatch(z,y,valid),adjoint=mismatch(d,dx,valid.repeat(2)),tap=[mismatch(u,v,valid) for u,v in zip(ref,v)],
         concurrent_ms=ms(concurrent),fused_ms=ms(op),resources=resource,additional_output_B=48*1536*4+5*768*1536*4)
def interference(phases,families,shape):
    # Matched launch and consumer fences. Lag one lets the first of four trainer calls complete its enqueue.
    streams=[t.cuda.Stream() for _ in range(4)]
    def measure(fn,obs,n,lag):
        def event():return t.cuda.Event(enable_timing=True)
        a,b,e=event(),event(),event()
        tick();t.cuda.reset_peak_memory_stats()
        a.record()
        keep=[]
        if fn:
            for _ in range(lag):keep.append(fn())
        if obs:
            ready=t.cuda.current_stream().record_event()
            for j in range(4):
                if n:
                    target=streams[j%n]
                    target.wait_event(ready)
                    with t.cuda.stream(target):keep.append(obs())
                else:keep.append(obs())
        if fn:
            for _ in range(4-lag):keep.append(fn())
        b.record()
        for stream in streams[:n]:t.cuda.current_stream().wait_stream(stream)
        e.record();e.synchronize()
        return [a.elapsed_time(e),a.elapsed_time(b),t.cuda.max_memory_allocated()]
    out=[]
    for fn in [*phases.values(),*families.values()]:fn()
    for phase,fn in phases.items():
        solo=T([measure(fn,None,0,0) for _ in range(5)])[:,0].median()
        for field,obs in families.items():
            alone=T([measure(None,obs,0,0) for _ in range(5)])[:,0].median()
            for n,lag in [(0,0),(1,0),(2,0),(4,0),(1,1),(2,1),(4,1)]:
                v=T([measure(fn,obs,n,lag) for _ in range(7)])
                j=v[:,0].median()
                out.append(dict(phase=phase,field=field,shape=shape,streams=n,lag=lag,slots=4,tile='128x32' if field=='tile' else 'native',
                    T=float(solo),O=float(alone),J=float(j),trainer=float(v[:,1].median()),p99=float(t.quantile(v[:,0],.99)),
                    peak=int(v[:,2].max()),saving=float(solo+alone-j),raw=v.tolist()))
    return out
