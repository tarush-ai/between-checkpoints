"""Detached reductions and immutable copy benchmark, outside the training loop."""
import torch as t
import triton
import triton.language as tl
from bench18 import tick
D='cuda'

@triton.jit
def _products(X,G,E,A2, N:tl.constexpr,C:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)
    offs=(i*B+tl.arange(0,B)[:,None])*1536+tl.program_id(1)*C+tl.arange(0,C)[None,:]
    x=tl.load(X+offs).to(tl.float32)
    g=tl.load(G+offs).to(tl.float32)
    col=i*1536+tl.program_id(1)*C+tl.arange(0,C)
    tl.store(E+col,tl.sum(-x*g,axis=0))
    tl.store(A2+col,tl.sum(x*x,axis=0))

def run(data,payload):
    x,g=data['x'].contiguous(),data['g'].contiguous()
    assert x.shape==g.shape==(48,2048,1536) and x.dtype==g.dtype==t.bfloat16
    assert t.isfinite(x).all() and t.isfinite(g).all()
    B,C=128,64
    rows=48*2048
    tab=t.empty((rows//B,1536),device=D)
    moment=t.empty_like(tab)
    def kernel():
        _products[(rows//B,1536//C)](x,g,tab,moment,rows,C,B,num_warps=4)
        return tab.view(48,-1,1536).sum(1),moment.mean(0)/B
    def eager():
        return -(x.float()*g.float()).sum(1),x.float().view(-1,1536).square().mean(0)
    def forward():
        v=x.float().view(-1,1536)
        return v.mean(0),v.abs().amax(0),(v>0).float().mean(0),v.abs().argmax(0),v.square().mean(0)
    def reduce_gram():
        # Three aligned per-use writer realizations on the same rows.
        v=x[:,:,:384].float().reshape(-1,3,128)
        return t.bmm(v,v.transpose(1,2))
    eg=eager()
    ku=kernel()
    assert all(t.equal(a,b) for a,b in zip(ku,kernel()))
    truth=(-(x.double()*g.double()).sum(1),x.double().view(-1,1536).square().mean(0))
    def error(a,b):
        diff=(a-b).abs()
        idx=t.topk(a.abs().flatten(),64).indices
        other=t.topk(b.abs().flatten(),64).indices
        return dict(unequal=int((a!=b).sum()),sign=int((a.sign()!=b.sign()).sum()),abs=float(diff.max()),
             norm=float((diff.square().sum()/b.square().sum()).sqrt()),overlap=int(t.isin(idx,other).sum()))
    cmp={n:[error(u,v) for u,v in zip(a,b)] for n,a,b in [('triton_reference',ku,eg),('triton_double',ku,truth),('reference_double',eg,truth)]}
    grip=t.frombuffer(bytearray(payload),dtype=t.uint8).cuda()
    assert grip.numel()==51394784
    buf=t.empty_like(grip,device='cpu',pin_memory=True)
    stream=t.cuda.Stream()
    def send():buf.copy_(grip,non_blocking=True)
    def serial():
        send()
        return eager()
    def overlap():
        with t.cuda.stream(stream):send()
        result=eager()
        t.cuda.current_stream().wait_stream(stream)
        return result
    fns=dict(copy_activation=x.clone,paired_eager=eager,paired_triton=kernel,forward=forward,
        d2h=send,sequential=serial,parallel=overlap,gram_fixture=reduce_gram)
    for fn in fns.values():
        tick();fn();tick()
    samples={k:[] for k in fns}
    gen=t.Generator(device=D).manual_seed(1855)
    for _ in range(24):
        for j in t.randperm(len(fns),device=D,generator=gen).tolist():
            name,fn=list(fns.items())[j]
            tick()
            start=t.cuda.Event(enable_timing=True)
            stop=t.cuda.Event(enable_timing=True)
            a=tick()
            start.record()
            val=fn()
            stop.record()
            b=tick()
            samples[name].append([start.elapsed_time(stop),(b-a)*1e3])
            if name in ('parallel','sequential'):
                assert all(t.equal(u,v) for u,v in zip(val,eg))
                assert t.equal(buf.cuda(),grip)
            del val
    # Is a full checkpoint's staging bill inherent to the link? First use
    # and steady reuse in the same isolated process with the same payload.
    import historical as h
    buf2=t.frombuffer(bytearray(h.raw("snap"+str(h.dates[0]))),dtype=t.uint8).cuda()
    assert buf2.numel()==916738976
    a=tick()
    pooled=t.empty_like(buf2,device='cpu',pin_memory=True)
    alloc=tick()-a
    transfers=[]
    for _ in range(12):
        a=tick()
        pooled.copy_(buf2,non_blocking=True)
        b=tick()
        back=pooled.cuda(non_blocking=True)
        c=tick()
        assert t.equal(buf2,back)
        del back
        transfers.append([(b-a)*1e3,(c-b)*1e3])
    return dict(full_staging=dict(bytes=buf2.numel(),allocate_s=alloc,transfers_ms=transfers),compare=cmp,timing=samples,activation=x.numel()*2,payload=grip.numel(),
          bytes_logical=dict(min_e_read=2*x.numel()*2,min_widened=x.numel()*4,
               act_grad_update=32*2*x.numel()*2,gradient_parameter_copies=4*76394880*4))
