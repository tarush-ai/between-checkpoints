"""Diagnostic roles never supply the timing denominator."""
import torch as t
from bench21 import tick
from metrics18 import T
from format19 import mask_data
from lab22 import replace
import historical as h,panel22
D='cuda'
def build(s,c,out,st):
    name=c['observer'].split('-')[1]
    if name=='guardproof':
        from guardproof23 import Proof
        return Proof(s,c,out,st)
    if name=='precision':
        from precision23 import Challenge
        return Challenge(s,c,out,st)
    if name=='numerics':return Numeric(s,c,out,st)
    if name=='matrix':return Matrix(s,c,out,st)
    if name in ('delay','serial'):
        from overlap23 import Delay
        return Delay(s,c,out,st)
    if name=='panel':
        from panels23 import Panel
        return Panel(s,c,out,st)
    if name in ('optimizer','repaired'):
        from telemetry23 import Optimizer
        return Optimizer(s,c,out,st)
    if name=='ring':
        from ring23 import Ring
        return Ring(s,c,out,st)
    raise ValueError(name)
class Numeric:
    def __init__(self,s,c,out,st):
        self.s=s;self.out=out;self.valid=mask_data(h)
        out['trials']=[]
    def before(self,off,b,scope):
        import streams
        self.layer=(0,7,15)[off%3]
        m=self.s.tr.model.transformer.blocks[self.layer]
        self.x=[]
        def take(module,args,y):
            row=[args[0].detach(),y.detach()]
            self.x.append(row)
            def back(g):row.append(g.detach())
            y.register_hook(back)
        scope.callback(m.act.register_forward_hook(take).remove)
        mask=t.nn.functional.pad(self.s.tr.get_labels(b)!=-100,(0,1))
        self.idx=streams.draw_once(mask,self.s.tr.global_step+1)['index'][:,0].int().contiguous()
        self.mask=mask.any(1)
    def after(self,off,b):
        import kernels23 as k
        assert len(self.x)==2
        for mu,(x,a,g) in enumerate(self.x):
            idx=self.idx.chunk(2)[mu]
            active=self.mask.chunk(2)[mu]
            idx=idx.masked_fill(~active,-1)
            valid=self.valid[self.layer]
            co=g.contiguous()
            self.out['trials'].append(dict(layer=self.layer,half=mu,
                activation=k.activation(a,co,idx,valid),
                contraction=k.gates(a,co,active[:,None]&valid),
                fused=k.fused(x.contiguous(),co,a,idx,valid)))
        self.x.clear()
    def close(self):
        import kernels23 as k
        self.out.update(sentinel=k.canary(),stress=k.adverse())
class Matrix(Numeric):
    def before(self,off,b,scope):
        super().before([4320,13920,20400].index(self.out['item']['parent']),b,scope)
        block=self.s.tr.model.transformer.blocks[self.layer]
        self.w=block.ff_out.weight.detach().bfloat16().clone()
        flash=block.flash_attn_func
        def capture(*args,**kw):
            if not hasattr(self,'qkv'):self.qkv=([a.detach() for a in args],kw,flash)
            return flash(*args,**kw)
        replace(block,'flash_attn_func',capture,scope)
        re=block.rotary_emb;original=re.apply_rotary_pos_emb
        def rotate(s,c,x):
            if not hasattr(self,'rot'):self.rot=(s.detach(),c.detach(),x.detach(),original)
            return original(s,c,x)
        replace(re,'apply_rotary_pos_emb',rotate,scope)
    @t.no_grad()
    def after(self,off,b):
        import kernels23 as k
        x,a,g=self.x[0];idx=self.idx[:48]
        qkv,kw,flash=self.qkv
        self.out["projection"]=projection_fixture(a,self.w,self.valid[self.layer])
        s,c,u,rotate=self.rot
        g=g.contiguous()
        phases=dict(projection=lambda:a@self.w.T,rotary=lambda:rotate(s,c,u),
             attention=lambda:flash(*qkv,**kw),backward=lambda:g.reshape(-1,1536).T@a.reshape(-1,1536))
        families=dict(F=lambda:k.eager(a,idx),E=lambda:-(a.float()*g.float()).sum(1),tile=lambda:k.tile(a,g,idx)[0])
        self.out['trials'].extend(k.interference(phases,families,'48x2048x1536 BF16 B'+str(self.layer)))
        self.x.clear();del self.rot,self.qkv
    def close(self):pass

def projection_fixture(a,weights,valid):
    # Compatible groups only. Compare original independent FP32 calls with batched ATen.
    from pathlib import Path
    import shutil,os
    from kernels23 import ms
    present={n:bool(shutil.which(n) or any(p.is_file() for p in [Path('/usr/local/cuda/bin')/n,Path('/usr/bin')/n,Path('/opt/conda/bin')/n])) for n in ['nvcc','g++','ptxas']}
    headers=[str(f) for p in ['/usr/local/cuda/include','/opt/conda/include','/usr/include','/opt/cutlass','/opt/conda/lib/python3.10/site-packages/torch/include'] for f in Path(p).glob('**/cutlass/cutlass.h')]
    idx=valid.nonzero().flatten()[:64]
    bank=a[:8,:128,idx].float().contiguous()
    w=weights[:,idx].float().T.contiguous().unsqueeze(0).expand(8,-1,-1).contiguous()
    one=lambda:t.stack([x@y for x,y in zip(bank,w)])
    group=lambda:t.bmm(bank,w)
    def use(fn):return fn().square().sum(-1)
    r=one();s=group()
    return dict(toolchain=present,headers=headers,backend='torch.bmm',projections=8,
        errors=int((r.view(t.int32)!=s.view(t.int32)).sum()),n=r.numel(),
        solo_ms=ms(one,10),batched_ms=ms(group,10),serial_fence=ms(lambda:use(one),10),
        batched_fence=ms(lambda:use(group),10),independent_prologue=False)
