"""Second rotary adjoint. Materialize multiplication before reversing the sign."""
import torch as t
import triton as tr
import triton.language as tl
import fused22 as base
from lab22 import replace

@tr.jit
def _adj(G,S,C,Y,N:tl.constexpr,X0,X1,X2,Y0,Y1,Y2,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    row=i//(12*2048*32)
    h=i//(2048*32)%12
    q=i//32%2048
    d=i%32
    pos=row*X0+h*X1+q*X2
    u=tl.load(G+pos+d,i<N,0.)
    v=tl.load(G+pos+(d^16),i<N,0.)
    c=tl.load(C+q*32+d)
    s=tl.load(S+q*32+(d^16))
    x=tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;",constraints="=f,f,f",args=[u,c],dtype=tl.float32,is_pure=True,pack=1)
    z=tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;",constraints="=f,f,f",args=[v,s],dtype=tl.float32,is_pure=True,pack=1)
    nz=tl.inline_asm_elementwise("neg.f32 $0, $1;",constraints="=f,f",args=[z],dtype=tl.float32,is_pure=True,pack=1)
    other=tl.where(d<16,z,nz)
    y=tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;",constraints="=f,f,f",args=[x,other],dtype=tl.float32,is_pure=True,pack=1)
    tl.store(Y+row*Y0+h*Y1+q*Y2+d,y,i<N)

def adj(g,s,c):
    assert g.stride(-1)==1 and g.dtype==t.float32
    y=t.empty_like(g)
    base.observe('fixed_bwd',_adj[(tr.cdiv(y.numel(),512),)](g,s.contiguous(),c.contiguous(),y,y.numel(),
        *g.stride()[:3],*y.stride()[:3],512,enable_fp_fusion=False))
    return y
def torchadj(g,s,c):
    a,b=(g*s).chunk(2,-1)
    return g*c+t.stack([b,-a],dim=-2).view_as(g)
def corrected(native,x,s,c,g):
    with t.enable_grad(),t.autocast('cuda',enabled=False):
        z=x.detach().requires_grad_(True)
        y=native(s,c,z)
        dx=t.autograd.grad(y,z,g)[0]
    return y.detach(),dx
class Rotate(t.autograd.Function):
    @staticmethod
    def forward(ctx,s,c,x,op):
        ctx.save_for_backward(s,c)
        ctx.op=op
        return base.rot(x,s,c,False)
    @staticmethod
    def backward(ctx,g):
        return None,None,ctx.op(g,*ctx.saved_tensors),None
def exercise(block,tensors):
    from pilot22 import cmp
    native=block.rotary_emb.apply_rotary_pos_emb
    x,s,c=tensors['rotary'][0],tensors['sn'],tensors['cs']
    grad=tensors['rotaryg']
    test={}
    for name,g in [('observed',grad),('zero',t.zeros_like(grad)),('negative_zero',-t.zeros_like(grad))]:
        y,dx=corrected(native,x,s,c,g)
        out={}
        for method,fn in [('v1',lambda u,a,b:base.rot(u,a,b,True)),('v2',adj),('native_order',torchadj)]:
            actual=fn(g,s,c)
            cmpres=cmp(actual,dx)
            delta=actual.view(t.int32)!=dx.view(t.int32)
            cmpres['reference_negative']=int((delta&t.signbit(dx)).sum())
            cmpres['last_position']=int(delta[:,:,-1].sum())
            out[method]=cmpres
        test[name]=out
    return test

def install(tr,v,st,meta):
    op={'rope2':adj,'ropet':torchadj}[v]
    meta['kernel_resources']=base.footprint
    anchor=tr.global_step+1
    checks=meta['rotary_checks']=[]
    # During first warmup compare all 64 Q/K transforms with native autograd.
    def setup(module):
        native=module.apply_rotary_pos_emb
        def wrapped(s,c,x):
            y=Rotate.apply(s,c,x,op)
            if tr.global_step==anchor and y.requires_grad:
                # Check the forward now. Do not pin two 151 MB planes per transform.
                with t.no_grad(),t.autocast('cuda',enabled=False):
                    ref=native(s,c,x)
                    nforward=int(t.count_nonzero(ref.view(t.int32)!=y.view(t.int32)))
                def verify(g):
                    # The reference map is linear. Its VJP depends only on s,c,g.
                    # Reuse a detached view of the incoming g as the dummy primal.
                    _,dx=corrected(native,g,s,c,g)
                    candidate=op(g,s,c)
                    checks.append([nforward,int(t.count_nonzero(dx.view(t.int32)!=candidate.view(t.int32)))])
                y.register_hook(verify)
            return y
        replace(module,'apply_rotary_pos_emb',wrapped,st)
    for b in tr.model.transformer.blocks:setup(b.rotary_emb)
