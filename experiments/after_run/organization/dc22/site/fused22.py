"""Disposable layer candidates. Check native operands and adjoints before any promotion."""
import torch as t
import triton as tr
import triton.language as tl
import inspect,textwrap,types
from lab22 import replace
import historical as history

footprint={}
def observe(name,kernel):
    if name not in footprint:
        footprint[name]={n:getattr(kernel,n,None) for n in ('n_regs','n_spills','num_warps')}
@tr.jit
def _rotate(X,S,C,Y,N:tl.constexpr,X0,X1,X2,Y0,Y1,Y2,BACK:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    b=i//(12*2048*32)
    h=i//(2048*32)%12
    q=i//32%2048
    d=i%32
    base=b*X0+h*X1+q*X2
    x=tl.load(X+base+d,i<N,0.)
    u=tl.load(X+base+(d^16),i<N,0.)
    cos=tl.load(C+q*32+d)
    if BACK:
        sin=tl.load(S+q*32+(d^16))
        z=tl.where(d<16,u,-u)
    else:
        sin=tl.load(S+q*32+d)
        z=tl.where(d<16,-u,u)
    y=x*cos+z*sin
    tl.store(Y+b*Y0+h*Y1+q*Y2+d,y,i<N)

def rot(x,s,c,back):
    assert x.dtype==s.dtype==c.dtype==t.float32 and x.shape[1:]==(12,2048,32) and x.stride(-1)==1
    assert s.numel()==c.numel()==65536
    y=t.empty_like(x)
    observe('rotate_bwd' if back else 'rotate_fwd',_rotate[(tr.cdiv(x.numel(),512),)](x,s.contiguous(),c.contiguous(),y,x.numel(),*x.stride()[:3],*y.stride()[:3],back,512,enable_fp_fusion=False))
    return y
class Rotate(t.autograd.Function):
    @staticmethod
    def forward(ctx,s,c,x):
        ctx.save_for_backward(s,c)
        return rot(x,s,c,False)
    @staticmethod
    def backward(ctx,g):
        return None,None,rot(g,*ctx.saved_tensors,True)

@tr.jit
def _gate(X,G,Y,N:tl.constexpr,BACK:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    src=(i//1536)*3072+i%1536
    a=tl.load(X+src,i<N,0.).to(tl.float32)
    b=tl.load(X+src+1536,i<N,0.).to(tl.float32)
    den=1.+tl.exp(-b)
    sg=1./den
    f=(b/den).to(tl.bfloat16).to(tl.float32)
    if BACK:
        dy=tl.load(G+i,i<N,0.).to(tl.float32)
        da=dy*f
        df=(dy*a).to(tl.bfloat16).to(tl.float32)
        db=df*(sg*(1.+b*(1.-sg)))
        tl.store(Y+src,da,i<N)
        tl.store(Y+src+1536,db,i<N)
    else:
        tl.store(Y+i,a*f,i<N)
class Gate(t.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        assert x.is_contiguous() and x.shape[-1]==3072 and x.dtype==t.bfloat16
        ctx.save_for_backward(x)
        y=t.empty((*x.shape[:-1],1536),device=x.device,dtype=x.dtype)
        observe('gate_fwd',_gate[(tr.cdiv(y.numel(),512),)](x,x,y,y.numel(),False,512,enable_fp_fusion=False))
        return y
    @staticmethod
    def backward(ctx,g):
        x,=ctx.saved_tensors
        y=t.empty_like(x)
        observe('gate_bwd',_gate[(tr.cdiv(g.numel(),512),)](x,g.contiguous(),y,g.numel(),True,512,enable_fp_fusion=False))
        return y

@tr.jit
def _rms(X,R,Y,G,EPS:tl.constexpr,BACK:tl.constexpr):
    row=tl.program_id(0)
    j=tl.arange(0,512)
    i=384*row+j
    a=tl.load(X+i,j<384,0.).to(tl.float32)
    if BACK:
        r=tl.load(R+row)
        u=tl.load(G+i,j<384,0.).to(tl.float32)
        d=tl.sum(u*a,axis=0)
        y=u*r+((-0.5*d*r*r*r)/384.)*2.*a
    else:
        r=1./tl.sqrt(tl.sum(a*a,axis=0)/384.+EPS)
        tl.store(R+row,r)
        y=a*r
    tl.store(Y+i,y,j<384)
class RMS(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,eps):
        assert x.is_contiguous() and x.shape[-1]==384
        y=t.empty_like(x)
        r=t.empty((x.numel()//384,),device=x.device,dtype=t.float32)
        observe('rms_fwd',_rms[(r.numel(),)](x,r,y,x,eps,False,num_warps=4))
        ctx.save_for_backward(x,r)
        return y
    @staticmethod
    def backward(ctx,g):
        x,r=ctx.saved_tensors;dx=t.empty_like(x)
        observe('rms_bwd',_rms[(r.numel(),)](x,r,dx,g.contiguous(),0.,True,num_warps=4))
        return dx,None

@tr.jit
def _res(A,B,Y,Q,N:tl.constexpr,BS:tl.constexpr):
    i=tl.program_id(0)*BS+tl.arange(0,BS)
    v=tl.load(A+i,i<N,0.).to(tl.float32)+tl.load(B+i,i<N,0.).to(tl.float32)
    tl.store(Y+i,v,i<N)
    tl.store(Q+i,v*v,i<N)
class Residual(t.autograd.Function):
    @staticmethod
    def forward(ctx,a,b):
        assert a.shape==b.shape and a.is_contiguous() and b.is_contiguous() and a.dtype==t.float32
        y=t.empty_like(a);q=t.empty_like(y)
        observe('res_fwd',_res[(tr.cdiv(a.numel(),512),)](a,b,y,q,a.numel(),512))
        ctx.save_for_backward(y)
        ctx.dtype=b.dtype
        return y,q
    @staticmethod
    def backward(ctx,dy,dq):
        y,=ctx.saved_tensors
        z=dy+(y*2)*dq
        return z,z.to(ctx.dtype)
def gain(obj,x):
    if obj.weight is None:return x
    return obj.weight*x if obj.bias is None else obj.weight*x+obj.bias
def post(obj,x,q):
    with t.autocast('cuda',enabled=False):
        y=x*t.rsqrt(q.mean(-1,keepdim=True)+obj.eps)
    return gain(obj,y)
def residual_forward(block):
    method=type(block).forward
    src=textwrap.dedent(inspect.getsource(method))
    assert src.count('x = x + self.dropout(att)')==src.count('x = self.ff_norm(x)')==1
    src=src.replace('x = x + self.dropout(att)','x, square = _residual(x,self.dropout(att))').replace('x = self.ff_norm(x)','x = _post(self.ff_norm,x,square)')
    ns=dict(vars(inspect.getmodule(method)),_residual=Residual.apply,_post=post)
    exec(compile(src,'dc22-residual','exec'),ns)
    return ns['forward'],history.sha(src.encode())
def install(tr,v,st,meta):
    meta["kernel_resources"]=footprint
    blocks=tr.model.transformer.blocks
    if v=='residual':
        method,meta['block_source']=residual_forward(blocks[0])
    for b in blocks:
        if v=='rotary':replace(b.rotary_emb,'apply_rotary_pos_emb',Rotate.apply,st)
        elif v=='norm':
            for mod in [b.attn_norm,b.ff_norm]:
                replace(mod,'forward',lambda x,m=mod:gain(m,RMS.apply(x,m.eps)),st)
        elif v=='swiglu':replace(b.act,'forward',Gate.apply,st)
        elif v=='residual':replace(b,'forward',types.MethodType(method,b),st)
        else:raise AssertionError(v)

