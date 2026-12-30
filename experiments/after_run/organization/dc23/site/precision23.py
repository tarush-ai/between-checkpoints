"""Discovery stress for D132 and D135. A single rank or sign failure vetoes this codec."""
import torch as t,triton as tr,triton.language as tl
import historical as h,instrument,panel22
from format19 import mask_data
from kernels23 import ms
from metrics18 import T
D='cuda'
@tr.jit
def _emit(X,U,G,Y,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    u=tl.load(X+i)
    g=tl.load(X+i+N)
    a=g.to(tl.float32)
    v=(a/(1.+tl.exp(-a))).to(tl.bfloat16)
    tl.store(U+i,u);tl.store(G+i,g)
    tl.store(Y+i,u.to(tl.float32)*v.to(tl.float32))
def challenge():
    generator=t.Generator(device=D).manual_seed(230132)
    x=t.randn(2,16,256,1536,device=D,generator=generator,dtype=t.bfloat16)
    x[1,:,64:128]*=80
    x[:,:,128:192]=-x[:,:,:64]
    x[1,:,192:]=t.tile(t.tensor([0.,-0.,1.e-6,-1.e-6],device=D),(16,64,384))
    def plain():
        u,g=x.unbind()
        return u.clone(),g.clone(),t.nn.functional.silu(g)*u
    def candidate():
        a,b,c=[t.empty_like(x[0]) for _ in range(3)]
        _emit[(a.numel()//256,)](x,a,b,c,a.numel(),256,enable_fp_fusion=False)
        return a,b,c
    left=plain();right=candidate()
    changes=t.stack([(a.view(t.int16)!=b.view(t.int16)).view(16,4,-1).sum(-1) for a,b in zip(left,right)])
    return dict(changes=changes.tolist(),plain=ms(plain,12),fused=ms(candidate,12),n=x[0].numel())
def precision(x):
    # First 32 natural rows fit a per-layer scalar range. Only rows 32..63 are scored.
    u=x[:,:32].abs().amax().double()
    z=x[:,32:].double()
    out=[]
    for bits in (8,12,16,32):
        m=2**(bits-1)-1
        v=z if bits==32 else (z*m/u).round().clamp(-m,m)*u/m
        sign=(v.sign()!=z.sign()).sum()
        rank=(v.abs().argmax(-1)!=z.abs().argmax(-1)).sum()
        fixed=(z.abs().amax((0,1))*.8)[None,None]
        duration=((v.abs()>fixed).sum(0)!=(z.abs()>fixed).sum(0)).sum()
        out.append(t.stack([sign,rank,duration,(v-z).abs().max()]))
    return t.stack(out)
class Challenge:
    def __init__(self,s,c,out,st):
        self.s=s;self.out=out;self.valid=mask_data(h)
        self.panel,n=panel22.material(s.tr)
        assert not n
        self.out['gate_stress']=challenge()
        self.values=[]
    def before(self,*args):pass
    @t.no_grad()
    def after(self,*args):
        w=instrument.normalized(dict(self.s.tr.model.named_parameters()))
        x=w['wte.weight'][self.panel.ids]
        sample=[]
        for i in range(16):
            def W(k):return w[f'blocks.{i}.{k}.weight']
            fn=t.nn.functional
            oracle=instrument.oracle
            q,k,v=[r.view(248,37,12,32).transpose(1,2) for r in fn.linear(oracle.rms(x)*W('attn_norm'),W('att_proj')).chunk(3,-1)]
            z=fn.scaled_dot_product_attention(oracle.rope(q),oracle.rope(k),v,is_causal=True)
            pre=x+fn.linear(z.transpose(1,2).contiguous().view(248,37,384),W('attn_out'))
            u,g=fn.linear(oracle.rms(pre)*W('ff_norm'),W('ff_proj')).chunk(2,-1)
            a=fn.silu(g)*u
            old=x
            x=pre+fn.linear(a,W('ff_out'))
            real,product,_,_=instrument.block(w,i,old,(),None)
            instrument.compare((x,a),(real,product))
            sample.append([q[:64,31,self.valid[i]] for q in (a,u,g)]+[x[:64,31].clone()])
        self.values.append(sample)
    def close(self):
        scores=t.stack([t.stack([precision(t.stack([v[l][f] for v in self.values])) for f in range(4)]) for l in range(16)])
        self.out['precision']={str(b):dict(changed=scores[:,:,i,:3].sum(0).tolist(),max_error=scores[:,:,i,3].amax(0).tolist()) for i,b in enumerate((8,12,16,32))}
