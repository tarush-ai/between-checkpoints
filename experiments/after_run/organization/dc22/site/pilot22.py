"""Isolated forward and adjoint checks. All arithmetic and reductions on CUDA."""
import torch as t,contextlib
import historical as h
from lab22 import replace
from bench21 import tick
from metrics18 import T
def begin(s,c,st,out,b):
    global samples
    samples={}
    m=s.tr.model.transformer
    block=m.blocks[7]
    def take(tag,obj,ins,y):
        if tag in samples:return
        samples[tag]=[v.detach() for v in ins]
        def back(g):samples[tag+'g']=g.detach()
        y.register_hook(back)
    def hook(obj,tag):
        def f(o,args,y):take(tag,o,args,y)
        st.callback(obj.register_forward_hook(f).remove)
    a=c['arm']
    if a=='attn':
        old=block.flash_attn_func
        def flash(q,k,v,**kw):
            y=old(q,k,v,**kw)
            if 'fa' not in samples:
                samples['kwargs']=kw
                take('fa',block,(q,k,v),y)
            return y
        replace(block,'flash_attn_func',flash,st)
    elif a=='probes':
        def pre(mod,args):
            if 'x' not in samples:
                samples['x']=args[0].detach()
                samples['weight']=mod.weight.detach().clone()
        st.callback(m.ff_out.register_forward_pre_hook(pre).remove)
        samples['labels']=s.tr.get_labels(b)[:48]
    elif a=='group':
        hook(block.act,'swiglu')
        hook(block.attn_norm,'norm')
        hook(block.attn_out,'att')
        def branch(m,args,y):
            if 'branch' not in samples:samples['branch']=y.detach()
        st.callback(block.attn_out.register_forward_hook(branch).remove)
        hook(block.ff_norm,'post')
        rot=block.rotary_emb
        old=rot.apply_rotary_pos_emb
        def apply(sn,cs,x):
            y=old(sn,cs,x)
            if 'rotary' not in samples:
                samples['sn']=sn;samples['cs']=cs
                take('rotary',rot,(x,),y)
            return y
        replace(rot,'apply_rotary_pos_emb',apply,st)
    else:raise ValueError(a)
def cmp(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype and t.isfinite(b).all()
    dtype={t.float32:t.int32,t.bfloat16:t.int16,t.float16:t.int16}[a.dtype]
    m=(a.contiguous().view(dtype)!=b.contiguous().view(dtype))
    return dict(changed=int(m.sum()),numerical=int((a!=b).sum()),zero_sign=int((m&(a==0)&(b==0)).sum()),after_bf16=int((a.to(t.bfloat16).contiguous().view(t.int16)!=b.to(t.bfloat16).contiguous().view(t.int16)).sum()),first=int(m.flatten().int().argmax()) if m.any() else None,n=m.numel(),max=float((a.float()-b.float()).abs().max()))
def repeat(call0,call1,args,dy,tag):
    results=[]
    def invoke(op):
        xx=tuple(a.detach().requires_grad_(True) for a in args)
        y=op(*xx)
        if not isinstance(y,tuple):y=(y,)
        gs=t.autograd.grad(y,xx,dy)
        return tuple(a.detach() for a in y)+gs
    funcs=[call0,call1]
    for _ in range(2):
        for f in funcs:invoke(f)
    tick()
    ref=invoke(call0);can=invoke(call1)
    compare=[cmp(a,b) for a,b in zip(ref,can)]
    calls=[];unique=[[],[]]
    for slot in [0,1,1,0]*3:
        t.cuda.reset_peak_memory_stats()
        alloc=t.cuda.memory_allocated()
        a=t.cuda.Event(enable_timing=True);b=t.cuda.Event(enable_timing=True)
        a.record()
        values=invoke(funcs[slot])
        b.record()
        b.synchronize()
        calls.append([slot,a.elapsed_time(b),t.cuda.max_memory_allocated()-alloc])
        if tag=='fa':unique[slot].append([h.ref.td(z) for z in values])
        del values
    return dict(shape=[list(z.shape) for z in args],dtype=[str(z.dtype) for z in args],compare=compare,ms=calls,replicas=unique)
def after(s,c,stage,out,b,loss):
    a=c['arm']
    block=s.tr.model.transformer.blocks[7]
    ops={}
    if a=='attn':
        from flash_attn import flash_attn_func
        kw=samples['kwargs']
        assert not kw.get('dropout_p',0) and kw['causal']
        def op(d):
            return lambda *x:flash_attn_func(*x,**dict(kw,deterministic=d))
        before=t.are_deterministic_algorithms_enabled()
        try:
            for f in (True,False):
                t.use_deterministic_algorithms(f)
                ops['fa'+str(int(f))]=repeat(op(False),op(True),samples['fa'],samples['fag'],'fa')
        finally:t.use_deterministic_algorithms(before)
    if a=='probes':
        import head22
        out['pre_update_weight']=True
        out['head']=head22.compare(s,(samples['x'],samples['weight'],samples['labels']),a)
        out['stress']=head22.stress()
    if a=='group':
        import fused22 as f
        ops['swiglu']=repeat(block.act,f.Gate.apply,samples['swiglu'],samples['swiglug'],'gate')
        nm=block.attn_norm
        ops['norm']=repeat(nm,lambda x:f.gain(nm,f.RMS.apply(x,nm.eps)),samples['norm'],samples['normg'],'rms')
        if c.get('zero'):
            import rot22
            out['zero']=rot22.exercise(block,samples)
        sin,cos=samples['sn'],samples['cs']
        ops['rotary']=repeat(lambda x:block.rotary_emb.apply_rotary_pos_emb(sin,cos,x),lambda x:f.Rotate.apply(sin,cos,x),samples['rotary'],samples['rotaryg'],'rotate')
        ffn=block.ff_norm
        # Reconstruct the actual addend using the post-residual tensor and the
        # original pre-attention stream only if exact. The hook supplies the true branch below.
        x=samples['norm'][0];y=samples['branch']
        assert t.equal(x+y,samples['post'][0])
        def plain(a,b):
            z=a+b
            return z,ffn(z)
        def fused(a,b):
            z,q=f.Residual.apply(a,b)
            return z,f.post(ffn,z,q)
        ops['residual']=repeat(plain,fused,[x,y],(samples['attg'],samples['postg']),'residual')
    out['operations']=ops
    samples.clear()

