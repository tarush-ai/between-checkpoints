"""Single-factor disposable trainer variants. Original entry points restored on exit."""
import inspect,math,textwrap,types,contextlib
import torch as t
from torch.nn import functional as F
from lab22 import replace
from bench21 import tick
import historical as h

def batched(mask,ce,other):
    assert mask.is_cuda and ce.is_cuda and not ce.requires_grad
    names=list(other)
    # CUDA scalars here are single-element tensors. Double retains exact values.
    items=[mask,ce]+[other[k] for k in names]
    if not all(t.is_tensor(x) and x.numel()==1 and x.is_cuda for x in items):
        raise ValueError('unexpected metric storage')
    values=t.stack([x.reshape(()).to(t.float64) for x in items]).tolist()
    if not all(math.isfinite(v) for v in values):raise ValueError('nonfinite metric in current step')
    return int(values[0]),values[1],dict(zip(names,values[2:]))
def metrics(tr,st,meta):
    original=type(tr).train_step
    src=textwrap.dedent(inspect.getsource(original))
    assert src.count('(~instance_mask).sum().item()')==1 and not tr.cfg.softmax_auxiliary_loss
    src=src.replace('(~instance_mask).sum().item()','(~instance_mask).sum()')
    before=src.index('    if torch.isnan(ce_batch_loss):')
    after=src.index('    self.min_train_loss',before)
    src=src[:before]+"""    assert z_batch_loss is None
    name='train/masked_instances_local_rank'
    metrics[name],self.cur_train_loss,results=_batched(metrics[name],ce_batch_loss,optim_metrics)
    for key,value in results.items():
        metrics[f'optim/{key}']=value
"""+src[after:]
    ns=dict(vars(inspect.getmodule(original)),_batched=batched)
    exec(compile(src,'dc22-metrics','exec'),ns)
    replace(tr,'train_step',types.MethodType(ns['train_step'],tr),st)
    meta['metric_source']=h.sha(src.encode())
    v=t.ones(3,device='cuda')
    for i in range(3):
        bad=v.clone();bad[i]=float('nan')
        try:batched(bad[0],bad[1],{'norm':bad[2]})
        except ValueError as e:assert 'nonfinite' in str(e)
        else:raise AssertionError('missed metric')
    meta['immediate_faults']=3

def sw(x):
    a,b=x.chunk(2,-1)
    return F.silu(b)*a

def static(tr,st,meta,arm):
    # One region at block seven. All owning objects stay live through last replay.
    mod=tr.model.transformer.blocks[7].act
    x=t.ones((48,2048,3072),device='cuda',dtype=t.bfloat16,requires_grad=True)
    if arm=='graph':
        fn=t.cuda.make_graphed_callables(sw,(x,),num_warmup_iters=3)
    else:
        fn=t.compile(sw,fullgraph=True,dynamic=False)
    held=[x,fn]
    def call(x):
        assert x.is_contiguous() and x.shape==held[0].shape
        return held[1](x)
    with t.autocast('cuda',dtype=t.bfloat16):
        z=call(x)
    g=t.autograd.grad(z,x,t.ones_like(z))[0]
    assert t.isfinite(g).all()
    meta['region']='block7.SwiGLU.forward_and_backward'
    replace(mod,'forward',call,st)
def install(s,c,st,meta):
    tr=s.tr
    a=c['arm']
    for v in c.get('parts',[a]):
        if v=='dispatch':continue
        if v=='narrow':
            original=type(tr).model_forward
            src=textwrap.dedent(inspect.getsource(original))
            assert src.count('logits[..., :-1, :]')==1
            src=src.replace('logits[..., :-1, :]','logits.narrow(1,0,2047)')
            ns=dict(vars(inspect.getmodule(original)))
            exec(compile(src,'dc22-narrow','exec'),ns)
            replace(tr,'model_forward',types.MethodType(ns['model_forward'],tr),st)
            meta['narrow_source']=h.sha(src.encode())
            continue
        if v in ('reuse','fresh','stride','tile'):
            import head22
            if v=='tile':head22.tiled(tr,st,meta)
            else:head22.shifted(tr,v,st,meta)
        elif v in ('rope2','ropet'):
            import rot22
            rot22.install(tr,v,st,meta)
        elif v=='metric':metrics(tr,st,meta)
        elif v=='plain':
            dist=tr.dist_model
            assert t.distributed.get_world_size()==1 and tr.model is dist.module
            replace(dist,'require_backward_grad_sync',False,st)
            replace(dist,'forward',tr.model.forward,st)
        elif v in ('compile','graph'):static(tr,st,meta,v)
        elif v in ('rotary','norm','residual','swiglu'):
            import fused22
            fused22.install(tr,v,st,meta)
        else:raise ValueError(v)
