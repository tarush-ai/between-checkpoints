"""Tightly scoped changes to training-only head. Keep the physical vocabulary and shifted objective."""
import torch as t
from torch.nn import functional as fn
from lab22 import replace
from bench21 import tick
import historical as h

def fusedcell(tr):
    return dict(zip(tr.loss_fn.__code__.co_freevars,tr.loss_fn.__closure__))['cross_entropy_loss']

def logical(raw):
    # The producer remains [N,2048,50304]. Use stride 2048 for physical row
    # starts and project the scalar losses onto logical length 2047 BEFORE sum.
    def call(logits,labels,*args,**kwargs):
        n=labels.numel()//2047
        assert logits.shape==(n*2048,50304) and labels.numel()==n*2047
        physical=fn.pad(labels.view(n,2047),(0,1),value=-100)
        vec,z=raw(logits,physical.flatten(),*args,**kwargs)
        def keep(y):
            if y is None or y.numel()==0:return y
            return y.view(n,2048)[:,:2047].contiguous().view(-1)
        return keep(vec),keep(z)
    return call

def shifted(tr,kind,st,meta):
    # Exactly one backward is allowed before reusing a destination. Do not turn
    # off the process fill policy. The new view is the only differentiable owner.
    scratch=None
    if kind=='reuse':
        scratch=t.empty((48,2047,50304),dtype=t.bfloat16,device='cuda')
        meta['scratch']=scratch.numel()*scratch.element_size()
    if kind=='stride':
        cell=fusedcell(tr)
        replace(cell,'cell_contents',logical(cell.cell_contents),st)
    busy=[False]
    def done(g):
        assert busy[0]
        busy[0]=False
    def forward(batch,loss_reduction='mean',compute_z_loss=False):
        assert loss_reduction=='sum' and not compute_z_loss
        y=tr.dist_model(input_ids=batch['input_ids'],attention_mask=batch.get('attention_mask'),attention_bias=batch.get('attention_bias')).logits
        assert y.shape==(48,2048,50304) and y.is_contiguous() and y.dtype==t.bfloat16
        if kind=='stride':
            x=y
        else:
            assert not busy[0] and t.is_grad_enabled()
            z=y[..., :-1, :]
            if kind=='fresh':x=t.empty(z.shape,device=y.device,dtype=y.dtype)
            else:x=scratch.detach()
            assert x.is_contiguous() and x.shape==z.shape
            x.copy_(z)
            busy[0]=True
            x.register_hook(done)
        labels=tr.get_labels(batch).flatten()
        v,_=tr.loss_fn(x.view(-1,50304),labels,ignore_index=-100,reduction='sum',compute_z_loss=False)
        return v,None,y
    replace(tr,'model_forward',forward,st)

def tile_loss(x,w,labels,loss):
    logits=fn.linear(x,w)
    assert logits.dtype==t.bfloat16 and logits.size(-1)==50304
    return loss(logits[...,:-1,:].contiguous().view(-1,50304),labels.flatten(),reduction='none')[0].view(-1,2047)

class Tiled(t.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,labels,loss):
        ctx.save_for_backward(x,w,labels)
        ctx.loss=loss
        with t.autocast('cuda',dtype=t.bfloat16,cache_enabled=False):
            out=[tile_loss(a,w,l,loss) for a,l in zip(x.split(12),labels.split(12))]
        return t.cat(out)
    @staticmethod
    def backward(ctx,g):
        x,w,labels=ctx.saved_tensors
        sub=[]
        dw=t.zeros_like(w)
        for a,l,m in zip(x.split(12),labels.split(12),g.split(12)):
            with t.enable_grad(),t.autocast('cuda',dtype=t.bfloat16,cache_enabled=False):
                p=a.detach().requires_grad_(True)
                q=w.detach().requires_grad_(True)
                ce=tile_loss(p,q,l,ctx.loss)
            dx,d=t.autograd.grad(ce,(p,q),m)
            sub.append(dx)
            dw.add_(d)
            del p,q,ce,d
        return t.cat(sub),dw,None,None

def tiled(tr,st,meta):
    layer=tr.model.transformer.ff_out
    assert layer.bias is None and not tr.model.config.scale_logits
    replace(layer,'forward',lambda x:x,st)
    def forward(batch,loss_reduction='mean',compute_z_loss=False):
        assert loss_reduction=='sum' and not compute_z_loss
        x=tr.dist_model(input_ids=batch['input_ids'],attention_mask=batch.get('attention_mask'),attention_bias=batch.get('attention_bias')).logits
        assert x.shape==(48,2048,384)
        loss=Tiled.apply(x,layer.weight,tr.get_labels(batch),tr.loss_fn)
        return loss.sum(),None,None
    replace(tr,'model_forward',forward,st)

def compare(s,state,kind):
    # Fixed head fixture captured before backward. Work on copies only.
    x,w,l=state
    assert x.shape==(48,2048,384) and w.shape==(50304,384)
    l=l.clone()
    l[0].fill_(-100)
    l[1,0]=50303
    l[2,-1]=0
    loss=s.tr.loss_fn
    def evaluate(k):
        p=x.detach().requires_grad_(True);q=w.detach().requires_grad_(True)
        with t.autocast('cuda',dtype=t.bfloat16,cache_enabled=False):
            if k=='tile':v=Tiled.apply(p,q,l,loss)
            elif k=='base':v=tile_loss(p,q,l,loss)
            else:
                cell=fusedcell(s.tr);old=cell.cell_contents
                try:
                    cell.cell_contents=logical(old)
                    y=fn.linear(p,q)
                    v=loss(y.view(-1,50304),l.flatten(),reduction='none')[0].view(48,2047)
                finally:cell.cell_contents=old
            z=v.sum()/196608
        dx,dw=t.autograd.grad(z,(p,q))
        assert not dx[:,-1].any() and not dx[0].any() and not v[0].any()
        return [x.detach() for x in (v,z,dx,dw)]
    base=evaluate('base')
    checks={}
    for k in ('stride','tile'):
        other=evaluate(k)
        rows={}
        for name,a,b in zip(['ce','scaled','input','weight'],base,other):
            assert a.dtype==b.dtype and a.shape==b.shape and t.isfinite(b).all()
            aa=a.reshape(-1).contiguous();bb=b.reshape(-1).contiguous()
            diff=aa.view(t.uint8).reshape(aa.numel(),-1).ne(bb.view(t.uint8).reshape(bb.numel(),-1)).any(1)
            rows[name]=dict(changed=int(diff.sum()),size=a.numel(),max_error=float((aa.float()-bb.float()).abs().max()),first=int(diff.int().argmax()) if diff.any() else None)
        checks[k]=rows
    return checks

def stress():
    # Reuse a destination with identical strides to the native shift. Negative
    # writer misses a row. Repeat at physical shape, with two poison patterns.
    with t.no_grad():
        x=t.empty((48,2048,50304),device='cuda',dtype=t.bfloat16)
        x.fill_(1.5)
        x[:,::2].fill_(-2)
        target=x[:,:-1,:]
        y=t.empty(target.shape,device=x.device,dtype=x.dtype)
        out=dict(defensive_nan=bool(y[0,0,0].isnan()),runs=[],bytes=y.numel()*y.element_size())
        assert out['defensive_nan'] and y.is_contiguous() and y.data_ptr()!=x.data_ptr()
        for val in (13,-17,13,-17):
            y.fill_(val)
            y[:-1].copy_(target[:-1])
            assert t.equal(y[-1],t.full_like(y[-1],val))
            y.copy_(target)
            for i in range(48):assert t.equal(y[i].view(t.int16),target[i].view(t.int16))
            out['runs'].append([val,True,True])
        del x,target,y
    return out
