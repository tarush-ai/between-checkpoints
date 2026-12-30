"""Read-only Reference evaluator. CUDA only. No import-time settings."""
import json
from pathlib import Path

import torch as t
import torch.nn.functional as F


def require(ok, message):
    if not ok:
        raise ValueError(message)


def panel_check(lanes):
    n, c = lanes['natural'], lanes['copy']
    for name, lane, length in [('natural', n, 36), ('copy', c, 37)]:
        ids = lane['ids']
        p = len(ids)//2
        require(ids.is_cuda and ids.dtype == t.long and ids.shape == (2*p,length)
                and p > 0 and lane['version'] == 'panel-v1' and lane['split'] == n['split']
                and lane['query'] == length-1 and lane['mask'] == 'causal_per_row'
                and lane['valid'].all() and lane['pair'] == [f'{name}:{i:02d}' for i in range(p)]*2,
                'lane layout')
        y, f = lane['target'], lane['foil']
        require(t.equal(y[:p], y[p:]) and t.equal(f[:p], f[p:]) and (y != f).all(), 'labels')
        if name == 'copy':
            require(lane['key'] == 13 and lane['labels'] == ['intact','broken']
                    and t.equal(ids[:p,13],y[:p]) and t.equal(ids[:p,:25],ids[p:,:25])
                    and t.equal(ids[:p,25:],ids[:p,1:13]), 'copy')
        else:
            require(lane['labels'] == ['A','B'] and t.equal(ids[:p,-1],ids[p:,-1])
                    and lane['document'].unique().numel() == 2*p, 'natural')


def disjoint(*groups):
    for i, group in enumerate(groups):
        panel_check(group)
        for other in groups[:i]:
            require(group['natural']['split'] != other['natural']['split'], 'split')
            require(not t.isin(group['natural']['document'],other['natural']['document']).any(), 'document')
            require(not t.isin(group['copy']['ids'][:,1:],other['copy']['ids'][:,1:]).any(), 'vocabulary')
            x,y = group['natural']['ids'],other['natural']['ids']
            require(not (x[:,None]==y).all(-1).any(), 'duplicate')


def norm(x):
    return x*t.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)


class Probe:
    def __init__(self, state, lane):
        self.w = {k.removeprefix('model.').removeprefix('transformer.'):v.detach()
                  for k,v in state.items()}
        self.lane = lane
        self.ids = ids = lane['ids']
        self.device = ids.device
        require(ids.is_cuda and len(self.w)==99 and all(v.device==ids.device for v in self.w.values()),
                'Reference state')
        self.sites = t.tensor([7,15,23,31],device=self.device)
        w = self.w['wte.weight']
        a = t.arange(0,32,2,device=self.device,dtype=w.dtype)
        angles = t.outer(t.arange(ids.size(1),device=self.device,dtype=w.dtype),
                         1./(10000**(a/32))).repeat(1,2)
        self.cos,self.sin = angles.cos(),angles.sin()
        self.direction = self.w['ff_out.weight'][lane['target']]-self.w['ff_out.weight'][lane['foil']]

    def block(self,x,i,head=None,unit=None,record=False):
        def weight(k):
            return self.w[f'blocks.{i}.{k}.weight']
        def rotate(z):
            return z*self.cos+t.cat((-z[...,16:],z[...,:16]),-1)*self.sin
        b,l,_ = x.shape
        q,k,v = [a.view(b,l,12,32).transpose(1,2) for a in
                 F.linear(norm(x)*weight('attn_norm'),weight('att_proj')).chunk(3,-1)]
        z = F.scaled_dot_product_attention(rotate(q),rotate(k),v,is_causal=True)
        if head is not None and i==head[0]:
            z[:,head[1],-1,:] = 0
        h = x+F.linear(z.transpose(1,2).reshape(b,l,384),weight('attn_out'))
        up,gate = F.linear(norm(h)*weight('ff_norm'),weight('ff_proj')).chunk(2,-1)
        n = F.silu(gate)*up
        if unit is not None and i==1:
            n[:,:,unit] = 0
        out = h+F.linear(n,weight('ff_out'))
        return (out,n,h) if record else out

    def suffix(self,x,start=0,head=None,unit=None):
        for i in range(start,16):
            x = self.block(x,i,head,unit)
        return norm(x)*self.w['ln_f.weight']

    def read(self,x):
        prob = F.linear(x[:,self.sites],self.w['ff_out.weight']).softmax(-1)
        margin = (x[:,-1].reshape(-1,len(self.ids),384)*self.direction).sum(-1)
        return prob.reshape(-1,len(self.ids),4,50304),margin

    def singleton(self,unit):
        return self.read(self.suffix(self.w['wte.weight'][self.ids],unit=unit))

    def features(self):
        with t.enable_grad():
            x = self.block(self.w['wte.weight'][self.ids],0).requires_grad_()
            out,n,_ = self.block(x,1,record=True)
            y = self.suffix(out,2)
            logits = F.linear(y[:,self.sites],self.w['ff_out.weight'])
            obj = logits.log_softmax(-1).gather(-1,self.ids[:,self.sites+1,None]).sum()
            grad = t.autograd.grad(obj,n)[0]
        mean = n.detach().mean((0,1))
        return t.stack([(n>0).float().mean((0,1)),mean,n.detach().abs().mean((0,1)),
                        mean*self.w['blocks.1.ff_out.weight'].norm(dim=0),
                        (grad*n.detach()).sum(1).abs().mean(0)])

    def neurons(self,units,previous=None,keep=False,chunk=4):
        x = self.block(self.w['wte.weight'][self.ids],0)
        clean,n,h = self.block(x,1,record=True)
        p,m = self.read(self.suffix(clean,2))
        tv,margin,movement,cache = [],[],[],[]
        # Include a sham as an additional batch member with no edit.
        for start in range(0,len(units)+1,chunk):
            group = ([-1]+units)[start:start+chunk]
            v = n.repeat(len(group),1,1,1)
            for row,u in enumerate(group):
                if u >= 0:
                    v[row,:,:,u] = 0
            out = h+F.linear(v,self.w['blocks.1.ff_out.weight'])
            q,b = self.read(self.suffix(out.flatten(0,1),2))
            d = p-q
            tv.append(d.abs().sum(-1)*.5)
            margin.append(b)
            if previous is not None:
                movement.append((d-previous[start:start+len(group)]).abs().sum(-1)*.5)
            if keep:
                cache.append(d)
        tv,b = t.cat(tv),t.cat(margin)
        require(tv[0].amax()<=1e-5 and (m-b[:1]).abs().amax()<=1e-4,'sham')
        result = dict(tv=tv[1:],clean=m[0],edited=b[1:],cost=contrast(m-b[1:]),
                      noop_tv=tv[0],noop_margin=m[0]-b[0])
        if movement:
            result['probability_delta_movement'] = t.cat(movement)[1:]
        return result,t.cat(cache) if keep else None

    def heads(self,heads):
        x = self.w['wte.weight'][self.ids]
        def read(head):
            return (self.suffix(x,head=head)[:,-1]*self.direction).sum(-1)
        base = read(None)
        edit = t.stack([read(h) for h in heads])
        sham = base-read(None)
        require(sham.abs().amax()<=1e-4,'head sham')
        return dict(clean=base,edited=edit,cost=contrast(base-edit),noop_margin=sham)


def contrast(m):
    a,b = m.chunk(2,-1)
    return a-b


def finite(record):
    for k,x in record.items():
        if isinstance(x,dict):
            finite(x)
        elif isinstance(x,t.Tensor):
            require(t.isfinite(x).all(),k)


class Observer:
    """One instance per split. sink(metadata, tensors) owns detached compact CUDA outputs."""
    def __init__(self,design,lanes,sink,track_vector=False,audits=False):
        panel_check(lanes)
        self.design,self.lanes,self.sink = design,lanes,sink
        self.track,self.audits = track_vector,audits
        self.last = self.cache = None

    @t.no_grad()
    def __call__(self,view):
        if view.phase not in ('anchor','post_update'):
            return
        step = view.weight_step
        require(view.trajectory_id == self.design['trajectory']+'/Reference' and step==view.update
                and t.cuda.current_stream()==view.stream and not t.backends.cuda.matmul.allow_tf32,
                'join, stream or precision')
        if self.last is not None:
            require((view.attempt,step-1)==self.last and view.phase=='post_update','gap')
        w = view.model.state_dict()
        require(all(v.dtype==t.float32 for v in w.values()),'FP32')
        n,c = self.lanes['natural'],self.lanes['copy']
        with t.autocast('cuda',enabled=False):
            probe = Probe(w,n)
            out,self.cache = probe.neurons(self.design['units'],self.cache,self.track)
            data = dict(product_zero_all=out,head_zero_final=Probe(w,c).heads(self.design['heads']))
            if n['split']=='core':
                data['features'] = probe.features()
            if self.audits and step in self.design['audit_steps']:
                data['exhaustive'] = probe.neurons(list(range(1536)))[0]
        finite(data)
        meta = dict(trajectory_id=view.trajectory_id,attempt=view.attempt,weight_step=step,
                    update=view.update,phase=view.phase,panel_version=n['version'],split=n['split'],
                    pairs={k:self.lanes[k]['pair'] for k in ('natural','copy')},
                    units=self.design['units'],heads=self.design['heads'],design='lock-v1',
                    evidence='pending_ledger')
        self.sink(meta,data)
        self.last = (view.attempt,step)
