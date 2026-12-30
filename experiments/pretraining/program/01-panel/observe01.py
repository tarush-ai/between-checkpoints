"""CUDA observer for 02 interface-v1. No import of global-state common.py."""
import os
import time
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch as t
import torch.nn.functional as F
from panel01 import VERSION

RUN = 'rmp-strict-1797557479/Reference'
SIZES = {2048:(16,12),256:(2,1),16384:(128,96),1024:(8,6),4096:(32,24),8192:(64,48)}
ARMS = ('bare','forward','capture','summary','persist')


def schedule():
    for base in (ARMS,ARMS[::-1]):
        for i in range(len(base)):
            yield base[i:]+base[:i]


def resize(core, size):
    # Fixed workload only. Reuse beyond core capacity gives no extra evidence.
    out = {}
    for name,n in zip(('copy','natural'), SIZES[size]):
        lane = core[name]
        p = len(lane['ids'])//2
        i = t.arange(n,device=lane['ids'].device)%p
        idx = t.cat((i,i+p))
        out[name] = lane['ids'][idx]
    return out


def normalized(w):
    return {k.removeprefix('model.').removeprefix('transformer.'):v for k,v in w.items()}


def rms(x):
    return x*t.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)


@t.no_grad()
def forward(w, ids, mode, head=None):
    if not ids.is_cuda or t.backends.cuda.matmul.allow_tf32:
        raise RuntimeError('require CUDA FP32, TF32 off')
    b,l = ids.shape
    x = w['wte.weight'][ids]
    if x.dtype != t.float32:
        raise ValueError('source precision mismatch')
    pos = t.arange(l,device=x.device,dtype=t.float32)
    phase = t.outer(pos,1./(10000**(t.arange(0,32,2,device=x.device,dtype=t.float32)/32))).repeat(1,2)
    c,s = phase.cos(),phase.sin()
    def rotate(z):
        return z*c+t.cat((-z[...,16:],z[...,:16]),-1)*s
    evidence, attention = [], []
    for i in range(16):
        def W(k):
            return w[f'blocks.{i}.{k}.weight']
        q,k,v = (a.view(b,l,12,32).transpose(1,2) for a in
                 F.linear(rms(x)*W('attn_norm'),W('att_proj')).chunk(3,-1))
        q,k = rotate(q),rotate(k)
        z = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        if head is not None and i==head[0]:
            z[:,head[1],-1,:]=0
        if mode=='science':
            if l==64:
                scores = (q@k.transpose(-1,-2))/(32**.5)
                scores.masked_fill_(pos[None,:]>pos[:,None],-t.inf)
                attention.append(scores.softmax(-1).mean(-2)[...,:32])
            elif l==37 and i in (8,9):
                attention.append(((q[:,:,-1:]*k).sum(-1)/(32**.5)).softmax(-1)[...,13])
        x = x+F.linear(z.transpose(1,2).contiguous().view(b,l,384),W('attn_out'))
        up,gate = F.linear(rms(x)*W('ff_norm'),W('ff_proj')).chunk(2,-1)
        n = F.silu(gate)*up
        x = x+F.linear(n,W('ff_out'))
        if mode in ('capture','persist','science'):
            evidence.append(n)
        elif mode=='summary':
            evidence.append(t.stack((n.mean((0,1)),n.abs().mean((0,1)),(n>0).float().mean((0,1)))))
        elif mode=='search':
            evidence.append(n[:,-1])
    last = rms(x[:,-1])*w['ln_f.weight']
    if mode=='forward':
        return F.linear(last,w['ff_out.weight']),None,None
    if mode in ('persist','capture','summary'):
        F.linear(last,w['ff_out.weight'])
    return last,t.stack(evidence),t.stack(attention) if attention else None


class Writer:
    """Same-stream D2H then bounded asynchronous host fsync. No training views."""
    def __init__(self,path):
        self.path = Path(path)
        self.path.mkdir(mode=0o700)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = []
        self.records = []
        self.wait = 0.

    def submit(self,key,data):
        if len(self.pending)>=2:
            self.collect()
        host = t.empty_like(data,device='cpu',pin_memory=True)
        host.copy_(data,non_blocking=True)
        ready = t.cuda.Event()
        ready.record()
        def save():
            ready.synchronize()
            path = self.path/(str(key['weight_step'])+'.bin')
            tmp = path.with_suffix('.partial')
            with tmp.open('xb') as f:
                count = f.write(memoryview(host.numpy()).cast('B'))
                f.flush()
                os.fsync(f.fileno())
            if count!=host.numel()*host.element_size() or path.exists():
                raise IOError('incomplete or duplicate write')
            tmp.replace(path)
            return dict(key,bytes=count,shape=list(host.shape),dtype=str(host.dtype))
        self.pending.append(self.pool.submit(save))

    def collect(self):
        start = time.perf_counter()
        self.records.append(self.pending.pop(0).result())
        self.wait += time.perf_counter()-start

    def drain(self):
        while self.pending:
            self.collect()

    def close(self):
        try:
            self.drain()
            (self.path/'index.partial').write_text(json.dumps(self.records))
            (self.path/'index.partial').replace(self.path/'index.json')
        finally:
            self.pool.shutdown()


class Observer:
    def __init__(self,core,arm='science',size=2048,writer=None,sink=None):
        if arm not in (*ARMS,'science') or (arm=='persist' and writer is None):
            raise ValueError(arm)
        if arm=='science' and (size!=2048 or sink is None):
            raise ValueError('science requires fixed core and synchronous consumer')
        self.rows = resize(core,size)
        self.arm,self.writer,self.sink = arm,writer,sink
        self.core = core
        self.events = []

    @t.no_grad()
    def __call__(self,view):
        if view.phase not in ('anchor','post_update') or self.arm=='bare':
            return
        if view.trajectory_id!=RUN or view.weight_step!=view.update or t.cuda.current_stream()!=view.stream:
            raise ValueError('bad callback')
        key = dict(trajectory_id=RUN,weight_step=view.weight_step,update=view.update,
                   phase=view.phase,attempt=view.attempt,panel_version=VERSION,split='core')
        w = normalized(dict(view.model.named_parameters()))
        if len(w)!=99 or any(v.dtype!=t.float32 or not v.is_cuda for v in w.values()):
            raise ValueError('unqualified weights')
        with t.autocast('cuda',enabled=False):
            parts = []
            for name,ids in self.rows.items():
                last,n,attn = forward(w,ids,self.arm)
                if self.arm=='science':
                    self.sink(dict(key,lane=name),self.core[name],last,n,attn)
                elif self.arm in ('capture','persist'):
                    parts.append(n.flatten(1,2))
            if parts:
                data = t.cat(parts,1)
                if self.arm=='persist':
                    start,end = t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
                    start.record()
                    self.writer.submit(key,data)
                    end.record()
                    self.events.append((start,end))


def measure(observer,run):
    """02 supplies run() for eight already-warmed updates, no anchor callback."""
    if observer.writer:
        observer.writer.drain()
    t.cuda.synchronize()
    observer.events.clear()
    t.cuda.reset_peak_memory_stats()
    before = observer.writer.wait if observer.writer else 0.
    start = time.perf_counter()
    run()
    sync = time.perf_counter()
    t.cuda.synchronize()
    drain = time.perf_counter()
    if observer.writer:
        observer.writer.drain()
    end = time.perf_counter()
    tokens = sum(x.numel() for x in observer.rows.values())
    return dict(arm=observer.arm,seconds=end-start,sync_s=drain-sync,drain_s=end-drain,
                writer_wait_s=observer.writer.wait-before if observer.writer else 0.,
                copy_stream_ms=[a.elapsed_time(b) for a,b in observer.events],
                peak=t.cuda.max_memory_allocated(),training_tokens_s=8*96*2048/(end-start),
                effective_tokens=tokens if observer.arm!='bare' else 0,padding=0,rotations=0,
                bytes_written=sum(x['bytes'] for x in observer.writer.records[-8:]) if observer.writer else 0)
