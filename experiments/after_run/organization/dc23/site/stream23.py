"""One-owner event queues for immutable forward and cotangent observations."""
from collections import deque
from pathlib import Path
import json,contextlib,torch as t
import native19,streams,native,device,reference,v3,panel22,historical as h
from live13 import observers
from capture19 import patch,share_prefix
from format19 import mask_data,redact,view,sha
from io19 import serialize,N

def validate(buf,valid,fields,original=None):
    # Reconstruct the address of every word independently of the mutating writer.
    tests=[]
    for name,f in fields.items():
        u=view(buf,f)
        if name=='legacy':
            z=u.view(t.int32)
            idx=t.arange(147456,device='cuda')
            for off in (0,147456,294944):
                layer=(idx//(4608 if off==0 else 1536))%16
                mask=valid[layer,idx%1536]
                a=z[off:off+147456]
                tests.append(((a==0)|mask).all())
                if original is not None:
                    b=view(original,f).view(t.int32)[off:off+147456]
                    tests.append(((a==b)|~mask).all())
            if original is not None:
                for i,j in [(294912,294944),(442400,442424)]:tests.append((z[i:j]==view(original,f).view(t.int32)[i:j]).all())
            continue
        if f['shape'][-2:]==[16,1536]:
            mask=valid.expand_as(u)
            if name=='D':mask=mask.clone();mask[96:]=False
        elif name in ('scores','H'):
            mask=t.ones_like(u,dtype=t.bool)
            if name=='scores':mask[96:]=False
            else:mask[160:192]=False
        else:
            if original is not None:tests.append((u.view(t.uint8)==view(original,f).view(t.uint8)).all())
            continue
        a=u.view(t.int32)
        tests.append(((a==0)|mask).all())
        if original is not None:tests.append(((a==view(original,f).view(t.int32))|~mask).all())
    assert t.stack(tests).all()
def sentinel(valid,fields):
    x=t.arange(N//4,device='cuda',dtype=t.int32).add_(1).view(t.uint8)
    y=redact(x.clone(),fields,valid)
    validate(y,valid,fields,x)
    i=(~valid).nonzero()[0]
    view(y,fields['legacy']).view(t.int32)[4608*i[0]+i[1]]=1
    try:validate(y,valid,fields,x)
    except AssertionError:return True
    raise AssertionError('corrupt axis canary accepted')

class Plan:
    def __init__(self,c):
        self.name=c['observer']
        self.layout=c.get('layout')
        if not self.layout:
            n,lag=map(int,self.name.split('-')) if '-' in self.name else ((1,0) if self.name=='p2' else (0,0))
            self.layout=[[n,lag]]*32
        assert len(self.layout)==32 and all(n in (0,1,2,4) and lag in (0,1,2) for n,lag in self.layout)
        self.pool=[t.cuda.Stream() for _ in range(max(a[0] for a in self.layout))]
        self.pending=deque()
        self.seq=0;self.used=0
    def queue(self,layer,phase,fn,*inputs):
        n,lag=self.layout[16*phase+layer]
        stream=self.pool[layer%n] if n else None
        self.seq+=1
        ready=t.cuda.current_stream().record_event() if stream else None
        self.pending.append((self.seq+lag,stream,ready,fn,inputs))
        self.used=max(self.used,len(self.pending))
        self.flush(False)
    def flush(self,final):
        while self.pending and (final or self.pending[0][0]<=self.seq):
            _,stream,ready,fn,args=self.pending.popleft()
            with t.no_grad(),t.cuda.stream(stream):
                if stream:
                    stream.wait_event(ready)
                    for x in args:x.record_stream(stream)
                fn(*args)
        if final:
            for stream in self.pool:t.cuda.current_stream().wait_event(stream.record_event())
            assert self.seq%64==0 and self.used<=3
def scheduled(plan):
    class Routed(native19.Taps):
        def arm(self):
            tr=self.tr
            # Inherit CE and the original pre-mutation clip and Adam boundaries.
            super().arm()
            for block in tr.model.transformer.blocks:
                hooks=block.act._forward_hooks
                key=list(hooks)[-1]
                assert hooks[key].__module__=='native19'
                i=block.act
                # Each hook is installed by the parent, which also owns removal.
                hooks[key]=self.hook(len(getattr(self,'layers',[])))
                self.layers=getattr(self,'layers',[])+[i]
        def hook(self,layer):
            def forward(m,args,y):
                j=getattr(self,'nextuse',0)
                self.nextuse=j+1
                mu,i=divmod(j,16)
                assert i==layer and mu<2 and y.dtype==t.bfloat16
                a=y.detach()
                def f(x):
                    assert len(self.a2)==j
                    v=x.float().view(-1,1536)
                    mag=v.abs()
                    self.native.summaries.append(t.stack([v.mean(0),mag.amax(0),(v>0).float().mean(0)]))
                    self.native.sample.append(streams.x.training_layer(x,self.native.draw,mu,1))
                    idx=mag.argmax(0)
                    sign=v.gather(0,idx[None])[0].signbit()
                    self.argmax.append((idx|(sign.long()<<17)).int())
                    self.a2.append(v.square().mean(0))
                plan.queue(i,0,f,a)
                def adj(g):
                    assert g.shape==a.shape and g.dtype==a.dtype
                    def e(x,z):
                        assert (mu,i) not in self.errors
                        self.errors[mu,i]=-(x.float()*z.float()).sum(1)
                    plan.queue(i,1,e,a,g.detach())
                self.handles.append(y.register_hook(adj))
            return forward
        def close(self):
            plan.flush(True)
            super().close()
    return Routed

class Service:
    def __init__(self,s,c,out,st):
        self.s,self.c,self.out=s,c,out
        tr=s.tr
        self.meta=json.loads(Path('grant.json').read_bytes())['meta']
        self.panel,n=panel22.material(tr)
        assert n==0
        self.labels,self.telemetry=observers({int(k):int(k) for k in s.records},tr.get_labels,-100,self.meta['labels'])
        self.valid=mask_data(h)
        out['axis_canary']=sentinel(self.valid,v3.fields(c['parent']+1))
        self.plan=Plan(c)
        self.reader=None
        if c.get('analysis'):
            from background23 import Reader
            self.reader=Reader(c,self.valid)
        self.writes=None
        if c.get('slots'):
            from publish23 import Publisher
            self.writes=Publisher(c)
        if c.get('graph23'):
            import edits19
            patch(st,self.panel,'forward',edits19.install(st,self.panel))
        else:share_prefix(st,self.panel)
        original=native.gradients
        self.calls=0
        def refs(params):
            self.calls+=1
            if self.calls%3:return original(params)
            assert all(p.grad is not None and p.grad.dtype==t.float32 for p in params)
            return [p.grad.detach() for p in params]
        patch(st,native,'gradients',refs)
        patch(st,native19,'gradients',refs)
        if c['observer']=='p2':
            patch(st,native,'Taps',native19.Taps)
            patch(st,native19,'side',self.plan.pool[0])
        elif c['observer']!='eager':patch(st,native,'Taps',scheduled(self.plan))
        if c.get('repair'):
            from telemetry23 import grouped
            assert c['observer']=='1-0'
            patch(st,native.Taps,'optimizer',lambda taps:grouped(taps,True))
        patch(st,device,'wire',self.wire)
        self.digests=[]
    def wire(self,k,b,m,p,info):
        raw=serialize(k,b,m,p,info)
        fields=v3.fields(k)
        before=raw.clone() if self.c.get('proof') else None
        data=redact(raw,fields,self.valid)
        validate(data,self.valid,fields,before)
        if before is not None:
            # Only a one-way identity check on the canonical packet. No unredacted file.
            assert sha(memoryview(before.cpu().numpy()))==self.meta['obs'][str(k)]
        self.digests.append(h.check.digest(data))
        return data
    def begin(self,k,b):
        self.rec=device.Recorder(self.s.tr,self.panel,'P5',self.meta['binding'],lambda _:None)
        self.rec.audit=False;self.rec.first=self.c['parent']+1
        self.rec.begin(k,b,self.labels(b),k)
        if self.reader:self.reader.start(k)
    def detach(self):self.rec.detach()
    def end(self,k,b,row,loss):
        data=self.rec.end(reference.telemetry_bytes(self.telemetry(self.s.tr,b,row,loss),k,k))
        if self.writes:self.writes.send_packet(data,k)
        del self.rec
    def drain(self):
        if self.reader:self.reader.drain()
        if self.writes:self.writes.drain()
    def close(self):
        assert self.calls==self.c['steps']*3
        if self.reader:self.out['background']=self.reader.close()
        if self.writes:self.out['packets']=self.writes.close()
        self.out['records']=[bytes(x).hex() for x in t.stack(self.digests).tolist()]
        self.out.update(max_pending=self.plan.used,consumer_fences=self.plan.seq,layout=self.plan.layout)
